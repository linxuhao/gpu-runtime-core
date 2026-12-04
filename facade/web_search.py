"""OpenAI's `web_search_options` on /v1/chat/completions, for servers with no search of their own.

The model searches as it sees fit, as with the providers' hosted search tools: the facade adds a
`web_search` function tool and a note on citing to the body, and while the model calls only that
tool it runs the searches on SearXNG (SEARXNG_URL, its /search endpoint), hands back the results
numbered across the whole reply and queues the next round, up to a number of searches set by
search_context_size; a call past it is answered that the limit is reached. The round in which the
model answers (or calls the client's own tools) is the client's: its message carries
`annotations`, a `url_citation` for each [n] it wrote, whose start_index and end_index span the
marker. Streamed, content and reasoning flow as each round writes them, the tool's calls and the
rounds' own endings are left out, and the annotations come on the delta of the chunk with
finish_reason; usage is the sum of all rounds.
"""
import datetime
import json
import os
import re
from urllib.parse import urlsplit

import httpx
from starlette.responses import JSONResponse, Response, StreamingResponse

TOOL='web_search'
SEARCHES={'low':1,'medium':3,'high':6}    # search_context_size → searches one reply may make
PER_SEARCH=5                              # results each search hands the model
SEARCH_TIMEOUT_S=15
MARK=re.compile(r'\[(\d+(?:\s*,\s*\d+)*)\]')
SPEC={'type':'function','function':{'name':TOOL,'description':'Search the web. Returns numbered results: title, URL and snippet.',
      'parameters':{'type':'object','properties':{'query':{'type':'string','description':'what to search for, as you would type it into a search engine'}},
                    'required':['query']}}}
LIMIT='The search limit for this reply is reached. Answer from the results you have.'


class SearchFailed(Exception):pass


def take_options(parsed):
    """web_search_options taken out of a chat body and checked: how many searches the reply may
    make, or None when the body has none. user_location is accepted and not used."""
    if 'web_search_options' not in parsed:return None
    options=parsed.pop('web_search_options')
    if options is None:options={}
    if not isinstance(options,dict):raise ValueError('web_search_options must be an object')
    size=options.get('search_context_size') or 'medium'
    if size not in SEARCHES:raise ValueError('web_search_options.search_context_size must be low, medium or high')
    if not isinstance(options.get('user_location') or {},dict):raise ValueError('web_search_options.user_location must be an object')
    if not os.getenv('SEARXNG_URL'):raise ValueError('web search is not configured here (SEARXNG_URL)')
    return SEARCHES[size]


async def search(text,count):
    """SearXNG's first `count` results with an http(s) URL naming a host, each once: [{title, url,
    snippet}]. (An engine's parser gone stale can hand back links like http:///go/v1/….)"""
    try:
        async with httpx.AsyncClient(timeout=SEARCH_TIMEOUT_S) as client:
            response=await client.get(os.environ['SEARXNG_URL'],params={'q':text,'format':'json'})
        response.raise_for_status();found=response.json().get('results',[])
    except (httpx.HTTPError,ValueError) as e:raise SearchFailed('web search failed: %s'%(str(e) or type(e).__name__))
    results=[];seen=set()
    for r in found:
        url=r.get('url')
        if not isinstance(url,str) or url in seen:continue
        parts=urlsplit(url)
        if parts.scheme not in ('http','https') or not parts.hostname:continue
        seen.add(url);results.append({'title':str(r.get('title') or url),'url':url,'snippet':' '.join(str(r.get('content') or '').split())})
        if len(results)==count:break
    return results


def citations(content,results):
    return [{'type':'url_citation','url_citation':{'url':results[n-1]['url'],'title':results[n-1]['title'],'start_index':m.start(),'end_index':m.end()}}
            for m in MARK.finditer(content or '') for n in map(int,m.group(1).split(',')) if 1<=n<=len(results)]


def add_usage(total,usage):
    if not isinstance(usage,dict):return total
    total=dict(total or {})
    for key in ('prompt_tokens','completion_tokens','total_tokens'):
        if isinstance(usage.get(key),int):total[key]=total.get(key,0)+usage[key]
    return total


def sse(event):return b'data: '+json.dumps(event,ensure_ascii=False).encode()+b'\n\n'


async def events(chunks):
    """The JSON events of a server-sent stream ([DONE] and anything else left out)."""
    pending=b''
    async for chunk in chunks:
        pending+=chunk
        *lines,pending=pending.split(b'\n')
        for line in lines:
            if line.startswith(b'data:'):
                try:event=json.loads(line[5:])
                except ValueError:continue
                if isinstance(event,dict):yield event


class Reply:
    """One client call: its body, which grows by a round each time the model searches, and the
    results so far, numbered across the reply."""
    def __init__(self,parsed,searches):
        if parsed.get('n') not in (None,1):raise ValueError('web_search_options takes one choice (n=1)')
        if not isinstance(parsed.get('messages'),list) or not parsed['messages']:raise ValueError('messages are required')
        tools=parsed.get('tools') or []
        if not isinstance(tools,list):raise ValueError('tools must be a list')
        if any(isinstance(t,dict) and (t.get('function') or {}).get('name')==TOOL for t in tools):
            raise ValueError('a tool named %s is the facade\'s own with web_search_options'%TOOL)
        parsed['tools']=tools+[SPEC]
        today=datetime.datetime.now(datetime.timezone.utc).date().isoformat()
        note=('You can search the web with the %s tool, up to %d searches for this reply (today is %s). Search when the answer depends '
              'on current or specific facts you are not sure of. Results are numbered; cite each one you use by its number in square '
              'brackets, like [3], right after what it supports.'%(TOOL,searches,today))
        first=parsed['messages'][0]
        if isinstance(first,dict) and first.get('role')=='system' and isinstance(first.get('content'),str):first['content']+='\n\n'+note
        elif isinstance(first,dict) and first.get('role')=='system' and isinstance(first.get('content'),list):first['content'].append({'type':'text','text':note})
        else:parsed['messages'].insert(0,{'role':'system','content':note})
        self.body=parsed;self.searches=searches;self.done=0;self.results=[];self.numbers={}
        self.rounds=searches+2     # the last search's results, one answer after a refused call

    def encoded(self):return json.dumps(self.body,ensure_ascii=False).encode()

    async def run(self,arguments):
        """What one call of the tool hands back to the model."""
        try:text=json.loads(arguments or '{}').get('query')
        except (ValueError,AttributeError):text=None
        if not isinstance(text,str) or not text.strip():return 'error: %s takes {"query": "<text>"}'%TOOL
        if self.done>=self.searches:return LIMIT
        self.done+=1
        try:found=await search(' '.join(text.split()),PER_SEARCH)
        except SearchFailed as e:return str(e)
        listed=[]
        for r in found:
            if r['url'] not in self.numbers:self.results.append(r);self.numbers[r['url']]=len(self.results)
            listed.append('[%d] %s\nURL: %s\n%s'%(self.numbers[r['url']],r['title'],r['url'],r['snippet']))
        return '\n\n'.join(listed) or 'No results.'

    async def follow(self,content,reasoning,calls):
        """The model's searching turn and the results, appended for the next round."""
        turn={'role':'assistant','content':content or '','tool_calls':[{'id':c['id'],'type':'function','function':
              {'name':TOOL,'arguments':c['arguments']}} for c in calls]}
        if reasoning:turn['reasoning_content']=reasoning
        self.body['messages'].append(turn)
        for c in calls:self.body['messages'].append({'role':'tool','tool_call_id':c['id'],'content':await self.run(c['arguments'])})


async def answer(reply,engine,error,gpu_headers):
    """`engine(body, round)` queues one round: (headers, chunks), or a Response it was refused with."""
    started=await engine(reply.encoded(),0)
    if isinstance(started,Response):return started
    headers,chunks=started
    out={'content-type':headers['content_type'],**gpu_headers(headers)}
    if headers['status']!=200:return StreamingResponse(chunks,status_code=headers['status'],headers=out)
    if reply.body.get('stream'):return StreamingResponse(streamed(reply,engine,chunks),status_code=200,headers=out)
    return await whole(reply,engine,error,gpu_headers,headers,chunks)


async def whole(reply,engine,error,gpu_headers,headers,chunks):
    usage=None
    for number in range(reply.rounds):
        if number:
            started=await engine(reply.encoded(),number)
            if isinstance(started,Response):return started
            headers,chunks=started
        data=b''.join([chunk async for chunk in chunks])
        if headers['status']!=200:return Response(data,status_code=headers['status'],headers={'content-type':headers['content_type']})
        try:
            result=json.loads(data);choice=result['choices'][0];message=choice['message']
            calls=message.get('tool_calls') or []
        except (ValueError,KeyError,IndexError,TypeError):return error('the server answered with no message',502)
        usage=add_usage(usage,result.get('usage'))
        ours=[c for c in calls if (c.get('function') or {}).get('name')==TOOL]
        theirs=[c for c in calls if c not in ours]
        if ours and not theirs and number<reply.rounds-1:
            await reply.follow(message.get('content'),message.get('reasoning_content'),
                               [{'id':c.get('id'),'arguments':c['function'].get('arguments')} for c in ours])
            continue
        if ours:
            if theirs:message['tool_calls']=theirs
            else:
                message.pop('tool_calls',None)
                if choice.get('finish_reason')=='tool_calls':choice['finish_reason']='stop'
        message['annotations']=citations(message.get('content'),reply.results)
        if usage:result['usage']=usage
        return JSONResponse(result,headers=gpu_headers(headers))


async def streamed(reply,engine,chunks):
    text='';usage=None;head=None;role_sent=False;number=0
    while True:
        content=reasoning='';calls={};theirs={};finish=None;round_usage=None
        async for event in events(chunks):
            if 'error' in event and not event.get('choices'):yield sse(event);return
            if event.get('usage'):round_usage=event.pop('usage')
            head=head or {key:event[key] for key in ('id','object','created','model') if key in event}
            if not event.get('choices'):continue
            choice=event['choices'][0];delta=choice.get('delta') or {};forward={}
            for key,value in delta.items():
                if key=='tool_calls':
                    passed=[]
                    for part in value or []:
                        call=calls.setdefault(part.get('index',0),{'id':None,'name':'','arguments':''})
                        function=part.get('function') or {}
                        call['id']=part.get('id') or call['id'];call['name']+=function.get('name') or ''
                        call['arguments']+=function.get('arguments') or ''
                        if call['name']!=TOOL:passed.append({**part,'index':theirs.setdefault(part.get('index',0),len(theirs))})
                    if passed:forward['tool_calls']=passed
                elif key=='role':
                    if not role_sent:forward['role']=value;role_sent=True
                else:
                    forward[key]=value
                    if key=='content':content+=value or ''
                    if key=='reasoning_content':reasoning+=value or ''
            if choice.get('finish_reason') is not None:finish=choice['finish_reason']
            if 'role' in forward or any(v not in ('',None) for v in forward.values()):
                choice['delta']=forward;choice['finish_reason']=None
                event.update({key:head[key] for key in ('id','created') if key in head})
                yield sse(event)
        text+=content;usage=add_usage(usage,round_usage)
        ours=[c for c in calls.values() if c['name']==TOOL]
        if ours and not theirs and number<reply.rounds-1:
            await reply.follow(content,reasoning,ours)
            number+=1
            started=await engine(reply.encoded(),number)
            if isinstance(started,Response) or started[0]['status']!=200:
                message=started.body.decode(errors='replace') if isinstance(started,Response) else 'HTTP %d'%started[0]['status']
                yield sse({'error':{'message':'web search round %d failed: %s'%(number,message),'type':'gpu_runtime'}});return
            chunks=started[1];continue
        if finish=='tool_calls' and not theirs:finish='stop'
        yield sse({**(head or {}),'choices':[{'index':0,'delta':{'annotations':citations(text,reply.results)},'finish_reason':finish or 'stop'}]})
        if usage:yield sse({**(head or {}),'choices':[],'usage':usage})
        yield b'data: [DONE]\n\n';return
