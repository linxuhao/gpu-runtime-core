"""The facade's OpenAI-style entry: /v1/models lists what services answer to, a /v1 call is
queued by its body's model, and its response streams back as the engine wrote it."""
import base64
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

try:
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient
except ImportError:Starlette=None

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'facade'))


BACKENDS=[{'device':'gpu1','card':'7900 XTX','api':'vulkan','framework':'llama.cpp','build':'llama-b10679','weights':'q4.gguf'}]


@unittest.skipIf(Starlette is None,'starlette is not installed here (the facade image has it)')
class FacadeV1Tests(unittest.TestCase):
    def setUp(self):
        import engine_routes
        self.temp=tempfile.TemporaryDirectory();self.state=Path(self.temp.name)
        (self.state/'token').write_text('secret');self.submitted=[]
        self.env=patch.dict(os.environ,{'GPU_TOKEN_FILE':str(self.state/'token'),'GPU_TRUSTED_CLIENTS':''});self.env.start()
        async def call(action,**args):
            if action=='models':return [{'id':'qwen3','max_parallel':1,'devices':['gpu1','gpu0'],'backends':BACKENDS},{'id':'qwen3-fp8','max_parallel':16,'devices':['gpu0']}]
            if action=='engine_submit':
                if args['model']=='nope':raise ValueError("unknown model 'nope'")
                self.submitted.append(args);directory=self.state/'jobs'/'edit-1';directory.mkdir(parents=True)
                (directory/'response.json').write_text(json.dumps({'status':200,'content_type':'text/event-stream','device':'gpu1','backend':'0123abcd-42-7'}))
                (directory/'response.bin').write_bytes(b'data: one\n\ndata: [DONE]\n\n')
                return {'id':'edit-1','status':'queued'}
            if action=='backend':
                if args['id']!='0123abcd-42-7':raise ValueError('unknown backend %r'%args['id'])
                return {'id':args['id'],'status':'checked','alive':True}
            if action in ('job_get','job_wait'):
                self.assertTrue(args.get('brief'),'the streaming poll never pulls the request body')
                return {'id':args['job_id'],'status':'completed'}
            raise AssertionError(action)
        routes=[]
        class Collect:
            def custom_route(self,path,methods):
                def wrap(fn):routes.append(Route(path,fn,methods=methods));return fn
                return wrap
        engine_routes.register(Collect(),call,self.state)
        self.client=TestClient(engine_routes.TokenGate(Starlette(routes=routes)))
        self.auth={'Authorization':'Bearer secret'}
    def tearDown(self):self.env.stop();self.temp.cleanup()

    def test_models_are_listed_the_openai_way(self):
        response=self.client.get('/v1/models',headers=self.auth)
        self.assertEqual(response.json(),{'object':'list','data':[
            {'id':'qwen3','object':'model','owned_by':'gpu-runtime','max_parallel':1,'devices':['gpu1','gpu0'],'backends':BACKENDS},
            {'id':'qwen3-fp8','object':'model','owned_by':'gpu-runtime','max_parallel':16,'devices':['gpu0'],'backends':[]}]})
        self.assertEqual(self.client.get('/v1/models').status_code,401)

    def test_a_call_is_queued_by_its_model_and_streamed_back(self):
        body={'model':'qwen3','messages':[{'role':'user','content':'hi'}],'stream':True}
        response=self.client.post('/v1/chat/completions',headers={**self.auth,'X-Request-Id':'k1'},json=body)
        self.assertEqual(response.status_code,200);self.assertEqual(response.content,b'data: one\n\ndata: [DONE]\n\n')
        self.assertTrue(response.headers['content-type'].startswith('text/event-stream'))
        self.assertEqual(response.headers['x-gpu-device'],'gpu1','which backend of /v1/models answered')
        self.assertEqual(response.headers['x-gpu-backend'],'0123abcd-42-7','which process')
        self.assertEqual(self.client.get('/v1/backends/0123abcd-42-7',headers=self.auth).json(),{'id':'0123abcd-42-7','status':'checked','alive':True})
        self.assertEqual(self.client.get('/v1/backends/0123abcd-1-1',headers=self.auth).status_code,404)
        self.assertEqual(self.client.get('/v1/backends/0123abcd-42-7').status_code,401)
        sent=self.submitted[0]
        self.assertEqual((sent['model'],sent['path'],sent['method'],sent['request_key']),('qwen3','/v1/chat/completions','POST','k1'))
        self.assertEqual(json.loads(base64.b64decode(sent['body'])),body);self.assertNotIn('engine',sent)

    def test_devices_go_to_the_runtime_not_to_the_server(self):
        body={'model':'qwen3','messages':[{'role':'user','content':'hi'}],'devices':['gpu1']}
        self.assertEqual(self.client.post('/v1/chat/completions',headers=self.auth,json=body).status_code,200)
        sent=self.submitted[0];self.assertEqual(sent['devices'],['gpu1'])
        self.assertEqual(json.loads(base64.b64decode(sent['body'])),{'model':'qwen3','messages':[{'role':'user','content':'hi'}]})

    def test_refusals_come_back_as_openai_errors(self):
        response=self.client.post('/v1/chat/completions',headers=self.auth,json={'model':'nope'})
        self.assertEqual((response.status_code,response.json()['error']['message']),(400,"unknown model 'nope'"))
        response=self.client.post('/v1/chat/completions',headers=self.auth,content=b'not json')
        self.assertEqual(response.status_code,400);self.assertIn('model',response.json()['error']['message'])
        self.assertEqual(self.client.post('/v1/chat/completions',json={'model':'qwen3'}).status_code,401)


@unittest.skipIf(Starlette is None,'starlette is not installed here (the facade image has it)')
class PollTests(unittest.TestCase):
    """A tenant declaring `poll` is answered at once with the job to poll, then polled by its id."""
    def setUp(self):
        import engine_routes
        self.temp=tempfile.TemporaryDirectory();self.state=Path(self.temp.name);(self.state/'token').write_text('secret')
        self.env=patch.dict(os.environ,{'GPU_TOKEN_FILE':str(self.state/'token'),'GPU_TRUSTED_CLIENTS':''});self.env.start()
        poll={'field':'poll_url','prefix':'/img/v1/jobs/'};self.status='running';self.submitted=[]
        async def call(action,**args):
            if action=='engine_submit':
                if args['engine']!='img':raise ValueError('unsupported engine route')
                self.submitted.append(args)
                return {'id':'edit-7','kind':'engine','status':'queued','request':{'engine':args['engine'],'path':args['path'],**({'poll':poll} if args['path']=='/img/v1/gen' else {})}}
            if action=='job_get':
                if args['job_id']!='edit-7':raise ValueError('unknown jobs id')
                return {'id':'edit-7','kind':'engine','status':self.status,'error':None,'request':{'engine':'img','poll':poll}}
            raise AssertionError(action)
        routes=[]
        class Collect:
            def custom_route(self,path,methods):
                def wrap(fn):routes.append(Route(path,fn,methods=methods));return fn
                return wrap
        engine_routes.register(Collect(),call,self.state)
        self.client=TestClient(engine_routes.TokenGate(Starlette(routes=routes)));self.auth={'Authorization':'Bearer secret'}
    def tearDown(self):self.env.stop();self.temp.cleanup()

    def test_submission_then_poll(self):
        self.assertEqual(self.client.post('/engines/img/img/v1/gen',headers=self.auth,json={}).json(),{'id':'edit-7','poll_url':'/img/v1/jobs/edit-7'})
        self.assertEqual(self.client.get('/engines/img/img/v1/jobs/edit-7',headers=self.auth).json(),{'id':'edit-7','status':'running','error':None})
        directory=self.state/'jobs'/'edit-7';directory.mkdir(parents=True);(directory/'response.bin').write_text('{"result": "png"}')
        self.status='completed'
        self.assertEqual(self.client.get('/engines/img/img/v1/jobs/edit-7',headers=self.auth).json(),{'result':'png'})
        self.assertEqual(self.client.get('/engines/other/img/v1/jobs/edit-7',headers=self.auth).status_code,400,
                         "another tenant's path is not this job: an engine call, refused as a route it does not have")


RESULTS=[{'title':'T1','url':'https://a.example/1','snippet':'one'},{'title':'T2','url':'https://b.example/2','snippet':'two'},
         {'title':'T3','url':'https://c.example/3','snippet':'three'}]
FOUND={'q1':RESULTS[:2],'q2':RESULTS[1:]}


def sse(*events):return b''.join(b'data: '+(e if isinstance(e,bytes) else json.dumps(e).encode())+b'\n\n' for e in events)
def chunk(rid='r1',finish=None,usage=None,**delta):
    event={'id':rid,'object':'chat.completion.chunk','created':1,'model':'qwen3','choices':[{'index':0,'delta':delta,'finish_reason':finish}]}
    if usage:event['usage']=usage
    return event
def searching(query,rid='r1',call='c1',usage=None):
    """A streamed round in which the model calls web_search."""
    args=json.dumps({'query':query})
    return ('text/event-stream',sse(chunk(rid,role='assistant',content=''),chunk(rid,reasoning_content='think'),
        chunk(rid,tool_calls=[{'index':0,'id':call,'type':'function','function':{'name':'web_search','arguments':''}}]),
        chunk(rid,tool_calls=[{'index':0,'function':{'arguments':args[:5]}}]),chunk(rid,tool_calls=[{'index':0,'function':{'arguments':args[5:]}}]),
        chunk(rid,finish='tool_calls'),{'id':rid,'choices':[],'usage':usage or {'prompt_tokens':10,'completion_tokens':2,'total_tokens':12}},b'[DONE]'))
def message(content=None,calls=None,finish='stop'):
    m={'role':'assistant','content':content}
    if calls:m['tool_calls']=[{'id':'c%d'%i,'type':'function','function':{'name':name,'arguments':json.dumps(args)}} for i,(name,args) in enumerate(calls)]
    return ('application/json',json.dumps({'id':'x','choices':[{'index':0,'message':m,'finish_reason':finish}],
                                           'usage':{'prompt_tokens':10,'completion_tokens':2,'total_tokens':12}}).encode())


@unittest.skipIf(Starlette is None,'starlette is not installed here (the facade image has it)')
class WebSearchTests(unittest.TestCase):
    """web_search_options: the model searches through the facade round by round; the answer carries the citations."""
    def setUp(self):
        import engine_routes,web_search
        self.web_search=web_search
        self.temp=tempfile.TemporaryDirectory();self.state=Path(self.temp.name)
        (self.state/'token').write_text('secret');self.submitted=[];self.searched=[];self.answers=[]
        self.env=patch.dict(os.environ,{'GPU_TOKEN_FILE':str(self.state/'token'),'GPU_TRUSTED_CLIENTS':'','SEARXNG_URL':'http://searx/search'});self.env.start()
        async def call(action,**args):
            if action=='engine_submit':
                if not self.answers:raise ValueError('queue closed')
                self.submitted.append(args);job='job-%d'%len(self.submitted);directory=self.state/'jobs'/job;directory.mkdir(parents=True)
                kind,data=self.answers.pop(0)
                (directory/'response.json').write_text(json.dumps({'status':200,'content_type':kind,'device':'gpu0'}))
                (directory/'response.bin').write_bytes(data)
                return {'id':job,'status':'queued'}
            if action in ('job_get','job_wait'):return {'id':args['job_id'],'status':'completed'}
            raise AssertionError(action)
        async def search(text,count):
            self.searched.append((text,count))
            if text=='down':raise web_search.SearchFailed('web search failed: refused')
            return FOUND.get(text,[])[:count]
        self.search=patch.object(web_search,'search',search);self.search.start()
        routes=[]
        class Collect:
            def custom_route(self,path,methods):
                def wrap(fn):routes.append(Route(path,fn,methods=methods));return fn
                return wrap
        engine_routes.register(Collect(),call,self.state)
        self.client=TestClient(engine_routes.TokenGate(Starlette(routes=routes)));self.auth={'Authorization':'Bearer secret'}
    def tearDown(self):self.search.stop();self.env.stop();self.temp.cleanup()

    def post(self,headers={},**body):
        return self.client.post('/v1/chat/completions',headers={**self.auth,**headers},
                                json={'model':'qwen3','messages':[{'role':'user','content':'what is new?'}],**body})
    def sent(self,i):return json.loads(base64.b64decode(self.submitted[i]['body']))

    def test_the_model_searches_and_the_answer_cites_the_results(self):
        content='Two things [1] and more [2]. Not [9].'
        self.answers=[message(calls=[('web_search',{'query':'q1'})],finish='tool_calls'),message(content)]
        response=self.post(headers={'X-Request-Id':'k'},web_search_options={'user_location':{'type':'approximate'}})
        self.assertEqual(response.status_code,200);self.assertEqual(response.headers['x-gpu-device'],'gpu0')
        self.assertEqual(self.searched,[('q1',5)])
        self.assertEqual([s['request_key'] for s in self.submitted],['k-search-0','k-search-1'])
        first=self.sent(0);self.assertNotIn('web_search_options',first)
        self.assertEqual(first['tools'],[self.web_search.SPEC]);self.assertEqual(first['messages'][0]['role'],'system')
        self.assertIn('up to 3 searches',first['messages'][0]['content']);self.assertEqual(first['messages'][1],{'role':'user','content':'what is new?'})
        turn,result=self.sent(1)['messages'][2:]
        self.assertEqual(turn['tool_calls'][0]['function'],{'name':'web_search','arguments':'{"query": "q1"}'})
        self.assertEqual((result['role'],result['tool_call_id']),('tool','c0'))
        self.assertEqual(result['content'],'[1] T1\nURL: https://a.example/1\none\n\n[2] T2\nURL: https://b.example/2\ntwo')
        answer=response.json();self.assertEqual(answer['usage'],{'prompt_tokens':20,'completion_tokens':4,'total_tokens':24})
        annotations=answer['choices'][0]['message']['annotations']
        self.assertEqual(annotations[0],{'type':'url_citation','url_citation':{'url':'https://a.example/1','title':'T1','start_index':11,'end_index':14}})
        self.assertEqual([content[a['url_citation']['start_index']:a['url_citation']['end_index']] for a in annotations],['[1]','[2]'])

    def test_results_are_numbered_across_the_reply(self):
        self.answers=[message(calls=[('web_search',{'query':'q1'})],finish='tool_calls'),message(calls=[('web_search',{'query':'q2'})],finish='tool_calls'),
                      message('a [3]')]
        response=self.post(messages=[{'role':'system','content':'Be brief.'},{'role':'user','content':'hi'}],web_search_options={})
        self.assertTrue(self.sent(0)['messages'][0]['content'].startswith('Be brief.\n\nYou can search the web'))
        self.assertEqual(self.sent(2)['messages'][-1]['content'],'[2] T2\nURL: https://b.example/2\ntwo\n\n[3] T3\nURL: https://c.example/3\nthree')
        self.assertEqual(response.json()['choices'][0]['message']['annotations'][0]['url_citation']['url'],'https://c.example/3')

    def test_searches_past_the_limit_are_refused_and_the_rounds_end(self):
        self.answers=[message(calls=[('web_search',{'query':'q1'})],finish='tool_calls')]*3
        answer=self.post(web_search_options={'search_context_size':'low'}).json()
        self.assertEqual(len(self.submitted),3,'one search, one refused call, then the round stands');self.assertEqual(self.searched,[('q1',5)])
        self.assertEqual(self.sent(2)['messages'][-1]['content'],self.web_search.LIMIT)
        choice=answer['choices'][0];self.assertNotIn('tool_calls',choice['message']);self.assertEqual(choice['finish_reason'],'stop')

    def test_a_failed_search_or_bad_call_goes_back_to_the_model(self):
        self.answers=[message(calls=[('web_search',{'query':'down'}),('web_search',{})],finish='tool_calls'),message('none')]
        answer=self.post(web_search_options={}).json()
        self.assertEqual([m['content'] for m in self.sent(1)['messages'][-2:]],['web search failed: refused','error: web_search takes {"query": "<text>"}'])
        self.assertEqual(answer['choices'][0]['message']['annotations'],[])

    def test_the_clients_own_tool_calls_end_the_rounds(self):
        tools=[{'type':'function','function':{'name':'weather','parameters':{'type':'object'}}}]
        self.answers=[message(calls=[('weather',{}),('web_search',{'query':'q1'})],finish='tool_calls')]
        answer=self.post(tools=tools,web_search_options={}).json()
        self.assertEqual(self.sent(0)['tools'],tools+[self.web_search.SPEC]);self.assertEqual(self.searched,[])
        choice=answer['choices'][0];self.assertEqual([c['function']['name'] for c in choice['message']['tool_calls']],['weather'])
        self.assertEqual(choice['finish_reason'],'tool_calls')
        self.assertEqual(self.post(tools=[{'type':'function','function':{'name':'web_search'}}],web_search_options={}).status_code,400)

    def test_streamed_content_flows_and_the_annotations_come_last(self):
        self.answers=[searching('q1'),('text/event-stream',sse(chunk('r2',role='assistant',content=''),chunk('r2',content='See ['),chunk('r2',content='2] ok'),
                      chunk('r2',finish='stop'),{'id':'r2','choices':[],'usage':{'prompt_tokens':30,'completion_tokens':3,'total_tokens':33}},b'[DONE]'))]
        response=self.post(stream=True,web_search_options={})
        events=[line[6:] for line in response.content.split(b'\n') if line.startswith(b'data: ')]
        self.assertEqual(events[-1],b'[DONE]');events=[json.loads(e) for e in events[:-1]]
        self.assertEqual({e['id'] for e in events},{'r1'},'one id for the reply')
        self.assertEqual([e['choices'][0]['delta'] if e['choices'] else e['usage'] for e in events],[
            {'role':'assistant','content':''},{'reasoning_content':'think'},{'content':'See ['},{'content':'2] ok'},
            {'annotations':[{'type':'url_citation','url_citation':{'url':'https://b.example/2','title':'T2','start_index':4,'end_index':7}}]},
            {'prompt_tokens':40,'completion_tokens':5,'total_tokens':45}])
        self.assertEqual([e['choices'][0]['finish_reason'] for e in events[:-1]],[None,None,None,None,'stop'])
        self.assertTrue(self.sent(1)['stream']);turn=self.sent(1)['messages'][-2]
        self.assertEqual((turn['reasoning_content'],turn['tool_calls'][0]['id'],turn['tool_calls'][0]['function']['arguments']),('think','c1','{"query": "q1"}'))

    def test_a_round_refused_midstream_ends_with_an_error_event(self):
        self.answers=[searching('q1')]
        events=[line[6:] for line in self.post(stream=True,web_search_options={}).content.split(b'\n') if line.startswith(b'data: ')]
        self.assertIn('queue closed',json.loads(events[-1])['error']['message'])

    def test_refusals(self):
        def error(response):return response.status_code,response.json()['error']['message']
        self.assertEqual(error(self.post(web_search_options={'search_context_size':'huge'}))[0],400)
        self.assertEqual(error(self.post(web_search_options=[])),(400,'web_search_options must be an object'))
        self.assertEqual(error(self.post(n=2,web_search_options={}))[0],400)
        with patch.dict(os.environ,{'SEARXNG_URL':''}):
            self.assertEqual(error(self.post(web_search_options={})),(400,'web search is not configured here (SEARXNG_URL)'))
        self.assertEqual(self.submitted,[],'nothing was queued')

    def test_without_the_option_nothing_changes(self):
        self.answers=[('application/json',b'{"choices": []}')]
        response=self.post();self.assertEqual(response.content,b'{"choices": []}');self.assertEqual(self.searched,[])
        self.assertEqual(self.sent(0),{'model':'qwen3','messages':[{'role':'user','content':'what is new?'}]})

    def test_search_keeps_each_url_once_up_to_the_count(self):
        import asyncio,httpx
        found=[{'title':'A','url':'https://a','content':' x \n y '},{'title':'A again','url':'https://a'},{'url':''},{'url':'http:///go/v1/x'},{'url':'ftp://f'},
               {'url':'https://b'},{'title':'C','url':'https://c'}]
        seen=[]
        def answer(request):seen.append(request.url);return httpx.Response(200,json={'results':found})
        real=httpx.AsyncClient
        self.search.stop()
        try:
            with patch.object(self.web_search.httpx,'AsyncClient',lambda **kw:real(transport=httpx.MockTransport(answer),**kw)):
                results=asyncio.run(self.web_search.search('q w',2))
        finally:self.search.start()
        self.assertEqual(results,[{'title':'A','url':'https://a','snippet':'x y'},{'title':'https://b','url':'https://b','snippet':''}])
        self.assertEqual(seen[0].params['q'],'q w');self.assertEqual(seen[0].params['format'],'json')

if __name__=='__main__':unittest.main()
