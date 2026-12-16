import json,time,threading,uuid
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from baseline_common import Calls,post,MODEL,EMBED,OUTPUT_INSTRUCTION,ANSWER_SCHEMA
NER_SCHEMA={'type':'object','properties':{'named_entities':{'type':'array','items':{'type':'string'}}},'required':['named_entities'],'additionalProperties':False}
TRIPLES_SCHEMA={'type':'object','properties':{'triples':{'type':'array','items':{'type':'array','items':{'type':'string'},'minItems':3,'maxItems':3}}},'required':['triples'],'additionalProperties':False}
def binding_format(messages,requested=None):
 if any(OUTPUT_INSTRUCTION in m.get('content','') for m in messages):return ANSWER_SCHEMA
 system=' '.join(m.get('content','') for m in messages if m.get('role')=='system')
 if 'extract named entities from the given paragraph' in system:return NER_SCHEMA
 if 'construct an RDF (Resource Description Framework) graph' in system:return TRIPLES_SCHEMA
 if requested and requested.get('type')=='json_schema':return requested['json_schema']['schema']
 if requested and requested.get('type')=='json_object':return 'json'
 return None
class Bridge:
 def __init__(self,calls,port=18444):
  self.calls=calls;owner=self
  class Handler(BaseHTTPRequestHandler):
   def log_message(self,*args):pass
   def respond(self,status,data):
    body=json.dumps(data).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
   def do_POST(self):
    try:
     data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
     if self.path=='/v1/chat/completions':
      if data.get('model')!=MODEL:raise ValueError('Only frozen Qwen model allowed')
      fmt=binding_format(data['messages'],data.get('response_format'))
      text=owner.calls.chat(data['messages'],format=fmt)
      response=owner.calls.records[-1]['response'];inp=response.get('prompt_eval_count',0);out=response.get('eval_count',0)
      self.respond(200,{'id':'local-'+str(uuid.uuid4()),'object':'chat.completion','created':int(time.time()),'model':MODEL,'choices':[{'index':0,'message':{'role':'assistant','content':text},'finish_reason':'length' if response.get('done_reason')=='length' else 'stop'}],'usage':{'prompt_tokens':inp,'completion_tokens':out,'total_tokens':inp+out}})
     elif self.path=='/v1/embeddings':
      if data.get('model')!=EMBED:raise ValueError('Only frozen BGE-M3 allowed')
      texts=data['input'];texts=[texts] if isinstance(texts,str) else texts
      vectors=owner.calls.embed(texts).tolist()
      self.respond(200,{'object':'list','model':EMBED,'data':[{'object':'embedding','index':i,'embedding':v} for i,v in enumerate(vectors)],'usage':{'prompt_tokens':0,'total_tokens':0}})
     else:self.respond(404,{'error':{'message':'Unknown endpoint'}})
    except Exception as exc:self.respond(500,{'error':{'message':str(exc),'type':'local_model_error'}})
  self.server=ThreadingHTTPServer(('127.0.0.1',port),Handler);self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
 def start(self):self.thread.start()
 def close(self):self.server.shutdown();self.server.server_close();self.thread.join()
