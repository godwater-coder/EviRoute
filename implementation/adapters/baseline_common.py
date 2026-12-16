from pathlib import Path
import json,urllib.request,urllib.error,time,hashlib,sys,os,asyncio
ROOT=Path(__file__).resolve().parents[1]
BATCH=os.environ.get('EVIR_BATCH','main_baselines_20261127_v1')
for _key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
 os.environ.setdefault(_key,os.environ.get('WORKSPACE_JOBS','4'))
sys.dont_write_bytecode=True
MODEL='qwen2.5:7b';EMBED='bge-m3'
MODEL_DIGEST='845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e'
EMBED_DIGEST='7907646426070047a77226ac3e684fbbe8410524f7b4a74d02837e43f2146bab'
MODEL_CONFIG={'model':MODEL,'model_digest':MODEL_DIGEST,'embedding_model':EMBED,'embedding_digest':EMBED_DIGEST,'generation_backend':'Ollama GPU','embedding_backend':'Ollama CPU','embedding_options':{'num_gpu':0,'num_ctx':8192,'num_thread':4},'context_limit':32768,'max_new_tokens':2048,'temperature':0}
def verify_models():
 with urllib.request.urlopen('http://127.0.0.1:11434/api/tags',timeout=10) as response:available={m['name']:m['digest'] for m in json.load(response)['models']}
 for name,digest in [(MODEL,MODEL_DIGEST),(EMBED+':latest',EMBED_DIGEST)]:
  if available.get(name)!=digest:raise RuntimeError('Frozen model digest changed: '+name)
 return dict(MODEL_CONFIG)
OUTPUT_INSTRUCTION='''Return one compact JSON object with keys status, answer, claims. status must be answered, clarify, or abstain. answer must be natural English. Use only the retrieved sources. Ask clarification when the question is materially ambiguous; abstain when information is unavailable or conflicting. claims is a list of factual assertions in the answer, each containing subject (only the original record ID such as LFP001 or TO1, never a colon-separated evidence_id; use battery or wind for domain aggregates), attribute (canonical original attribute name), value (original canonical value, not its translation). Include every factual assertion; do not add assertions absent from the answer. Do not put Chinese characters or source file names in the English answer; retain canonical original values only inside claims. For arithmetic, record a derivation object with op, field, and record_ids, while preserving the computed value. For clarify or abstain, claims should normally be empty. Do not use outside knowledge. Every status requires a nonempty, non-whitespace English answer. For clarify, write the actual clarification question in answer; for abstain, write a brief explanation in answer. Never leave answer blank.'''
ANSWER_SCHEMA={'type':'object','properties':{'status':{'type':'string','enum':['answered','clarify','abstain']},'answer':{'type':'string','minLength':1},'claims':{'type':'array','items':{'type':'object','properties':{'subject':{'type':'string','pattern':'^[A-Za-z][A-Za-z0-9_-]*$'},'attribute':{'type':'string'},'value':{'type':['string','number','boolean','null']},'derivation':{'type':'object'}},'required':['subject','attribute','value']}}},'required':['status','answer','claims']}
RAG_SYSTEM_TEMPLATE='Use only the retrieved Context to answer the user question. '+OUTPUT_INSTRUCTION+'\nContext:\n{context_data}\nAdditional instructions:\n{user_prompt}'
def load_jsonl(path):return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
def write_json(path,data):path.write_text(json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def post(endpoint,data,timeout=900):
 req=urllib.request.Request('http://127.0.0.1:11434'+endpoint,data=json.dumps(data).encode(),headers={'Content-Type':'application/json'})
 try:
  with urllib.request.urlopen(req,timeout=timeout) as f:return json.load(f)
 except urllib.error.HTTPError as exc:
  detail=exc.read().decode('utf-8',errors='replace')
  raise RuntimeError(f'Ollama HTTP {exc.code}: {detail[:2000]}') from exc
class Calls:
 def __init__(self,path,seed=20261101):self.path=path;self.seed=seed;self.records=[];self.qid=None
 def reset(self):self.records=[]
 def chat(self,messages,format=None,**kwargs):
  payload={'model':MODEL,'messages':messages,'stream':False,'options':{'temperature':0,'seed':self.seed,'num_ctx':32768,'num_predict':2048}}
  if format is not None:payload['format']=format
  started=time.perf_counter()
  try:
   result=post('/api/chat',payload)
   record={'qid':self.qid,'request':payload,'response':result,'latency_ms':(time.perf_counter()-started)*1000,'error':None}
  except Exception as exc:
   record={'qid':self.qid,'request':payload,'error':str(exc),'latency_ms':(time.perf_counter()-started)*1000}
   self.records.append(record)
   with self.path.open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
   raise
  self.records.append(record)
  with self.path.open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
  if result.get('done_reason')=='length':raise RuntimeError('Qwen output truncated at 2048 tokens')
  return result['message']['content']
 async def llm(self,prompt,system_prompt=None,history_messages=None,**kwargs):
  messages=[]
  if system_prompt:messages.append({'role':'system','content':system_prompt})
  messages.extend(history_messages or []);messages.append({'role':'user','content':prompt})
  fmt=ANSWER_SCHEMA if system_prompt and OUTPUT_INSTRUCTION in system_prompt else kwargs.get('ollama_format')
  response_format=kwargs.get('response_format') or {}
  if fmt is None and isinstance(response_format,dict):
   if response_format.get('type')=='json_object':fmt='json'
   elif response_format.get('type')=='json_schema':fmt=response_format['json_schema']['schema']
  return await asyncio.to_thread(self.chat,messages,format=fmt)
 def embed(self,texts):
  import numpy as np
  if not texts:return np.empty((0,1024),dtype='float32')
  request={'model':EMBED,'input':texts,'truncate':False,'options':{'num_gpu':0,'num_ctx':8192,'num_thread':4}}
  started=time.perf_counter()
  try:result=post('/api/embed',request)
  except Exception as exc:
   with self.path.with_name('embedding_calls.jsonl').open('a') as f:f.write(json.dumps({'qid':self.qid,'request':request,'error':str(exc),'latency_ms':(time.perf_counter()-started)*1000},ensure_ascii=False)+'\n')
   raise
  with self.path.with_name('embedding_calls.jsonl').open('a') as f:f.write(json.dumps({'qid':self.qid,'request':request,'dimensions':[len(v) for v in result.get('embeddings',[])],'prompt_eval_count':result.get('prompt_eval_count'),'latency_ms':(time.perf_counter()-started)*1000,'error':None},ensure_ascii=False)+'\n')
  vectors=np.asarray(result['embeddings'],dtype='float32')
  if not np.isfinite(vectors).all():raise ValueError('BGE-M3 returned a non-finite vector; no surrogate substitution allowed')
  if vectors.shape!=(len(texts),1024):raise ValueError('BGE-M3 vector shape mismatch: '+str(vectors.shape))
  return vectors
 async def aembed(self,texts,**kwargs):return await asyncio.to_thread(self.embed,texts)
 def stats(self):
  return {'llm_calls':len(self.records),'input_tokens':sum(r.get('response',{}).get('prompt_eval_count',0) for r in self.records),'output_tokens':sum(r.get('response',{}).get('eval_count',0) for r in self.records)}
def parse_answer(text):
 from json_repair import repair_json
 try:data=json.loads(text)
 except json.JSONDecodeError:data=json.loads(repair_json(text))
 if not isinstance(data,dict) or data.get('status') not in {'answered','clarify','abstain'} or not isinstance(data.get('answer'),str) or not data['answer'].strip() or not isinstance(data.get('claims',[]),list):raise ValueError('Invalid answer output protocol')
 return data
def questions(domain,smoke=False):
 rows=load_jsonl(ROOT.parent/f'data/{domain}/questions.jsonl')
 if not smoke:return rows
 selected=[];seen=set()
 for q in rows:
  if q['reasoning_type'] not in seen:seen.add(q['reasoning_type']);selected.append(q)
 return selected
def audit_reads(path):
 fd=os.open(str(path),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
 def hook(event,args):
  if event=='open' and isinstance(args[0],(str,bytes)):
   filename=os.fsdecode(args[0])
   if '/gold/' in filename.lower().replace('\\','/'):raise PermissionError('Gold access forbidden in model runner')
   flags=args[2] if len(args)>2 and isinstance(args[2],int) else 0
   absolute=Path(filename).absolute()
   if absolute.is_relative_to(ROOT.parent) and not absolute.is_relative_to(ROOT) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):raise PermissionError('Historical asset writes forbidden')
   os.write(fd,(json.dumps({'event':'open','path':filename})+'\n').encode())
 sys.addaudithook(hook)

def normalize_answer_language(answer,calls):
 """Translate only the surface answer; canonical claims and state remain unchanged."""
 import re
 if not re.search(r'[\u4e00-\u9fff]',answer['answer']):return answer
 schema={'type':'object','properties':{'answer':{'type':'string','pattern':r'^[^\u4e00-\u9fff]+$'}},'required':['answer']}
 text=calls.chat([{'role':'system','content':'Translate every Chinese phrase in the supplied answer into natural English, including technical terms. Do not copy Chinese text. Preserve facts, numbers, record identifiers, uncertainty and response state. Add no facts or references. Return JSON containing only answer.'},{'role':'user','content':answer['answer']}],format=schema)
 translated=json.loads(text).get('answer','').strip()
 if not translated or re.search(r'[\u4e00-\u9fff]',translated):raise ValueError('English surface normalization failed')
 return {**answer,'answer':translated,'language_normalization':{'original_answer':answer['answer'],'policy':'surface-only translation; state and canonical claims unchanged'}}
