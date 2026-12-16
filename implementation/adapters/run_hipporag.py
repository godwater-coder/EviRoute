from baseline_common import *
from execution_contract import formal_directory,require_frozen_protocol,validate_unit
from ollama_openai_bridge import Bridge
import argparse,time,types,traceback,dataclasses
def disable_query_response_cache(hip):
 visited=set()
 for llm in [hip.llm_model,hip.extraction_llm,hip.qa_llm]:
  if id(llm) in visited:continue
  visited.add(id(llm));uncached=type(llm).infer.__wrapped__
  def no_cache(self,*args,_original=uncached,**kwargs):
   message,metadata=_original(self,*args,**kwargs)
   return message,metadata,False
  llm.infer=types.MethodType(no_cache,llm)
 # DSPyFilter captures this bound method in its constructor, before instance overrides.
 if hip.rerank_filter is not None:
  hip.rerank_filter.llm_infer_fn=hip.extraction_llm.infer
  if hip.rerank_filter.llm_infer_fn!=hip.extraction_llm.infer:raise RuntimeError('Reranker still points to the cached inference method')
 return {'instance_models_bypassed':len(visited),'captured_rerank_callback_rebound':hip.rerank_filter is not None,'policy':'All query-stage model callbacks, including the constructor-captured fact reranker, use unwrapped native inference; no cache read/write.'}

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--domain',choices=['battery','wind'],required=True);parser.add_argument('--action',choices=['index','smoke','formal'],required=True);parser.add_argument('--probe',action='store_true');parser.add_argument('--round',type=int,choices=[1,2,3],default=1);a=parser.parse_args()
 if a.probe and (a.action!='index' or a.domain!='battery'):raise ValueError('Binding probe is an index-only battery check')
 if a.action=='formal':require_frozen_protocol('HippoRAG',a.domain,a.round)
 out=ROOT/('indexes' if a.action=='index' else 'runs')/(('HippoRAG/'+a.domain) if a.action=='index' else BATCH+'/smoke/HippoRAG/'+a.domain)
 if a.probe:out=ROOT/'logs'/BATCH/'hipporag_binding_probe_v4'
 if a.action=='formal':out=formal_directory('HippoRAG',a.domain,a.round)
 out.mkdir(parents=True,exist_ok=False);audit_reads(out/'file_access.jsonl')
 calls=Calls(out/'llm_calls.jsonl',seed={1:20261101,2:20261102,3:20261103}[a.round]);bridge=Bridge(calls);bridge.start()
 from hipporag import HippoRAG
 from hipporag.utils.config_utils import BaseConfig
 from hipporag.utils.misc_utils import Chunk
 config=BaseConfig(llm_name=MODEL,llm_base_url='http://127.0.0.1:18444/v1',embedding_model_name=EMBED,embedding_provider='openai',embedding_base_url='http://127.0.0.1:18444/v1',seed=20261101,temperature=0,max_new_tokens=2048,openie_max_workers=1,openie_ner_max_tokens=2048,openie_triple_max_tokens=2048,retrieval_top_k=200,qa_top_k=5,max_qa_steps=1)
 hip=None
 try:
  hip=HippoRAG(global_config=config,save_dir=str((out/'storage') if a.probe else ROOT/'indexes/HippoRAG'/a.domain/'storage'))
  # The bridge applies the per-query round seed; extraction provenance remains frozen at index seed.
  # Bypass the upstream response cache so repeated rounds always invoke the local model.
  cache_bindings=disable_query_response_cache(hip)
  cache_files={str(p):sha(p) for p in (ROOT/'indexes/HippoRAG'/a.domain/'storage/llm_cache').glob('*.sqlite')}
  render=hip.prompt_template_manager.render
  def output_format(name,**kwargs):
   messages=render(name=name,**kwargs)
   if name.startswith('rag_qa_'):
    messages=[dict(m) for m in messages]
    messages[0]['content']+='\n'+OUTPUT_INSTRUCTION
   return messages
  hip.prompt_template_manager.render=output_format
  cfg={'method':'HippoRAG 2','domain':a.domain,'seed':calls.seed,'index_seed':20261101,'model':MODEL,'embedding_model':EMBED,'context_limit':32768,'max_new_tokens':2048,'temperature':0,'final_source_budget':5,'response_cache':False,'query_cache_bindings':cache_bindings,'repository_commit':'d5c8329422e0a0b834a15874545cb6a74b4f9b26','native_config':dataclasses.asdict(config),'adapter_sha256':sha(Path(__file__)),'bridge_sha256':sha(ROOT/'adapters/ollama_openai_bridge.py'),'openie_output_binding':'Native named_entities/triples JSON schemas; no added semantic content or quantity caps; actual length finish reason propagated','formal':a.action=='formal'}
  cfg.update(verify_models());cfg['common_binding_sha256']=sha(ROOT/'adapters/baseline_common.py')
  write_json(out/'effective_config.json',cfg);cfgsha=sha(out/'effective_config.json')
  if a.action=='index':
   docs=json.loads((ROOT/'prepared_data'/a.domain/'hipporag_corpus.json').read_text());started=time.perf_counter()
   if a.probe:docs=[d for d in docs if d['source_id'] in {'battery:LFP001:RPN','battery:LFP021:FailureMode','battery:LFP013:FailureCause','battery:LFP012:FailureMode'}]
   hip.index(docs=[Chunk(content=d['text'],source_id=d['source_id'],metadata=d.get('metadata',{})) for d in docs])
   indexed_passages=len(hip.chunk_embedding_store.get_all_ids())
   if indexed_passages!=len(docs):raise RuntimeError('HippoRAG passage count mismatch')
   write_json(out/'build_manifest.json',{'documents':len(docs),'indexed_passages':indexed_passages,'input_sha256':sha(ROOT/'prepared_data'/a.domain/'hipporag_corpus.json'),'elapsed_seconds':time.perf_counter()-started,'vertices':hip.graph.vcount(),'edges':hip.graph.ecount(),'facts':len(hip.fact_embedding_store.get_all_ids()),'entities':len(hip.entity_embedding_store.get_all_ids()),'failed_extractions':0,'config_sha256':cfgsha})
   print('INDEX COMPLETE',a.domain,len(docs),flush=True)
   if a.probe:
    solutions,responses,metadata=hip.rag_qa(queries=['What is the RPN of LFP001?'])
    parsed=parse_answer(responses[0]);write_json(out/'probe_result.json',{'raw':responses,'answer':parsed,'metadata':metadata,'retrieved_docs':solutions[0].docs});print('HIPPO PROBE',parsed,flush=True)
  else:
   provenance=json.loads((ROOT/'prepared_data'/a.domain/'hipporag_provenance.json').read_text())
   corpus=json.loads((ROOT/'prepared_data'/a.domain/'hipporag_corpus.json').read_text());text_id={d['text']:d['source_id'] for d in corpus}
   with (out/'predictions.jsonl').open('x') as stream:
    for q in questions(a.domain,a.action=='smoke'):
     calls.reset();calls.qid=q['qid'];started=time.perf_counter()
     try:
      solutions,raw_answers,metadata=hip.rag_qa(queries=[q['question']]);solution=solutions[0]
      ids=[text_id[text] for text in solution.docs[:5]]
      if len(ids)>5:raise ValueError('Final source budget exceeded')
      answer=normalize_answer_language(parse_answer(raw_answers[0]),calls)
      pred={'qid':q['qid'],'question':q['question'],'method':'HippoRAG 2','dataset_id':a.domain,'round':a.round,'answer':answer['answer'],'claims':answer.get('claims',[]),'status':answer['status'],'predicted_status':answer['status'],'retrieved_evidence_ids':ids,'evidence':[provenance[x] for x in ids],'retrieved_sources':getattr(solution,'doc_metadata',None),'raw_context':{'docs':solution.docs,'graph_seeds':getattr(solution,'graph_seeds',None),'metadata':metadata,'response':raw_answers[0]},'latency_ms':(time.perf_counter()-started)*1000,'effective_config_sha256':cfgsha,'error':None,**calls.stats()}
      if answer.get('language_normalization'):pred['language_normalization']=answer['language_normalization']
     except Exception as exc:pred={'qid':q['qid'],'question':q['question'],'method':'HippoRAG 2','dataset_id':a.domain,'round':a.round,'answer':'','error':str(exc),'traceback':traceback.format_exc(),'latency_ms':(time.perf_counter()-started)*1000}
     stream.write(json.dumps(pred,ensure_ascii=False,default=str)+'\n');stream.flush();print(q['qid'],pred.get('error') or pred['predicted_status'],flush=True)
     if a.action=='formal' and pred.get('error'):raise RuntimeError('Formal unit aborted after recorded engineering error: '+pred['error'])
 finally:
  if hip:hip.close()
  bridge.close()
 if a.action!='index':
  after_cache={str(p):sha(p) for p in (ROOT/'indexes/HippoRAG'/a.domain/'storage/llm_cache').glob('*.sqlite')}
  audit={'valid':cache_files==after_cache,'bindings':cache_bindings,'sqlite_before':cache_files,'sqlite_after':after_cache}
  write_json(out/'query_cache_audit.json',audit)
  if not audit['valid']:raise RuntimeError('Query-stage SQLite response cache changed despite cache bypass')
 if a.action=='formal':validate_unit(out,'HippoRAG',a.domain,a.round)
if __name__=='__main__':main()
