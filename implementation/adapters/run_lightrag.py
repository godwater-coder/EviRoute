import argparse,asyncio,json,time,sys,traceback
from pathlib import Path
from baseline_common import *
from execution_contract import formal_directory,require_frozen_protocol,validate_unit
from lightrag_binding import native_provider
async def main():
 parser=argparse.ArgumentParser();parser.add_argument('--domain',required=True,choices=['battery','wind']);parser.add_argument('--action',required=True,choices=['index','smoke','formal']);parser.add_argument('--round',type=int,default=1,choices=[1,2,3]);a=parser.parse_args()
 if a.action=='formal':require_frozen_protocol('LightRAG',a.domain,a.round)
 out=ROOT/('indexes' if a.action=='index' else 'runs')/(('LightRAG/'+a.domain) if a.action=='index' else BATCH+'/smoke/LightRAG/'+a.domain)
 if a.action=='formal':out=formal_directory('LightRAG',a.domain,a.round)
 out.mkdir(parents=True,exist_ok=False)
 audit_reads(out/'file_access.jsonl')
 from lightrag import LightRAG,QueryParam
 from lightrag import operate
 from lightrag_context_budget import install
 install(operate)
 from lightrag.base import DocStatus
 from lightrag.utils import EmbeddingFunc,Tokenizer
 from tokenizers import Tokenizer as HFTokenizer
 class QwenTokenizer:
  def __init__(self):self.t=HFTokenizer.from_file(str(ROOT/'compat_v2/models/qwen2.5_tokenizer/tokenizer.json'))
  def encode(self,s):return self.t.encode(s).ids
  def decode(self,ids):return self.t.decode(ids)
  def __deepcopy__(self,memo):return self
 calls=Calls(out/'llm_calls.jsonl',seed={1:20261101,2:20261102,3:20261103}[a.round])
 work=ROOT/'indexes/LightRAG'/a.domain/'storage'
 rag=LightRAG(working_dir=str(work),llm_model_func=native_provider(calls),llm_model_name=MODEL,embedding_func=EmbeddingFunc(embedding_dim=1024,max_token_size=8192,func=calls.aembed),tokenizer=Tokenizer('qwen2.5:7b',QwenTokenizer()),enable_llm_cache=False,enable_llm_cache_for_entity_extract=True,entity_extract_max_gleaning=0,entity_extraction_use_json=True,entity_extract_max_records=16,entity_extract_max_entities=8,default_embedding_timeout=900,max_parallel_insert=1,llm_model_max_async=1,embedding_func_max_async=1,addon_params={'language':'English'})
 await rag.initialize_storages()
 config={'method':'LightRAG','domain':a.domain,'seed':calls.seed,'model':MODEL,'embedding_model':EMBED,'context_limit':32768,'max_new_tokens':2048,'temperature':0,'query_mode':'mix','entity_extraction_use_json':True,'entity_extract_max_records':16,'entity_extract_max_entities':8,'extraction_schema_sha256':sha(ROOT/'adapters/lightrag_binding.py'),'final_source_budget':5,'graph_context_policy':'Native graph/vector search and graph-based chunk discovery run with nonzero graph budgets; only after native final chunk selection does the generation context use at most 5 original atomic chunks. Full native context and chunk origins are retained separately.','max_entity_tokens':6000,'max_relation_tokens':8000,'context_budget_sha256':sha(ROOT/'adapters/lightrag_context_budget.py'),'chunk_top_k':5,'repository_commit':'287fefc85e2d1e739940948ce2a9cb4a0d48f08a','adapter_sha256':sha(Path(__file__)),'formal':a.action=='formal'}
 config.update(verify_models());config['common_binding_sha256']=sha(ROOT/'adapters/baseline_common.py')
 write_json(out/'effective_config.json',config);cfgsha=sha(out/'effective_config.json')
 try:
  if a.action=='index':
   docs=load_jsonl(ROOT/'prepared_data'/a.domain/'lightrag_documents.jsonl');started=time.perf_counter()
   await rag.ainsert([d['text'] for d in docs],ids=[d['id'] for d in docs],file_paths=[d['id'] for d in docs])
   counts=await rag.doc_status.get_status_counts()
   processed=await rag.doc_status.get_docs_by_statuses([DocStatus.PROCESSED],strict=True)
   if len(processed)!=len(docs) or counts.get('failed',0):raise RuntimeError('Incomplete LightRAG index: '+str(counts))
   graph_nodes=await rag.chunk_entity_relation_graph.get_all_nodes();graph_edges=await rag.chunk_entity_relation_graph.get_all_edges()
   write_json(out/'build_manifest.json',{'documents':len(docs),'processed_documents':len(processed),'document_status_counts':counts,'entities':len(graph_nodes),'relationships':len(graph_edges),'chunks':sum(getattr(v,'chunks_count',0) or 0 for v in processed.values()),'input_sha256':sha(ROOT/'prepared_data'/a.domain/'lightrag_documents.jsonl'),'elapsed_seconds':time.perf_counter()-started,'config_sha256':cfgsha})
   print('INDEX COMPLETE',a.domain,len(docs),flush=True)
  else:
   provenance=json.loads((ROOT/'prepared_data'/a.domain/'lightrag_provenance.json').read_text())
   with (out/'predictions.jsonl').open('x') as stream:
    for q in questions(a.domain,a.action=='smoke'):
     started=time.perf_counter();calls.reset();calls.qid=q['qid']
     try:
      raw=await rag.aquery_llm(q['question'],param=QueryParam(mode='mix',top_k=60,chunk_top_k=5,max_entity_tokens=6000,max_relation_tokens=8000,max_total_tokens=30000,enable_rerank=False,user_prompt=OUTPUT_INSTRUCTION,disable_user_prompt_prefix=True),system_prompt=RAG_SYSTEM_TEMPLATE)
      chunks=raw.get('data',{}).get('chunks',[])
      ids=[]
      for c in chunks:
       eid=c.get('file_path')
       if eid not in provenance:raise ValueError('Unmapped retrieved source '+str(eid))
       if eid not in ids:ids.append(eid)
      if len(ids)>5:raise ValueError('Final source budget exceeded')
      text=raw.get('llm_response',{}).get('content','')
      if raw.get('status')=='failure' and raw.get('metadata',{}).get('failure_reason')=='no_results':answer={'status':'abstain','answer':text,'claims':[]}
      else:answer=parse_answer(text)
      answer=normalize_answer_language(answer,calls)
      pred={'qid':q['qid'],'question':q['question'],'dataset_id':a.domain,'method':'LightRAG','round':a.round,'answer':answer['answer'],'claims':answer.get('claims',[]),'status':answer['status'],'predicted_status':answer['status'],'retrieved_evidence_ids':ids,'evidence':[provenance[x] for x in ids],'retrieved_sources':chunks,'raw_context':raw,'latency_ms':(time.perf_counter()-started)*1000,'effective_config_sha256':cfgsha,'error':None,**calls.stats()}
      if answer.get('language_normalization'):pred['language_normalization']=answer['language_normalization']
     except Exception as exc:pred={'qid':q['qid'],'question':q['question'],'method':'LightRAG','dataset_id':a.domain,'round':a.round,'answer':'','error':str(exc),'traceback':traceback.format_exc(),'latency_ms':(time.perf_counter()-started)*1000}
     stream.write(json.dumps(pred,ensure_ascii=False)+'\n');stream.flush()
     print(q['qid'],pred.get('error') or pred['predicted_status'],flush=True)
     if a.action=='formal' and pred.get('error'):raise RuntimeError('Formal unit aborted after recorded engineering error: '+pred['error'])
 finally:await rag.finalize_storages()
 if a.action=='formal':validate_unit(out,'LightRAG',a.domain,a.round)
if __name__=='__main__':asyncio.run(main())
