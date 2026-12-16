from baseline_common import *
from execution_contract import formal_directory,require_frozen_protocol,validate_unit
import argparse,importlib.util,traceback,time,re
def select_evidence(claims,evidence,allowed_ids,budget=5):
 evidence=[e for e in evidence if e.get('evidence_id') in allowed_ids]
 prioritized=[]
 def add(e):
  if e.get('evidence_id') and e['evidence_id'] not in {x['evidence_id'] for x in prioritized}:prioritized.append(e)
 for c in claims:
  for e in evidence:
   if c.get('subject')==e.get('subject') and c.get('attribute')==e.get('attribute'):add(e)
  derivation=c.get('derivation') or {}
  for e in evidence:
   if e.get('subject') in derivation.get('record_ids',[]) and e.get('attribute')==derivation.get('field'):add(e)
 for e in evidence:add(e)
 return prioritized[:budget]
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--domain',choices=['battery','wind'],required=True);parser.add_argument('--action',choices=['index','smoke','formal','probe_language'],required=True);parser.add_argument('--round',type=int,choices=[1,2,3],required=True);a=parser.parse_args()
 if a.action=='formal':require_frozen_protocol('EviRoute',a.domain,a.round)
 out=(ROOT/'indexes/EviRoute'/a.domain) if a.action=='index' else ROOT/'runs'/BATCH/'smoke'/'EviRoute_uniform'/a.domain
 if a.action=='probe_language':out=ROOT/'logs'/BATCH/'eviroute_language_probe'
 if a.action=='formal':out=formal_directory('EviRoute',a.domain,a.round)
 out.mkdir(parents=True,exist_ok=False);audit_reads(out/'file_access.jsonl')
 allowed_ids={e['evidence_id'] for e in load_jsonl(ROOT/'prepared_data'/a.domain/'evidence_units.jsonl')}
 seed={1:20261101,2:20261102,3:20261103}[a.round]
 spec=importlib.util.spec_from_file_location('frozen_eviroute',ROOT/'runtime/experiment3_runtime.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 module.ROOT=ROOT/'compat_v2'
 original_http=module.model_http_json
 def configured_http(url,payload):
  if '/api/chat' in url:
   payload={**payload,'options':{**payload.get('options',{}),'seed':seed,'num_predict':min(payload.get('options',{}).get('num_predict',2048),2048),'num_ctx':32768,'temperature':0}}
  started=time.perf_counter()
  try:result=original_http(url,payload)
  except Exception as exc:
   with (out/'model_http.jsonl').open('a') as f:f.write(json.dumps({'qid':budget_state.get('qid'),'url':url,'request':payload,'error':str(exc),'latency_ms':(time.perf_counter()-started)*1000},ensure_ascii=False)+'\n')
   raise
  with (out/'model_http.jsonl').open('a') as f:f.write(json.dumps({'qid':budget_state.get('qid'),'url':url,'request':payload,'response':result,'latency_ms':(time.perf_counter()-started)*1000},ensure_ascii=False)+'\n')
  return result
 module.model_http_json=configured_http
 runtime=module.PaperRuntime(a.domain,'Full',a.domain+'-base-v1',out/'runtime')
 if runtime.config.get('model')!=MODEL or runtime.config.get('model_digest')!=MODEL_DIGEST:raise RuntimeError('EviRoute runtime model differs from frozen model')
 embedding_calls=Calls(out/'embedding_binding.jsonl',seed=seed)
 runtime.embed=lambda texts:embedding_calls.embed(texts).tolist()
 finalizer=runtime.finalize_answer;budget_state={}
 original_renderer=runtime.render_answer
 def english_renderer(question,claims,evidence):
  answer=original_renderer(question,claims,evidence)
  if re.search('[\\u4e00-\\u9fff]',answer):
   rendered=runtime.llm(module.LLM_SYSTEM+' Rewrite the supplied answer entirely in natural English while preserving its facts and numbers. Return the same JSON answer protocol; do not introduce facts or omit requested values.',{'question':question,'answer_to_translate':answer,'canonical_claims':claims,'evidence':evidence})
   translated=rendered.get('answer','').strip()
   if not translated or re.search('[\\u4e00-\\u9fff]',translated):raise ValueError('English answer normalization failed')
   budget_state.setdefault('language_normalizations',[]).append({'input':answer,'output':translated,'before_native_surface_verification':True})
   answer=translated
  return answer
 runtime.render_answer=english_renderer
 def bounded_finalize(question,ir,claims,evidence,coverage,mode='V_FULL'):
  selected=select_evidence(claims,evidence,allowed_ids)
  budget_state.update(internal_evidence=evidence,final_evidence=selected,selected_before_finalization=True)
  answer,verdict=finalizer(question,ir,claims,selected,coverage,mode)
  if verdict.get('status')=='clarify' and re.search('[\\u4e00-\\u9fff]',answer):
   translated=runtime.llm(module.LLM_SYSTEM+' The response state is clarify. Rewrite the supplied clarification entirely in English without adding facts.',{'question':question,'clarification_to_translate':answer},512).get('answer','').strip()
   if not translated or re.search('[\\u4e00-\\u9fff]',translated):raise ValueError('English clarification normalization failed')
   budget_state.setdefault('language_normalizations',[]).append({'input':answer,'output':translated,'clarification_only':True});answer=translated
  return answer,verdict
 runtime.finalize_answer=bounded_finalize
 config={**runtime.config,'seed':seed,'max_retry_new_tokens':2048,'final_atomic_evidence_budget':5,'adapter_sha256':sha(Path(__file__)),'upstream_source_sha256':sha(ROOT/'runtime/experiment3_runtime.py'),'budget_policy':'Only IDs present in the frozen public atomic evidence catalogue are eligible; identity metadata such as FmeaID is excluded. Before the native final verifier and renderer, choose up to 5 actually retrieved atomic sources: exact candidate-claim attributes first, then derivation operands, then retrieval order. This uses no Gold. Full internal retrieval is retained separately.','generation_policy':'At HTTP dispatch force temperature0, the round seed, context32768, and each request at most2048 output tokens. The old core remains byte-for-byte unchanged.','english_output_policy':'If the native renderer emits Chinese, normalize using the same Qwen before the native surface verifier; clarify-only wording is similarly normalized without changing its state. All calls and extra latency are logged.','historical_rounds_reused_in_uniform_table':False,'embedding_backend':'CPU (num_gpu=0,num_ctx=8192,num_thread=4); same frozen BGE-M3 weights, no surrogate text fallback; new isolated index','formal':a.action=='formal'}
 config.update(verify_models());config['common_binding_sha256']=sha(ROOT/'adapters/baseline_common.py')
 write_json(out/'effective_config.json',config);cfgsha=sha(out/'effective_config.json')
 if a.action=='probe_language':
  budget_state['qid']='language_probe'
  row=next(r for r in runtime.records if r.get('FailureMode') and r.get('RPN'));rid=row['FmeaID']
  claims=[{'subject':rid,'attribute':'RPN','value':row['RPN']}]
  evidence=select_evidence(claims,runtime.facts_for([rid]),allowed_ids)
  question='What is the risk priority number of record '+rid+'?'
  # Controlled surface fault injection exercises the translation boundary without modifying any data or formal method.
  original_renderer=lambda question,claims,evidence:'该记录的风险优先数为'+str(row['RPN'])+'。'
  answer=runtime.render_answer(question,claims,evidence)
  surface=runtime.llm('Check whether the English answer is fully supported by the canonical claims and supplied evidence, and introduces no facts. Return JSON only with supported and reason.',{'question':question,'answer':answer,'canonical_claims':claims,'evidence':evidence},512)
  result={'probe_kind':'controlled Chinese surface injection into the formatter; canonical source values and native surface verifier retained','valid':bool(answer.strip()) and not bool(re.search(r'[\u4e00-\u9fff]',answer)) and surface.get('supported') is True and bool(budget_state.get('language_normalizations')),'answer':answer,'surface_check':surface,'normalizations':budget_state.get('language_normalizations',[]),'config_sha256':cfgsha}
  write_json(out/'language_probe.json',result);runtime.driver.close()
  if not result['valid']:raise RuntimeError('EviRoute English normalization probe failed')
  print('ENGLISH NORMALIZATION PROBE PASSED',flush=True);return
 if a.action=='index':
  started=time.perf_counter();result=runtime.initialize();write_json(out/'build_manifest.json',{'result':result,'elapsed_seconds':time.perf_counter()-started,'config_sha256':cfgsha,'embedding_backend':'CPU; exact original input text'})
  runtime.driver.close();print('EVIRoute INDEX COMPLETE',a.domain,result,flush=True);return
 with (out/'predictions.jsonl').open('x') as stream:
  for q in questions(a.domain,a.action=='smoke'):
   budget_state.clear();budget_state['qid']=q['qid'];embedding_calls.qid=q['qid'];started=time.perf_counter()
   try:
    pred=runtime.answer(q['question'])
    original_evidence=pred.get('evidence',[])
    if budget_state:
     pred['internal_retrieved_evidence']=original_evidence
     pred['evidence']=budget_state['final_evidence']
     pred['evidence_budget_selection']={'selected_before_finalization':True,'input_evidence_ids':[e.get('evidence_id') for e in original_evidence],'final_evidence_ids':[e['evidence_id'] for e in pred['evidence']]}
    elif len(original_evidence)>5:raise ValueError('Answer bypassed budgeted finalization with too many sources')
    pred.update(qid=q['qid'],dataset_id=a.domain,method='EviRoute',round=a.round,question=q['question'],latency_ms=(time.perf_counter()-started)*1000,error=None,effective_config_sha256=cfgsha)
    pred['predicted_status']=pred.get('adjudication',{}).get('status')
    pred['retrieved_evidence_ids']=[e['evidence_id'] for e in pred.get('evidence',[]) if e.get('evidence_id')]
    pred['final_evidence_ids']=pred['retrieved_evidence_ids']
    if budget_state.get('language_normalizations'):pred['language_normalizations']=budget_state['language_normalizations']
    pred['llm_calls']=len(pred.get('usage',[]));pred['input_tokens']=sum(x.get('prompt_eval_count',0) or 0 for x in pred.get('usage',[]));pred['output_tokens']=sum(x.get('eval_count',0) or 0 for x in pred.get('usage',[]))
    if not pred.get('answer','').strip():raise ValueError('Empty EviRoute answer')
   except Exception as exc:pred={'qid':q['qid'],'dataset_id':a.domain,'method':'EviRoute','round':a.round,'question':q['question'],'answer':'','error':str(exc),'traceback':traceback.format_exc(),'latency_ms':(time.perf_counter()-started)*1000}
   stream.write(json.dumps(pred,ensure_ascii=False)+'\n');stream.flush();print(q['qid'],pred.get('error') or pred['predicted_status'],round(pred['latency_ms']),flush=True)
   if a.action=='formal' and pred.get('error'):raise RuntimeError('Formal unit aborted after recorded engineering error: '+pred['error'])
 runtime.driver.close()
 if a.action=='formal':validate_unit(out,'EviRoute',a.domain,a.round)
 print('UNIFORM SMOKE COMPLETE',a.domain,flush=True)
if __name__=='__main__':main()
