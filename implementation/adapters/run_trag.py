from baseline_common import *
from execution_contract import formal_directory,require_frozen_protocol,validate_unit
import argparse,ast,types,pickle,collections,time,traceback
def load_functions(path,namespace):
 tree=ast.parse(path.read_text());tree.body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))]
 exec(compile(ast.fix_missing_locations(tree),str(path),'exec'),namespace)
 return namespace
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--domain',required=True,choices=['battery','wind']);parser.add_argument('--action',required=True,choices=['index','smoke','formal']);parser.add_argument('--round',default=1,type=int,choices=[1,2,3]);a=parser.parse_args()
 if a.action=='formal':require_frozen_protocol('T-RAG',a.domain,a.round)
 out=ROOT/('indexes' if a.action=='index' else 'runs')/(('T-RAG/'+a.domain) if a.action=='index' else BATCH+'/smoke/T-RAG/'+a.domain)
 if a.action=='formal':out=formal_directory('T-RAG',a.domain,a.round)
 out.mkdir(parents=True,exist_ok=False);audit_reads(out/'file_access.jsonl')
 import numpy as np,torch,spacy,re,math
 import pandas as pd
 import torch.nn.functional as F
 from tqdm import tqdm,trange
 from sklearn.feature_extraction.text import TfidfVectorizer
 from sklearn.metrics.pairwise import cosine_similarity
 from sklearn.cluster import KMeans
 from sklearn.preprocessing import normalize
 calls=Calls(out/'llm_calls.jsonl',seed={1:20261101,2:20261102,3:20261103}[a.round])
 class BGE:
  def __init__(self):self.cache={}
  def encode(self,texts,convert_to_tensor=False,device=None,**kwargs):
   single=isinstance(texts,str);texts=[texts] if single else texts
   missing=list(dict.fromkeys(t for t in texts if t not in self.cache))
   for start in range(0,len(missing),32):
    batch=missing[start:start+32];vectors=calls.embed(batch)
    self.cache.update(zip(batch,vectors))
   arr=np.asarray([self.cache[t] for t in texts],dtype='float32')
   if single:arr=arr[0]
   return torch.tensor(arr,device=device or 'cpu') if convert_to_tensor else arr
 model=BGE();nlp=spacy.load('en_core_web_sm');device=torch.device('cpu')
 source=ROOT/'source/T-RAG/src'
 namespace={'np':np,'torch':torch,'F':F,'re':re,'math':math,'pd':pd,'tqdm':tqdm,'trange':trange,'json':json,'defaultdict':collections.defaultdict,'nlp':nlp,'model':model,'device':device}
 cluster=source/'table2graph/cluster/table_cluster_sentencetransformer.py'
 subgraph=source/'table2graph/subgraph_retrieve/subgraph_retrieve_sentencetransformer.py'
 downstream=source/'downstream_inference/call_llm.py'
 namespace.update(TfidfVectorizer=TfidfVectorizer,cosine_similarity=cosine_similarity,KMeans=KMeans,normalize=normalize)
 for path in [cluster,subgraph,downstream]:load_functions(path,namespace)
 prepared=ROOT/'prepared_data'/a.domain
 original=json.loads((prepared/'trag_tables/table.json').read_text())
 evidence=load_jsonl(prepared/'evidence_units.jsonl');facts={x['evidence_id']:x for x in evidence}
 docs=load_jsonl(prepared/'lightrag_documents.jsonl');texts={x['id']:x['text'] for x in docs}
 tables=[]
 for i,row in enumerate(original['rows']):
  tables.append({'table_idx':len(tables),'source_table_idx':a.domain,'caption':a.domain+' row '+row[0],'table':{'header':original['header'],'rows':[row]},'evidence_ids':[f"{a.domain}:{row[0]}:{field}" for field,value in zip(original['header'][1:],row[1:]) if value not in ['',None]]})
 for j,field in enumerate(original['header'][1:],1):
  rows=[[row[0],row[j]] for row in original['rows'] if row[j] not in ['',None]]
  tables.append({'table_idx':len(tables),'source_table_idx':a.domain,'caption':a.domain+' column '+field,'table':{'header':['FmeaID',field],'rows':rows},'evidence_ids':[f"{a.domain}:{r[0]}:{field}" for r in rows]})
 storage=ROOT/'indexes/T-RAG'/a.domain/'storage';storage.mkdir(parents=True,exist_ok=True);indexfile=storage/'index.pkl'
 config={'method':'T-RAG','domain':a.domain,'seed':calls.seed,'seed_not_supported':['native KMeans index fixes random_state=42; query retrieval is deterministic'],'model':MODEL,'embedding_model':EMBED,'temperature':0,'context_limit':32768,'max_new_tokens':2048,'final_source_budget':5,'n_clusters':3,'typical_k':3,'pagerank_alpha':0.85,'pagerank_max_iter':50,'pagerank_tol':1e-6,'repository_commit':'a156dc321e721b6f6c8018c5d48eb367c4d9f83a','native_source_hashes':{str(f.relative_to(ROOT)):sha(f) for f in [cluster,subgraph,downstream]},'adapter_sha256':sha(Path(__file__)),'coarse_selection':'Union of predicted native structure, TFIDF and semantic clusters; evaluation functions that inspect gold table IDs are never called.','final_context_selection':'BGE-M3 cell ranking within native subgraph-retrieved tables, limited to five original cells with row/column provenance.','formal':a.action=='formal'}
 config.update(verify_models());config['common_binding_sha256']=sha(ROOT/'adapters/baseline_common.py')
 write_json(out/'effective_config.json',config);cfgsha=sha(out/'effective_config.json')
 if a.action=='index':
  started=time.perf_counter()
  sentences=[namespace['linearize_table'](table) for table in tables]
  km,features,indices,typical=namespace['process_dataset'](sentences,n_clusters=3,k=3)
  table_vecs=model.encode(sentences);cell_ids=list(facts);cell_vecs=model.encode([texts[x] for x in cell_ids])
  with indexfile.open('xb') as f:pickle.dump({'kmeans':km,'features':features,'indices':indices,'typical':typical,'tables':tables,'table_vectors':table_vecs,'cell_ids':cell_ids,'cell_vectors':cell_vecs,'embedding_cache':model.cache},f)
  write_json(out/'build_manifest.json',{'source_tables':1,'derived_tables':len(tables),'rows':len(original['rows']),'columns':len(original['header']),'hyperedges':{k:len(v) for k,v in indices.items()},'elapsed_seconds':time.perf_counter()-started,'index_sha256':sha(indexfile)})
  print('INDEX COMPLETE',a.domain,len(tables),flush=True);return
 with indexfile.open('rb') as f:index=pickle.load(f)
 model.cache=index['embedding_cache'];tables=index['tables']
 with (out/'predictions.jsonl').open('x') as stream:
  for q in questions(a.domain,a.action=='smoke'):
   started=time.perf_counter();calls.reset();calls.qid=q['qid']
   try:
    clusters=namespace['find_best_cluster'](q['question'],index['typical'])
    candidates=sorted(set(i for metric,cid in clusters.items() for i in index['indices'][metric][cid]))
    current={i:{'table_embedding':torch.tensor(index['table_vectors'][i])} for i in candidates}
    S,R,indices=namespace['build_similarity_matrix'](current,similarity_threshold=0.3);P=namespace['build_transition_matrix'](S);personal=namespace['compute_personalization_vector'](q['question'],model,R)
    scores=namespace['run_pagerank_gpu'](P,personal,alpha=0.85,max_iter=50,tol=1e-6)
    ranked=sorted(zip(indices,scores.tolist()),key=lambda x:(-x[1],x[0]))
    selected_tables=[i for i,_ in ranked[:min(5,len(ranked))]]
    allowed={eid for i in selected_tables for eid in tables[i]['evidence_ids']}
    qvector=model.encode(q['question']);qvector=qvector/(np.linalg.norm(qvector)+1e-12);vecs=index['cell_vectors'];vecs=vecs/(np.linalg.norm(vecs,axis=1,keepdims=True)+1e-12)
    cell_scores=vecs@qvector;ranked_cells=sorted([(eid,float(cell_scores[j])) for j,eid in enumerate(index['cell_ids']) if eid in allowed],key=lambda x:(-x[1],x[0]));ids=[eid for eid,_ in ranked_cells[:5]]
    final_tables=[{'caption':a.domain+' record '+facts[eid]['subject'],'table':{'header':['FmeaID',facts[eid]['attribute']],'rows':[[facts[eid]['subject'],facts[eid]['value']]]}} for eid in ids]
    context='\n'.join(namespace['table_to_html'](table) for table in final_tables)
    text=calls.chat([{'role':'system','content':'You are an expert in tabular data analysis. Answer from the retrieved table cells. '+OUTPUT_INSTRUCTION},{'role':'user','content':'Question: '+q['question']+'\nRetrieved graph-ranked tables:\n'+context}],format=ANSWER_SCHEMA)
    answer=normalize_answer_language(parse_answer(text),calls)
    pred={'qid':q['qid'],'question':q['question'],'method':'T-RAG','dataset_id':a.domain,'round':a.round,'answer':answer['answer'],'claims':answer.get('claims',[]),'status':answer['status'],'predicted_status':answer['status'],'retrieved_evidence_ids':ids,'evidence':[facts[eid] for eid in ids],'retrieved_sources':final_tables,'raw_context':{'predicted_clusters':clusters,'candidate_tables':candidates,'table_ranking':ranked,'selected_tables':selected_tables,'candidate_cells':ranked_cells,'final_context':context,'response':text},'latency_ms':(time.perf_counter()-started)*1000,'effective_config_sha256':cfgsha,'error':None,**calls.stats()}
    if answer.get('language_normalization'):pred['language_normalization']=answer['language_normalization']
   except Exception as exc:pred={'qid':q['qid'],'question':q['question'],'method':'T-RAG','dataset_id':a.domain,'round':a.round,'answer':'','error':str(exc),'traceback':traceback.format_exc(),'latency_ms':(time.perf_counter()-started)*1000}
   stream.write(json.dumps(pred,ensure_ascii=False,default=str)+'\n');stream.flush();print(q['qid'],pred.get('error') or pred['predicted_status'],flush=True)
   if a.action=='formal' and pred.get('error'):raise RuntimeError('Formal unit aborted after recorded engineering error: '+pred['error'])
 if a.action=='formal':validate_unit(out,'T-RAG',a.domain,a.round)
if __name__=='__main__':main()
