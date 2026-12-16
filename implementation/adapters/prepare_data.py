from pathlib import Path
import json,hashlib,collections
ROOT=Path(__file__).resolve().parents[1];E3=ROOT.parent;V2=ROOT/'compat_v2';BATCH='main_baselines_20261127_v5'
def save(path,value):
 path.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf8',newline='\n')
def jsonl(path,rows):
 path.write_text(''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in rows),encoding='utf8',newline='\n')
aliases=json.loads((ROOT/'manifests/value_aliases_en.json').read_text(encoding='utf8'))
hashes={};report={}
fields=['ProcessStep','FailureMode','FailureCause','FailureEffect','RecommendedAction','PreventControl','DetectionMeasure','S','O','D','RPN']
import tempfile
checks=json.loads((ROOT/'input_hashes.json').read_text())
def build(stage):
 registry={}
 for name,h in checks.items():
  if name.endswith('-base-v1.json'):
   registry[Path(name).stem]={'sha256':h,'path':str(ROOT/name)}
 for domain in ['battery','wind']:
  entry=registry[domain+'-base-v1'];snapfile=Path(entry['path'])
  assert hashlib.sha256(snapfile.read_bytes()).hexdigest()==entry['sha256']
  snapshot=json.loads(snapfile.read_text(encoding='utf8'));dest=stage/'prepared_data'/domain;dest.mkdir(parents=True)
  questions=[json.loads(l) for l in (E3/f'data/{domain}/questions.jsonl').read_text(encoding='utf8').splitlines() if l.strip()]
  assert len(questions)==100 and len({q['qid'] for q in questions})==100
  assert not set().union(*(set(q) for q in questions))&{'expected_status','gold_answer','gold_evidence_sets','gold_ir','valid_routes'}
  evidence=[];docs=[];provenance={}
  for row in snapshot['records']:
   rid=row['FmeaID'];scope=row.get('ProcessStep','')
   source={'file':row['SourceFile'],'row':row['SourceRowNo']}
   for field in fields:
    value=row.get(field,'')
    if value in ['',None]:continue
    eid=f'{domain}:{rid}:{field}'
    fact={'evidence_id':eid,'domain':domain,'record_id':rid,'subject':rid,'scope':scope,'attribute':field,'value':value,'source':source}
    evidence.append(fact)
    text=f"Domain: {domain}. Record: {rid}. Object scope: {scope}. Canonical attribute: {field}. Original value: {value}. Source file: {source['file']}; row: {source['row']}. Evidence ID: {eid}."
    translation=aliases.get(domain,{}).get(rid,{}).get(field)
    if translation:text+=f" Existing frozen English alias: {translation}."
    docs.append({'id':eid,'text':text,'evidence_ids':[eid],'record_id':rid,'source':source})
    provenance[eid]=fact
  jsonl(dest/'evidence_units.jsonl',evidence)
  jsonl(dest/'lightrag_documents.jsonl',docs);save(dest/'lightrag_provenance.json',provenance)
  save(dest/'hipporag_corpus.json',[{'text':d['text'],'source_id':d['id'],'metadata':{'evidence_id':d['id']}} for d in docs])
  save(dest/'hipporag_queries.json',[{'qid':q['qid'],'question':q['question']} for q in questions])
  save(dest/'hipporag_provenance.json',provenance)
  tables=dest/'trag_tables';tables.mkdir(exist_ok=True)
  table={'table_id':domain+'-base-v1','header':['FmeaID',*fields],'rows':[[r.get(k,'') for k in ['FmeaID',*fields]] for r in snapshot['records']]}
  save(tables/'table.json',table)
  jsonl(dest/'trag_questions.jsonl',[{'qid':q['qid'],'question':q['question']} for q in questions])
  save(dest/'trag_provenance.json',{'table_id':domain+'-base-v1','evidence':provenance,'cell_mapping':{f"{i}:{j}":f"{domain}:{r['FmeaID']}:{field}" for i,r in enumerate(snapshot['records']) for j,field in enumerate(['FmeaID',*fields]) if field!='FmeaID' and r.get(field,'') not in ['',None]}})
  report[domain]={'questions':len(questions),'types':dict(collections.Counter(q['reasoning_type'] for q in questions)),'snapshot':domain+'-base-v1','records':len(snapshot['records']),'evidence_units':len(evidence)}

if __name__=='__main__':
 with tempfile.TemporaryDirectory() as tmp:
  stage=Path(tmp)
  build(stage)
  expected={name:h for name,h in checks.items() if name.startswith('prepared_data/')}
  actual={f.relative_to(stage).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in stage.rglob('*') if f.is_file()}
  if actual!=expected:raise ValueError([k for k in expected if actual.get(k)!=expected[k]])
  print('PASS: 2 domain snapshots, 18 reconstructed input files')
  import sys,shutil
  if '--export' in sys.argv:
   shutil.copytree(stage/'prepared_data',ROOT/'prepared_data')

