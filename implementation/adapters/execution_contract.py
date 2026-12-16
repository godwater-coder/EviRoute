"""Formal-run checks shared by every new method; no Gold data is read here."""
from pathlib import Path
import ast,hashlib,json,math,re,subprocess
from baseline_common import ROOT,BATCH,sha,load_jsonl,questions,verify_models,write_json
METHOD_LABELS={'EviRoute':'EviRoute','LightRAG':'LightRAG','HippoRAG':'HippoRAG 2','T-RAG':'T-RAG'}
SEEDS={1:20261101,2:20261102,3:20261103}
def formal_directory(method,domain,round_no):
 return ROOT/'runs'/BATCH/'formal'/method/domain/f'round_{round_no}'
def require_frozen_protocol(method,domain,round_no):
 gate=ROOT/'manifests'/BATCH/'protocol_freeze.json'
 if not gate.is_file():raise RuntimeError('Formal execution requires protocol_freeze.json')
 frozen=json.loads(gate.read_text())
 if frozen.get('formal_run_allowed') is not True:raise RuntimeError('Formal execution is not enabled')
 for name,digest in frozen['adapter_files'].items():
  if sha(ROOT/'adapters'/name)!=digest:raise RuntimeError('Adapter changed after freeze: '+name)
 for name,digest in frozen['public_assets'].items():
  if '/gold/' in str(Path(name).resolve()).casefold().replace('\\','/'):raise RuntimeError('Gold must never be a model-runner public asset')
  if sha(Path(name))!=digest:raise RuntimeError('Frozen asset changed: '+name)
 for name,version in frozen['repositories'].items():
  path=ROOT/'source'/name
  commit=subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
  status=subprocess.check_output(['git','-C',str(path),'status','--porcelain'],text=True).strip()
  if commit!=version['commit'] or status:raise RuntimeError('Upstream source changed: '+name)
 if not (ROOT/'indexes'/method/domain/'build_manifest.json').exists():raise RuntimeError('Missing frozen method index')
 if round_no not in SEEDS:raise ValueError('Invalid round')
 verify_models()
 return frozen
def validate_unit(out,method,domain,round_no,expected_count=100,write_result=True):
 rows=load_jsonl(out/'predictions.jsonl')
 expected={q['qid']:q for q in questions(domain,expected_count==6)}
 cfg=json.loads((out/'effective_config.json').read_text());digest=sha(out/'effective_config.json')
 errors=[]
 if expected_count==100 and cfg.get('formal') is not True:errors.append('not declared a formal unit')
 if len(rows)!=expected_count or len({x.get('qid') for x in rows})!=expected_count:errors.append('row/qid count')
 if {x.get('qid') for x in rows}!=set(expected):errors.append('qid set')
 catalog={x['evidence_id']:x for x in load_jsonl(ROOT/'prepared_data'/domain/'evidence_units.jsonl')}
 for pred in rows:
  qid=pred.get('qid');prefix=str(qid)+': '
  if pred.get('error'):errors.append(prefix+'engineering error '+str(pred['error']));continue
  if pred.get('question')!=expected.get(qid,{}).get('question'):errors.append(prefix+'question text')
  if pred.get('dataset_id')!=domain or pred.get('round')!=round_no or pred.get('method')!=METHOD_LABELS[method]:errors.append(prefix+'unit identity')
  if not pred.get('answer','').strip() or re.search(r'[\u4e00-\u9fff]',pred['answer']):errors.append(prefix+'empty/non-English answer')
  if pred.get('predicted_status') not in {'answered','clarify','abstain'}:errors.append(prefix+'status')
  if pred.get('effective_config_sha256')!=digest:errors.append(prefix+'configuration hash')
  latency=pred.get('latency_ms')
  if not isinstance(latency,(int,float)) or not math.isfinite(latency) or latency<0:errors.append(prefix+'latency')
  ids=pred.get('retrieved_evidence_ids',[])
  if len(ids)>5 or len(set(ids))!=len(ids) or set(ids)-catalog.keys():errors.append(prefix+'evidence budget/provenance')
  evidence=pred.get('evidence',[])
  if [x.get('evidence_id') for x in evidence]!=ids:errors.append(prefix+'evidence/ID mismatch')
  for item in evidence:
   original=catalog.get(item.get('evidence_id'))
   if original and any(str(item.get(k,''))!=str(original[k]) for k in ['subject','attribute']):errors.append(prefix+'source content mismatch')
   if original:
    try:value_matches=math.isclose(float(item.get('value')),float(original['value']),rel_tol=1e-8,abs_tol=1e-8)
    except (ValueError,TypeError):value_matches=str(item.get('value'))==str(original['value'])
    if not value_matches:errors.append(prefix+'source value mismatch')
  if not isinstance(pred.get('llm_calls'),int) or pred['llm_calls']<0:errors.append(prefix+'LLM call accounting')
 if cfg.get('seed')!=SEEDS[round_no] or cfg.get('context_limit')!=32768 or cfg.get('max_new_tokens')!=2048 or cfg.get('temperature')!=0:errors.append('generation parameters')
 models=verify_models()
 for field in ['model_digest','embedding_digest']:
  if cfg.get(field)!=models[field]:errors.append(field)
 access=load_jsonl(out/'file_access.jsonl')
 if any('/gold/' in row.get('path','').lower().replace('\\','/') for row in access):errors.append('Gold file access')
 callfile=out/('model_http.jsonl' if method=='EviRoute' else 'llm_calls.jsonl')
 calls=load_jsonl(callfile) if callfile.exists() else []
 # Every logged actual model request must match the declared round parameters.
 for record in calls:
  request=record.get('request',{})
  if method=='EviRoute' and '/api/chat' not in record.get('url',''):continue
  options=request.get('options',{})
  if request.get('model')!=models['model'] or options.get('seed')!=SEEDS[round_no] or options.get('temperature')!=0 or options.get('num_ctx')!=32768 or options.get('num_predict',0)>2048:errors.append('actual model request differs from config')
  # Native recovered attempts remain visible; completed prediction schemas must be valid.
 light_audit=[]
 if method=='LightRAG':
  from lightrag_source_audit import audit_prediction
  if cfg.get('max_entity_tokens',0)<=0 or cfg.get('max_relation_tokens',0)<=0:errors.append('Graph chunk discovery budgets were disabled before source selection')
  for pred in rows:
   if pred.get('error'):continue
   try:light_audit.append(audit_prediction(pred,calls))
   except (ValueError,KeyError,TypeError) as exc:errors.append(str(pred.get('qid'))+': LightRAG source audit: '+str(exc))
  if not any(r['graph_entities'] or r['graph_relationships'] for r in light_audit):errors.append('No actual native graph context was demonstrated in the complete unit')
 if method=='HippoRAG' and (out/'query_cache_audit.json').exists():
  cache=json.loads((out/'query_cache_audit.json').read_text())
  if cache.get('valid') is not True or cache.get('sqlite_before')!=cache.get('sqlite_after') or not cache.get('bindings',{}).get('captured_rerank_callback_rebound'):errors.append('Query response cache bypass audit failed')
 elif method=='HippoRAG':errors.append('Missing query response cache audit')
 result={'valid':not errors,'method':METHOD_LABELS[method],'domain':domain,'round':round_no,'records':len(rows),'config_sha256':digest,'prediction_sha256':sha(out/'predictions.jsonl'),'model_requests':len(calls),'truncated_attempts':sum(r.get('response',{}).get('done_reason')=='length' for r in calls),'failed_model_attempts':sum(bool(r.get('error')) for r in calls),'errors':errors}
 if method=='LightRAG':result['source_context_audit']={'queries_with_native_graph':sum(bool(x['graph_entities'] or x['graph_relationships']) for x in light_audit),'graph_marked_final_chunks':sum(x['graph_marked_chunks'] for x in light_audit),'actual_generation_requests_checked':sum(x['generation_requests_checked'] for x in light_audit)}
 if write_result:write_json(out/'validation.json',result)
 if errors:raise RuntimeError('Unit validation failed: '+json.dumps(errors[:12]))
 return result

def _validate_eviroute_retained(manifest=None):
 file=ROOT/'manifests'/BATCH/'retained_units.json'
 if not file.exists():return {'valid':True,'units':[]}
 manifest=manifest if manifest is not None else json.loads(file.read_text());old_path=Path(manifest['source_protocol_freeze'])
 if not old_path.resolve().is_relative_to((ROOT/'manifests').resolve()) or sha(old_path)!=manifest['source_protocol_freeze_sha256']:raise RuntimeError('Retained source freeze differs')
 old=json.loads(old_path.read_text());commit=old['adapter_commit']
 if commit!=manifest['source_adapter_commit']:raise RuntimeError('Retained adapter commit differs')
 previous=subprocess.check_output(['git','-C',str(ROOT/'adapters'),'show',commit+':baseline_common.py'])
 current=(ROOT/'adapters/baseline_common.py').read_bytes()
 def schema_literal(source):
  nodes=[n for n in ast.parse(source).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='ANSWER_SCHEMA' for t in n.targets)]
  if len(nodes)!=1:raise RuntimeError('Unexpected output schema definition')
  return ast.literal_eval(nodes[0].value)
 expected_schema=schema_literal(previous)
 expected_schema['properties']['answer'].update(minLength=1)
 if schema_literal(current)!=expected_schema:raise RuntimeError('Output schema changed beyond the nonblank answer constraint unused by EviRoute')
 def instruction_literal(source):
  nodes=[n for n in ast.parse(source).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='OUTPUT_INSTRUCTION' for t in n.targets)]
  if len(nodes)!=1:raise RuntimeError('Unexpected baseline output instruction definition')
  return ast.literal_eval(nodes[0].value)
 if instruction_literal(current)!=instruction_literal(previous)+' Every status requires a nonempty, non-whitespace English answer. For clarify, write the actual clarification question in answer; for abstain, write a brief explanation in answer. Never leave answer blank.':raise RuntimeError('Baseline output instruction changed beyond the explicit nonblank response rule unused by EviRoute')
 def unaffected_ast(source):
  nodes=[]
  for n in ast.parse(source).body:
   if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name=='normalize_answer_language':continue
   if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in {'ANSWER_SCHEMA','OUTPUT_INSTRUCTION'} for t in n.targets):continue
   nodes.append(n)
  return ast.dump(ast.Module(body=nodes,type_ignores=[]),include_attributes=False)
 if unaffected_ast(previous)!=unaffected_ast(current):raise RuntimeError('Common code used by EviRoute changed beyond its unused output helpers')
 source=ROOT/'adapters/run_eviroute_uniform.py'
 if sha(source)!=old['adapter_files']['run_eviroute_uniform.py']:raise RuntimeError('Retained EviRoute adapter is no longer identical')
 if any(name in source.read_text() for name in ['normalize_answer_language(', 'ANSWER_SCHEMA', 'OUTPUT_INSTRUCTION', 'RAG_SYSTEM_TEMPLATE']):raise RuntimeError('EviRoute references altered output helpers')
 for name,digest in old['public_assets'].items():
  if '/gold/' in str(Path(name).resolve()).lower():raise RuntimeError('Retained public asset must not include Gold')
  if sha(Path(name))!=digest:raise RuntimeError('Retained public input changed: '+name)
 units=manifest['units'];expected={('EviRoute',d,n) for d in ['battery','wind'] for n in [1,2,3]}
 if len(units)!=6 or {(u['method'],u['domain'],u['round']) for u in units}!=expected:raise RuntimeError('Retained whole-unit matrix differs')
 previous_sha=hashlib.sha256(previous).hexdigest()
 for unit in units:
  out=Path(unit['output'])
  if not out.resolve().is_relative_to((ROOT/'runs').resolve()):raise RuntimeError('Retained unit outside run root')
  if sha(out/'predictions.jsonl')!=unit['prediction_sha256'] or sha(out/'effective_config.json')!=unit['config_sha256']:raise RuntimeError('Retained raw unit changed')
  cfg=json.loads((out/'effective_config.json').read_text())
  if cfg['common_binding_sha256']!=previous_sha or cfg['adapter_sha256']!=sha(source) or cfg['upstream_source_sha256']!=sha(ROOT/'runtime/experiment3_runtime.py'):raise RuntimeError('Retained executable source bindings differ')
  validate_unit(out,'EviRoute',unit['domain'],unit['round'],write_result=False)
  calls=[c for c in load_jsonl(out/'model_http.jsonl') if '/api/chat' in c.get('url','')]
  if {c.get('qid') for c in calls}!={r['qid'] for r in load_jsonl(out/'predictions.jsonl')}:raise RuntimeError('Retained actual request qid coverage differs')
 return {'valid':True,'units':units,'source_adapter_commit':commit,'old_common_sha256':previous_sha,'current_common_sha256':hashlib.sha256(current).hexdigest(),'unchanged_ast_excluding_eviroute_unused_output_helpers_sha256':hashlib.sha256(unaffected_ast(current).encode()).hexdigest(),'scope':'Only baseline output instruction, nonblank answer schema and surface translator changed; none is used by EviRoute. EviRoute adapter and every other shared definition are identical; original whole runs retain original hashes and actual seeded requests. No scores or Gold used for selection.'}


def validate_retained_units():
 file=ROOT/'manifests'/BATCH/'retained_units.json'
 if not file.exists():return {'valid':True,'units':[]}
 manifest=json.loads(file.read_text())
 if 'groups' not in manifest:return _validate_eviroute_retained(manifest)
 proofs=[];units=[]
 for group in manifest['groups']:
  if group['method']=='EviRoute':
   proof=_validate_eviroute_retained(group);proofs.append(proof);units.extend(proof['units']);continue
  if group['method']!='LightRAG':raise RuntimeError('Unsupported retained method')
  path=Path(group['source_protocol_freeze'])
  if not path.resolve().is_relative_to((ROOT/'manifests').resolve()) or sha(path)!=group['source_protocol_freeze_sha256']:raise RuntimeError('Retained LightRAG freeze changed')
  old=json.loads(path.read_text());commit=old['adapter_commit']
  if commit!=group['source_adapter_commit']:raise RuntimeError('Retained LightRAG commit mismatch')
  dependencies=['run_lightrag.py','baseline_common.py','lightrag_binding.py','lightrag_context_budget.py','lightrag_source_audit.py']
  for name in dependencies:
   if sha(ROOT/'adapters'/name)!=old['adapter_files'][name]:raise RuntimeError('Retained LightRAG dependency changed: '+name)
  for name,digest in old['public_assets'].items():
   if '/gold/' in str(Path(name).resolve()).lower() or sha(Path(name))!=digest:raise RuntimeError('Retained LightRAG public input changed: '+name)
  for name,digest in old['index_hashes'].items():
   if name.startswith('indexes/LightRAG/') and sha(ROOT/name)!=digest:raise RuntimeError('Retained LightRAG index changed: '+name)
  expected={('LightRAG',d,n) for d in ['battery','wind'] for n in [1,2,3]}
  if len(group['units'])!=6 or {(u['method'],u['domain'],u['round']) for u in group['units']}!=expected:raise RuntimeError('Retained LightRAG matrix mismatch')
  for unit in group['units']:
   out=Path(unit['output'])
   if not out.resolve().is_relative_to((ROOT/'runs').resolve()):raise RuntimeError('Retained unit outside run root')
   if sha(out/'predictions.jsonl')!=unit['prediction_sha256'] or sha(out/'effective_config.json')!=unit['config_sha256']:raise RuntimeError('Retained LightRAG raw bytes changed')
   cfg=json.loads((out/'effective_config.json').read_text())
   if cfg['common_binding_sha256']!=old['adapter_files']['baseline_common.py'] or cfg['adapter_sha256']!=old['adapter_files']['run_lightrag.py']:raise RuntimeError('Retained LightRAG executable binding differs')
   validate_unit(out,'LightRAG',unit['domain'],unit['round'],write_result=False)
   calls=load_jsonl(out/'llm_calls.jsonl')
   if {c.get('qid') for c in calls}!={r['qid'] for r in load_jsonl(out/'predictions.jsonl')}:raise RuntimeError('Retained LightRAG actual request coverage differs')
  proofs.append({'valid':True,'method':'LightRAG','source_adapter_commit':commit,'dependencies_byte_identical':dependencies,'units':group['units'],'scope':'Complete unchanged native LightRAG units; native source-context and seeded actual model requests checked without rewriting old results; no Gold or scores used.'});units.extend(group['units'])
 if len(units)!=12 or len({(u['method'],u['domain'],u['round']) for u in units})!=12:raise RuntimeError('Retained twelve-unit matrix differs')
 if manifest['units']!=units:raise RuntimeError('Flat retained units differ from proven groups')
 return {'valid':True,'units':units,'groups':proofs,'scope':'Six EviRoute plus six LightRAG whole units, each with original source provenance. HippoRAG cache-invalid units are excluded independently of scores.'}
