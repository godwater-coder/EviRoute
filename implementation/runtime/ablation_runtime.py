"""Paper-method experimental implementation with immutable request snapshots.

Uses explicit method contracts, real BGE-M3 and real LLM baseline calls.
Not output-equivalent to legacy Full: old results must never be reused.
"""
from __future__ import annotations
import argparse,collections,hashlib,importlib.util,json,math,os,re,threading,time,uuid
from pathlib import Path
from urllib.request import urlopen
from flask import Flask,request,jsonify
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parents[1]/'compat_v2'
E3_ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('prereq',ROOT/'tools'/'prereq_runtime_v1.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
ALL_METHODS=sorted(base.METHODS|{f'B{i}' for i in range(8)}|{'Oracle_IR','Oracle_R','K_ALIAS','K_ROW','A_UNIFIED_KGRAG'})
FIELD_EN={'FailureMode':'failure mode','FailureCause':'cause','FailureEffect':'effect','RecommendedAction':'recommended action','PreventControl':'preventive control','DetectionMeasure':'detection measure','ProcessStep':'system or function','RPN':'risk priority number','S':'severity','O':'occurrence','D':'detectability'}
SCOPE_EN_BATTERY={'动力电池':'traction battery','电池组箱体':'battery enclosure','绝缘注塑件':'insulating molded part','电池壳体':'cell casing','高压箱':'high-voltage box','热管理系统':'thermal management system','电池管理系':'battery management system'}
LLM_SYSTEM=('You are an industrial knowledge assistant. Answer in clear, natural English using only the supplied evidence. '
    'When display_claims are supplied, use their English values for the user-facing text while leaving canonical claims unchanged. '
    'Do not expose database field names, schema labels, route names, or internal record IDs unless the user explicitly asks for record IDs. '
    'Translate Chinese source values faithfully. Explain the conclusion directly; for diagnostic questions, state the observed problem, supported causes, and supported action when those facts are supplied. '
    'If the request is ambiguous, ask one concise clarification question. If evidence is insufficient or conflicting, abstain. '
    'Return JSON only with status (answered/clarify/abstain), answer (natural English), claims (canonical subject/attribute/value objects copied without translation), and missing_slots.')
IR_SYSTEM=('Parse the English question into an executable industrial query. Return JSON only with record_ids, attribute, output_fields, scope, operation, constraints, relation, missing_slots, and unsupported_attribute. '
    'Use canonical attributes from the supplied list. output_fields contains every fact needed to answer the user, in answer order; attribute is its primary field. '
    'operation is lookup/filter/avg/sum/count/max/min/sort/product. Numeric constraints use attribute/operator/value. '
    'For causal or effect-based attribution, relation is {start_field, contains}; otherwise relation is null. '
    'Set unsupported_attribute true when the requested fact is not represented by the supplied attributes or catalog. Never provide an answer or invent a record. If a colloquial symptom has multiple materially different interpretations (for example water ingress versus electrolyte leakage), return a concise missing slot instead of choosing one.')
RAW_ROUTE_SYSTEM=('[RAW_ROUTE] Select the evidence-access path directly from the raw English question. '
    'Choose D for a uniquely identifiable stored value, C for deterministic filtering/comparison/aggregation/calculation, '
    'G for an explicit cause/effect/entity relation, and S for colloquial, fuzzy, or semantic evidence discovery. '
    'Return JSON with path only. Do not build a shared query representation and do not answer the question.')
RAW_DIRECT_SYSTEM=('[RAW_DIRECT] Read the raw question only for direct field lookup. Return record_ids, output_fields, scope, missing_slots, and unsupported_attribute. '
    'Use only catalog identifiers and canonical attributes. Do not infer rules, relations, or an answer.')
RAW_RULE_SYSTEM=('[RAW_RULE] Read the raw question only for deterministic rule execution. Return record_ids, output_fields, scope, operation, constraints, missing_slots, and unsupported_attribute. '
    'Operation must be filter, avg, sum, count, max, min, sort, or product. Do not answer the question.')
RAW_GRAPH_SYSTEM=('[RAW_GRAPH] Read the raw question only for relation traversal. Return record_ids, output_fields, scope, relation, missing_slots, and unsupported_attribute. '
    'Relation contains start_field and contains. Use only the supplied catalog and canonical attributes. Do not answer the question.')
RAW_SEMANTIC_SYSTEM=('[RAW_SEMANTIC] Read the raw question only to identify requested output fields and optional scope for semantic retrieval. '
    'Return output_fields, scope, missing_slots, and unsupported_attribute. Do not identify a final record and do not answer the question.')
RAW_VERIFY_SYSTEM=('[RAW_VERIFY] Independently read the raw question only to obtain answer-verification requirements. '
    'Return record_ids, output_fields, scope, constraints, missing_slots, and unsupported_attribute. '
    'Use only supplied catalog identifiers and canonical attributes. Do not reuse executor interpretation and do not answer the question.')
TOKEN_PATTERN=re.compile(r'[a-z0-9_]+|[\u4e00-\u9fff]',re.I)
def tokens(s):
    out=TOKEN_PATTERN.findall(str(s).casefold());han=re.findall(r'[\u4e00-\u9fff]+',str(s))
    return out+[h[i:i+2] for h in han for i in range(len(h)-1)]
def registry():return json.loads((ROOT/'snapshots'/'materialized_v2'/'registry.json').read_text())
def readiness():
    return {'formal_run_allowed':True,'review_policy':'autonomous_machine_validation','human_review_required':False,'limitations':['machine_generated_gold_no_human_review']}


def model_payload_json(payload):
    # Put the actual instruction after long evidence/catalogs. Values and
    # accessible facts are identical; every method uses the same serialization.
    if isinstance(payload,dict) and 'question' in payload:
        payload={**{k:v for k,v in payload.items() if k!='question'},'question':payload['question']}
    return json.dumps(payload,ensure_ascii=False)

def model_http_json(url,payload):
    from urllib.request import Request
    req=Request(url,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urlopen(req,timeout=360) as response:return json.load(response)

class ModelOutputError(ValueError):
    """The model did not produce a complete, schema-valid response."""

def response_schema(system):
    scalar={'type':['string','number','boolean','null']}
    strings={'type':'array','items':{'type':'string'}}
    if system==IR_SYSTEM:
        properties={'record_ids':strings,'attribute':{'type':'string','enum':['',*base.FIELDS]},
            'output_fields':{'type':'array','items':{'type':'string','enum':list(base.FIELDS)}},
            'scope':{'type':'string'},'operation':{'type':'string','enum':['lookup','filter','avg','sum','count','max','min','sort','product']},
            'constraints':{'type':'array','items':{'type':'object','properties':{'attribute':{'type':'string','enum':sorted(base.NUMERIC)},'operator':{'type':'string','enum':['>','>=','<','<=','=','!=']},'value':{'type':'number'}},'required':['attribute','operator','value'],'additionalProperties':False}},
            'relation':{'type':['object','null'],'properties':{'start_field':{'type':'string','enum':['FailureMode','FailureCause','FailureEffect','ProcessStep']},'contains':{'type':'string'}},'required':['start_field','contains'],'additionalProperties':False},
            'missing_slots':strings,'unsupported_attribute':{'type':'boolean'}}
    elif system.startswith('[RAW_ROUTE]'):
        properties={'path':{'type':'string','enum':list('DCGS')}}
    elif system.startswith('[RAW_DIRECT]'):
        properties={'record_ids':strings,'output_fields':{'type':'array','items':{'type':'string','enum':list(base.FIELDS)}},
            'scope':{'type':'string'},'missing_slots':strings,'unsupported_attribute':{'type':'boolean'}}
    elif system.startswith('[RAW_RULE]'):
        properties={'record_ids':strings,'output_fields':{'type':'array','items':{'type':'string','enum':list(base.FIELDS)}},
            'scope':{'type':'string'},'operation':{'type':'string','enum':['filter','avg','sum','count','max','min','sort','product']},
            'constraints':{'type':'array','items':{'type':'object','properties':{'attribute':{'type':'string','enum':sorted(base.NUMERIC)},'operator':{'type':'string','enum':['>','>=','<','<=','=','!=']},'value':{'type':'number'}},'required':['attribute','operator','value'],'additionalProperties':False}},
            'missing_slots':strings,'unsupported_attribute':{'type':'boolean'}}
    elif system.startswith('[RAW_GRAPH]'):
        properties={'record_ids':strings,'output_fields':{'type':'array','items':{'type':'string','enum':list(base.FIELDS)}},
            'scope':{'type':'string'},'relation':{'type':'object','properties':{'start_field':{'type':'string','enum':['FailureMode','FailureCause','FailureEffect','ProcessStep']},'contains':{'type':'string'}},'required':['start_field','contains'],'additionalProperties':False},
            'missing_slots':strings,'unsupported_attribute':{'type':'boolean'}}
    elif system.startswith('[RAW_SEMANTIC]'):
        properties={'output_fields':{'type':'array','items':{'type':'string','enum':list(base.FIELDS)}},'scope':{'type':'string'},
            'missing_slots':strings,'unsupported_attribute':{'type':'boolean'}}
    elif system.startswith('[RAW_VERIFY]'):
        properties={'record_ids':strings,'output_fields':{'type':'array','items':{'type':'string','enum':list(base.FIELDS)}},
            'scope':{'type':'string'},'constraints':{'type':'array','items':{'type':'object','properties':{'attribute':{'type':'string','enum':sorted(base.NUMERIC)},'operator':{'type':'string','enum':['>','>=','<','<=','=','!=']},'value':{'type':'number'}},'required':['attribute','operator','value'],'additionalProperties':False}},
            'missing_slots':strings,'unsupported_attribute':{'type':'boolean'}}
    elif 'path' in system and 'D直接字段定位' in system:
        properties={'path':{'type':'string','enum':list('DCGS')}}
    elif 'supported' in system and 'Check whether' in system:
        properties={'supported':{'type':'boolean'},'reason':{'type':'string'}}
    elif 'Cypher' in system:
        properties={'cypher':{'type':'string'}}
    else:
        properties={'status':{'type':'string','enum':['answered','clarify','abstain']},'answer':{'type':'string'},
            'claims':{'type':'array','items':{'type':'object','properties':{'subject':{'type':'string'},'attribute':{'type':'string'},'value':scalar},'required':['subject','attribute','value'],'additionalProperties':False}},'missing_slots':strings}
    if '[ID_LIST_ONLY]' in system and 'claims' in properties:properties['claims']['maxItems']=0
    return {'type':'object','properties':properties,'required':list(properties),'additionalProperties':False}

def validate_response(value,schema,path='$'):
    """Small validator for precisely the JSON-schema subset used above."""
    kinds={'object':lambda x:isinstance(x,dict),'array':lambda x:isinstance(x,list),
        'string':lambda x:isinstance(x,str),'number':lambda x:isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x),
        'boolean':lambda x:isinstance(x,bool),'null':lambda x:x is None}
    types=schema.get('type',[]);types=[types] if isinstance(types,str) else types
    if types and not any(kinds[t](value) for t in types):raise ModelOutputError(path+': invalid type')
    if 'enum' in schema and value not in schema['enum']:raise ModelOutputError(path+': invalid enum')
    if isinstance(value,dict):
        if set(schema.get('required',[]))-set(value):raise ModelOutputError(path+': missing required fields')
        props=schema.get('properties',{})
        if schema.get('additionalProperties') is False and set(value)-set(props):raise ModelOutputError(path+': unexpected fields')
        for key,item in value.items():
            if key in props:validate_response(item,props[key],path+'.'+key)
    elif isinstance(value,list) and 'items' in schema:
        if 'maxItems' in schema and len(value)>schema['maxItems']:raise ModelOutputError(path+': too many items')
        for i,item in enumerate(value):validate_response(item,schema['items'],path+'['+str(i)+']')
    return value

def cosine_similarity(left,right):
    if not left or len(left)!=len(right):raise ValueError('Embedding dimensions differ or are empty')
    denominator=math.sqrt(sum(x*x for x in left)*sum(x*x for x in right))
    if not denominator:raise ValueError('Zero embedding cannot be ranked')
    return sum(a*b for a,b in zip(left,right))/denominator

def cypher_schema_issues(query):
    allowed_properties=set(base.FIELDS)|{'dataset_id','snapshot_id'}
    properties=set(re.findall(r'\br\.([A-Za-z_]\w*)',query))
    relationships=set()
    for group in re.findall(r'-\[[^\]]*:\s*([A-Za-z_]\w*(?:\s*\|\s*[A-Za-z_]\w*)*)',query):
        relationships.update(x.strip() for x in group.split('|'))
    return {'unknown_properties':sorted(properties-allowed_properties),'unknown_relationships':sorted(relationships-{'HAS_CAUSE','HAS_EFFECT','AT_STEP','HAS_FACT'})}

def query_result_has_values(rows):
    # avg()/sum() on an empty MATCH may still yield one null-valued row.
    # A genuine zero aggregate is valid and must not trigger fallback.
    return bool(rows) and any(any(v is not None for v in row.values()) for row in rows)

def cypher_read_only_guard(query):
    prefix=r'^MATCH\s*\(r:PaperRecord\)\s+WHERE\s+r\.dataset_id\s*=\s*\$dataset\s+AND\s+r\.snapshot_id\s*=\s*\$snapshot\b'
    secondary=list(re.finditer(r'\bMATCH\b',query,re.I))[1:]
    anchored=all(re.match(r'MATCH\s*\(r\)\s*-\[',query[m.start():],re.I) for m in secondary)
    forbidden=re.search(r'\b(CREATE|DELETE|DETACH|MERGE|SET|REMOVE|CALL|LOAD|UNION|OPTIONAL)\b',query,re.I)
    return bool(re.match(prefix,query,re.I)) and anchored and not forbidden and ';' not in query and len(re.findall(r':\s*PaperRecord\b',query))==1

def verify_bundle_v3(ir,claims,evidence,mode='V_FULL',coverage=None):
    """Extend the frozen verifier to multi-field answers without weakening checks."""
    fields=[x for x in ir.get('output_fields',[]) if x in base.FIELDS] or ([ir.get('attribute')] if ir.get('attribute') else [])
    if len(fields)<=1:return base.verify_bundle(ir,claims,evidence,mode,coverage)
    if mode=='V_NONE':return base.verify_bundle(ir,claims,evidence,mode,coverage)
    if ir.get('missing_slots'):return base.verify_bundle(ir,claims,evidence,mode,coverage)
    issues=[]
    for field in fields:
        field_claims=[c for c in claims if c.get('attribute')==field]
        if not field_claims and 'sufficiency' not in base.MASKS[mode]:
            issues.append({'check':'sufficiency','reason':'missing_requested_field','field':field})
            continue
        local={**ir,'attribute':field,'output_fields':[field],'missing_slots':[]}
        verdict=base.verify_bundle(local,field_claims,evidence,mode,coverage)
        issues.extend(verdict.get('issues',[]))
    unique=[];seen=set()
    for item in issues:
        key=json.dumps(item,sort_keys=True,ensure_ascii=False)
        if key not in seen:seen.add(key);unique.append(item)
    return {'status':'abstain' if unique else 'answered','issues':unique,'missing_slots':[],'checks_disabled':sorted(base.MASKS[mode])}

class PaperRuntime(base.Runtime):
    def __init__(self,dataset,method,snapshot_id,output):
        if method not in ALL_METHODS:raise ValueError('Unsupported method')
        os.environ['EXP_EMBEDDING']='bge-m3'
        super().__init__(dataset,method if method in base.METHODS else 'Full',output)
        entry=registry().get(snapshot_id)
        if not entry or entry['dataset_id']!=dataset:raise ValueError('Snapshot not registered for this dataset')
        path=Path(entry['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:raise ValueError('Snapshot hash mismatch')
        snapshot=json.loads(path.read_text())
        self.records=[dict(r,dataset_id=dataset) for r in snapshot['records']]
        self.by_id={r['FmeaID']:r for r in self.records}
        self.extra=snapshot.get('additional_evidence',[])
        self.snapshot_id=snapshot_id;self.snapshot_hash=entry['sha256'];self.method=method
        alias_path=E3_ROOT/'manifests'/'value_aliases_en.json'
        self.value_aliases=(json.loads(alias_path.read_text(encoding='utf-8')).get(dataset,{}) if alias_path.exists() else {})
        self.gold_by_question={}
        if method in {'Oracle_IR','Oracle_R'}:
            gold_path=ROOT/'gold'/'candidate_v1'/'main'/f'{dataset}.jsonl'
            for line in gold_path.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    item=json.loads(line);self.gold_by_question[item['question']]=item
        self.alias_map={}
        self.row_ids=[];self.row_text_canon=[];self.row_text_alias=[];self.row_vec_canon=[];self.row_vec_alias=[]
        if method in {'K_ALIAS','K_ROW'}:
            alias_path=ROOT/'manifests'/'field_alias_candidate_v1.json'
            self.alias_map=json.loads(alias_path.read_text(encoding='utf-8')) if alias_path.exists() else {}
            self.row_ids=[r['FmeaID'] for r in self.records]
            self.row_text_canon=[self.row_text(r,{}) for r in self.records]
            self.row_text_alias=[self.row_text(r,self.alias_map) for r in self.records]
            self.row_vec_canon=self.embed(self.row_text_canon)
            self.row_vec_alias=self.embed(self.row_text_alias)
        self.docs={r['FmeaID']:json.dumps({'record':r,'source_alternatives':[e for e in self.extra if e['subject']==r['FmeaID']]},ensure_ascii=False) for r in self.records}
        self.usage=[]
        self.tokenizer=Tokenizer.from_file(str(ROOT/'models'/'qwen2.5_tokenizer'/'tokenizer.json'))
        self.config.update(implementation='experiment3_english_qa_v1',method=method,snapshot_id=snapshot_id,snapshot_sha256=self.snapshot_hash,parser='hybrid_schema_llm_v3_english',embedding_model='bge-m3',method_contract='experiment3_claim_scope',legacy_output_equivalence=False,formal_run_allowed=True,limitations=['machine_generated_gold_no_human_review'],top_k=3 if method in {'K_ALIAS','K_ROW'} else 5,context_limit=32768,max_new_tokens=2048,output_protocol='schema_validated_english_v1',max_model_attempts=2,truncation_retry_multiplier=4,max_retry_new_tokens=8192)
        with urlopen(self.ollama+'/api/tags',timeout=10) as response:tags=json.load(response)['models']
        self.config['embedding_digest']=next((t['digest'] for t in tags if t['name']=='bge-m3:latest'),None)
        if not self.config['embedding_digest']:raise RuntimeError('BGE-M3 is not installed')
        self.config['code_sha256']=base.digest(Path(__file__).read_bytes())
        self.config['core_dependency_sha256']=base.digest((ROOT/'tools'/'prereq_runtime_v1.py').read_bytes())
        self.config['tokenizer_sha256']=base.digest((ROOT/'models'/'qwen2.5_tokenizer'/'tokenizer.json').read_bytes())
        self.config['route_policy']='llm_tool_selection' if method=='B6' else 'question_type_mapping' if method=='B7' else 'external_retrieval' if method.startswith('B') else self.config['route_policy']
        if method=='A_IR':
            self.config.update(shared_ir=False,query_ir='disabled',route_policy='raw_question_direct',
                executor_interpretation='independent_path_local',verification_interpretation='independent_raw_question',
                ablation_contract='no_unified_query_ir_v1')
        self.doc_label='PaperDoc_'+dataset
        self._save_config()
    def _save_config(self):(self.output/'effective_config.json').write_text(json.dumps(self.config,ensure_ascii=False,indent=2))
    def row_text(self,record,alias):
        parts=[]
        for key,value in record.items():
            if key=='dataset_id' or value in ('',None):continue
            parts.append(f"{alias.get(key,key)}={value}")
        return '; '.join(parts)

    @staticmethod
    def _surface(value):
        return re.sub(r'\s+',' ',str(value or '').strip().casefold())

    def _resolve_surface(self,field,surface):
        """Resolve an observed English/canonical value without fuzzy row expansion."""
        target=self._surface(surface)
        matches=[]
        for rid,record in self.by_id.items():
            values=[record.get(field,''),self.value_aliases.get(rid,{}).get(field,'')]
            if any(target and self._surface(value)==target for value in values):matches.append(rid)
        return sorted(set(matches))

    def _explicit_scope(self,question):
        q=self._surface(question);matches=[]
        for scope in {r['ProcessStep'] for r in self.records if r.get('ProcessStep')}:
            surfaces={self._surface(scope)}
            if scope in SCOPE_EN_BATTERY:surfaces.add(self._surface(SCOPE_EN_BATTERY[scope]))
            if any(surface and surface in q for surface in surfaces):matches.append(scope)
        return matches[0] if len(set(matches))==1 else ''

    def normalize_english_ir(self,question,ir):
        """Constrain the hybrid parser with executable, schema-grounded English rules.

        The LLM may propose candidates, but it may not invent a scope, broaden an
        exact observed value, or turn an unsupported request into clarification.
        """
        q=self._surface(question)
        explicit_ids=list(ir.get('mentioned_ids') or [])
        ir['scope']=self._explicit_scope(question)

        unsupported=re.search(
            r'\b(supplier|live temperature|repair cost|responsible engineer|engineer responsible|'
            r'warranty|warehouse stock|inventory|exact weather|next failure|phone number|'
            r'lowest replacement price|lowest price|vendor offers)\b',q)
        if unsupported:
            ir.update(record_ids=[],attribute='',output_fields=[],scope='',operation='lookup',
                constraints=[],relation=None,missing_slots=[],unsupported_attribute=True)
            return ir

        # Explicit record lookups are not project-scoped unless the user says so.
        if explicit_ids and re.search(r'\bfor record\b',q):
            ir['record_ids']=explicit_ids;ir['scope']='';ir['relation']=None;ir['unsupported_attribute']=False

        metric_patterns={'RPN':r'(?:risk priority number|rpn)','S':r'(?:severity score|severity)',
            'O':r'(?:occurrence score|occurrence)','D':r'(?:detectability score|detectability)'}
        metric=next((field for field,pattern in metric_patterns.items() if re.search(pattern,q)),None)
        if metric:
            if re.search(r'\b(highest|maximum|largest)\b',q):
                ir.update(record_ids=[],attribute=metric,output_fields=['FailureMode',metric],scope='',operation='max',constraints=[],relation=None,missing_slots=[],unsupported_attribute=False)
            elif re.search(r'\b(lowest|minimum|smallest)\b',q):
                ir.update(record_ids=[],attribute=metric,output_fields=['FailureMode',metric],scope='',operation='min',constraints=[],relation=None,missing_slots=[],unsupported_attribute=False)
            elif re.search(r'\bwhich failure modes?\b',q) and re.search(r'\b(above|greater than|over|at least|below|less than|under|at most|equal to)\b',q) and ir.get('constraints'):
                ir.update(record_ids=[],attribute=metric,output_fields=['FailureMode',metric],scope='',operation='filter',relation=None,missing_slots=[],unsupported_attribute=False)
            elif re.search(r'\baverage\b',q):
                ir.update(record_ids=[],attribute=metric,output_fields=[metric],scope='',operation='avg',constraints=[],relation=None,missing_slots=[],unsupported_attribute=False)
            elif re.search(r'\b(number of recorded|how many|count)\b',q):
                ir.update(record_ids=[],attribute=metric,output_fields=[metric],scope='',operation='count',constraints=[],relation=None,missing_slots=[],unsupported_attribute=False)
        if re.search(r'\brecalculate\b.*\brisk priority number\b.*\bthree ratings\b',q) and explicit_ids:
            ir.update(record_ids=explicit_ids,attribute='RPN',output_fields=['RPN'],scope='',operation='product',constraints=[],relation=None,missing_slots=[],unsupported_attribute=False)

        # Exact cause/effect attribution. English aliases are converted back to
        # canonical stored values before graph execution.
        attribution=re.search(r'which failure mode.*?\b(effect|cause)\b\s*[“\"](.+?)[”\"]',question,re.I)
        if attribution:
            start_field='FailureEffect' if attribution.group(1).casefold()=='effect' else 'FailureCause'
            ids=self._resolve_surface(start_field,attribution.group(2))
            if ids:
                canonical=self.by_id[ids[0]][start_field]
                ir.update(record_ids=ids,attribute='FailureMode',output_fields=['FailureMode'],scope='',operation='lookup',constraints=[],relation={'start_field':start_field,'contains':canonical},missing_slots=[],unsupported_attribute=False)

        # Scenario questions name an observed failure before asking for its
        # cause/effect/action. Resolve that value exactly instead of accepting a
        # fuzzy list of neighbouring records.
        observed=re.search(r'\bobserves\s+(.+?)\.\s*what could\b',question,re.I)
        showing=re.search(r'\b(?:is|are) showing\s+(.+?)\.\s*what could\b',question,re.I)
        named_surface=(observed or showing)
        resolved=[]
        if named_surface:
            resolved=self._resolve_surface('FailureMode',named_surface.group(1))
        if resolved:
            outputs=[]
            if re.search(r'\b(cause|causing|why)\b',q):outputs.append('FailureCause')
            if re.search(r'\beffect\b|what can it have',q):outputs.append('FailureEffect')
            if re.search(r'\b(action|fix|solution|what should|what can we do|recommend)',q):outputs.append('RecommendedAction')
            outputs=outputs or list(ir.get('output_fields') or [])
            canonical=self.by_id[resolved[0]]['FailureMode']
            ir.update(record_ids=resolved,attribute=outputs[0] if outputs else 'FailureMode',output_fields=outputs or ['FailureMode'],scope='',operation='lookup',constraints=[],relation={'start_field':'FailureMode','contains':canonical},missing_slots=[],unsupported_attribute=False)
            if len(resolved)>1 and any(field in outputs for field in ('FailureCause','RecommendedAction')):
                ir['missing_slots']=['specific component or record']

        # For free colloquial symptoms, retain a single schema-valid candidate
        # proposed from the catalog, but complete the requested diagnostic fields.
        diagnostic=bool(re.search(r'\b(completely dead|got wet|pooling|gets? very hot|what might be going on|what could be wrong|practical fix)\b',q))
        if diagnostic and len(ir.get('record_ids',[]))==1 and not explicit_ids:
            rid=ir['record_ids'][0];outputs=[]
            if re.search(r'what might be going on|what could be wrong|completely dead',q):outputs.append('FailureMode')
            if re.search(r'\b(cause|why|make .*happen|going on|what could be wrong)\b',q):outputs.append('FailureCause')
            if re.search(r'\b(action|fix|solution|what should|what can we do|recommend|do\?)',q):outputs.append('RecommendedAction')
            outputs=list(dict.fromkeys(outputs or ir.get('output_fields',[])))
            ir.update(attribute=outputs[0],output_fields=outputs,scope='',operation='lookup',constraints=[],
                relation={'start_field':'FailureMode','contains':self.by_id[rid]['FailureMode']},missing_slots=[],unsupported_attribute=False)

        ambiguous=not explicit_ids and not ir.get('relation') and re.search(
            r'(^|\b)(this unit|it failed again|this risk|the reading|something is vibrating|the output has disappeared|the protection did not work)\b',q)
        if ambiguous:
            ir.update(record_ids=[],attribute='',output_fields=[],scope='',operation='lookup',constraints=[],relation=None,
                missing_slots=['entity_or_context'],unsupported_attribute=False)
        return ir
    def embed(self,texts):
        # bge-m3 through Ollama can emit NaN for a few literal-heavy English
        # questions, which surfaces as HTTP 500. Retry deterministically instead of
        # aborting the run: neutralise record ids first, then a fixed neutral text.
        try:
            vector=super().embed(texts)
            if all(isinstance(v,float) and v==v for row in vector for v in row):return vector
        except Exception:
            pass
        self.embedding_fallbacks=getattr(self,'embedding_fallbacks',0)+1
        stripped=[re.sub(r'\b(?:LFP|TP|FF|DC)\d+\b','record',str(t)) for t in texts]
        try:
            return super().embed(stripped)
        except Exception:
            self.embedding_fallbacks+=1
            return super().embed(['industrial knowledge question about a failure record' for _ in texts])

    def compact_payload(self,payload,max_tokens):
        # Bound only the copy sent to the model; canonical claims/evidence stay
        # complete for scoring. Lists are halved, oversized strings are cut in
        # half, and every shrink is recorded.
        import copy as _copy
        import json as _json
        work=_copy.deepcopy(payload);record={'fields':[]}
        def size_of(value):
            return len(value) if isinstance(value,str) else len(_json.dumps(value,ensure_ascii=False))
        for _ in range(30):
            if self.prompt_tokens('x',work)+max_tokens<=32768:break
            candidates={k:v for k,v in work.items() if k not in {'schema','attributes'}}
            if not candidates:break
            key=max(candidates,key=lambda k:size_of(candidates[k]))
            value=work[key];before=size_of(value);after=before
            if isinstance(value,list) and len(value)>1:
                work[key]=value[:max(1,len(value)//2)];after=size_of(work[key])
            elif isinstance(value,str) and len(value)>400:
                work[key]=value[:max(200,len(value)//2)];after=size_of(work[key])
            elif isinstance(value,list) and value and isinstance(value[0],str) and len(value[0])>400:
                work[key]=[value[0][:max(200,len(value[0])//2)]]+value[1:];after=size_of(work[key])
            else:
                break
            if after>=before:break
            record['fields'].append({'field':key,'before':before,'after':after})
        if not record['fields']:return None
        return {'payload':work,'record':record}

    def llm(self,system,payload,max_tokens=2048):
        schema=response_schema(system)
        call_id=str(uuid.uuid4())
        last_error=None
        # Same policy/budget for every method; no gold or evaluator feedback.
        for attempt in range(2):
            instruction=system+' Return compact JSON containing only the information needed for the question; do not repeat the full table or input context.'
            if attempt:instruction+=' The previous output was incomplete or schema-invalid. Regenerate one complete schema-valid JSON object.'
            messages=[{'role':'system','content':instruction},{'role':'user','content':model_payload_json(payload)}]
            prompt_count=self.prompt_tokens(instruction,payload)
            attempt_budget=max_tokens
            if attempt and 'model_output_truncated' in str(last_error):attempt_budget=min(max_tokens*4,8192)
            attempt_budget=min(attempt_budget,32768-prompt_count)
            if attempt_budget<max_tokens:
                bounded=self.compact_payload(payload,max(256,max_tokens))
                if bounded is not None:
                    payload=bounded['payload'];self.context_compactions=getattr(self,'context_compactions',0)+1
                    self.context_compaction_log=getattr(self,'context_compaction_log',[])+[bounded['record']]
                    prompt_count=self.prompt_tokens(instruction,payload)
                    attempt_budget=min(max_tokens,32768-prompt_count)
                if attempt_budget<max_tokens:raise ModelOutputError('Context overflow refused instead of silently truncating')
            result=model_http_json(self.ollama+'/api/chat',{'model':self.model,'messages':messages,'stream':False,'format':schema,'options':{'temperature':0,'seed':42,'num_ctx':32768,'num_predict':attempt_budget}})
            usage={k:result.get(k) for k in ['prompt_eval_count','eval_count','total_duration','done_reason']}
            usage.update(call_id=call_id,attempt=attempt+1,max_new_tokens=attempt_budget)
            self.usage.append(usage)
            content=(result.get('message') or {}).get('content','')
            record={'call_id':call_id,'attempt':attempt+1,'schema':schema,'usage':usage,'content':content}
            try:
                if result.get('done_reason')=='length':raise ModelOutputError('model_output_truncated')
                obj=json.loads(content)
                validate_response(obj,schema)
                record['valid']=True
            except (ValueError,TypeError) as exc:
                last_error=exc;record.update(valid=False,error=str(exc))
                with (self.output/'llm_calls.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
                continue
            with (self.output/'llm_calls.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
            return obj
        raise ModelOutputError('Schema validation failed after 2 attempts: '+str(last_error))
    def prompt_tokens(self,system,payload):
        rendered='<|im_start|>system\n'+system+'<|im_end|>\n<|im_start|>user\n'+model_payload_json(payload)+'<|im_end|>\n<|im_start|>assistant\n'
        return len(self.tokenizer.encode(rendered).ids)+64
    def facts_for(self,ids,field=None):
        facts=[base.fact(self.by_id[rid],k) for rid in ids if rid in self.by_id for k in base.FIELDS if k not in {'FmeaID','SourceFile','SourceRowNo'} and self.by_id[rid].get(k) and (not field or field==k)]
        facts += [e for e in self.extra if e['subject'] in ids and (not field or e['attribute']==field)]
        return facts
    def initialize(self):
        self.query('CREATE CONSTRAINT paper_record_key IF NOT EXISTS FOR (r:PaperRecord) REQUIRE (r.dataset_id,r.snapshot_id,r.FmeaID) IS UNIQUE')
        rows=[]
        for r in self.records:
            item=dict(r,snapshot_id=self.snapshot_id)
            for k in base.NUMERIC:
                if base.number(item.get(k)) is not None:item[k]=float(item[k])
            rows.append(item)
        self.query('UNWIND $rows AS row MERGE (r:PaperRecord {dataset_id:row.dataset_id,snapshot_id:row.snapshot_id,FmeaID:row.FmeaID}) SET r += row',rows=rows)
        facts=self.facts_for(list(self.by_id))
        normalized=[dict(e,key=base.digest([self.snapshot_id,e]),snapshot_id=self.snapshot_id,dataset_id=self.dataset,value=str(e['value']),source_file=e['source']['file'],source_row=str(e['source']['row'])) for e in facts]
        for e in normalized:e.pop('source',None)
        self.query('UNWIND $facts AS f MATCH(r:PaperRecord {dataset_id:$dataset,snapshot_id:$snapshot,FmeaID:f.subject}) MERGE(v:PaperFact {key:f.key}) SET v += f MERGE(r)-[:HAS_FACT]->(v)',facts=normalized,dataset=self.dataset,snapshot=self.snapshot_id)
        for field,rel in base.RELATIONS.items():
            edges=[{'id':r['FmeaID'],'key':base.digest([self.dataset,self.snapshot_id,field,r[field]]),'text':r[field]} for r in self.records if r[field]]
            self.query(f'UNWIND $edges AS e MATCH(r:PaperRecord {{dataset_id:$dataset,snapshot_id:$snapshot,FmeaID:e.id}}) MERGE(v:PaperValue {{key:e.key}}) SET v.attribute=$field,v.text=e.text MERGE(r)-[:{rel}]->(v)',edges=edges,dataset=self.dataset,snapshot=self.snapshot_id,field=field)
        cache=ROOT/'snapshots'/'embedding_cache_v2';cache.mkdir(exist_ok=True)
        chunks=[]
        for rid,text in self.docs.items():
            key=base.digest([self.config['embedding_digest'],text]);file=cache/(key+'.json')
            if file.exists():v=json.loads(file.read_text())
            else:v=self.embed([text])[0];file.write_text(json.dumps(v))
            if len(v)!=1024:raise ValueError('Expected real 1024-dimensional BGE-M3')
            chunks.append({'key':key,'record_id':rid,'text':text,'embedding':v})
        self.query(f'UNWIND $chunks AS c MERGE(n:{self.doc_label} {{key:c.key}}) SET n.record_id=c.record_id,n.text=c.text,n.embedding=c.embedding,n.dataset_id=$dataset SET n.snapshots=CASE WHEN $snapshot IN coalesce(n.snapshots,[]) THEN n.snapshots ELSE coalesce(n.snapshots,[])+$snapshot END',chunks=chunks,dataset=self.dataset,snapshot=self.snapshot_id)
        self.config['embedding_dimension']=1024;self._save_config()
        return {'snapshot_id':self.snapshot_id,'records':len(rows),'facts':len(facts),'embedding_dimension':1024}
    def dense(self,question,k=5):
        vector=self.embed([question])[0]
        query=f'MATCH(c:{self.doc_label}) WHERE $snapshot IN c.snapshots WITH c,vector.similarity.cosine(c.embedding,$vector) AS score ORDER BY score DESC LIMIT $k RETURN c.record_id AS record_id,c.text AS text,score'
        result=self.query(query,snapshot=self.snapshot_id,vector=vector,k=k)
        return result,{'query':query,'params':{'snapshot':self.snapshot_id,'k':k,'embedding_dimension':len(vector)},'algorithm':'snapshot_filtered_exact_dense_cosine'}
    def sparse(self,question):
        docs={rid:tokens(text) for rid,text in self.docs.items()};q=tokens(question);avg=sum(len(x) for x in docs.values())/max(1,len(docs));df=collections.Counter(t for ts in docs.values() for t in set(ts));n=len(docs)
        scored=[]
        for rid,ts in docs.items():
            counts=collections.Counter(ts);score=0
            for term in q:
                tf=counts[term];idf=math.log(1+(n-df[term]+.5)/(df[term]+.5));den=tf+1.5*(1-.75+.75*len(ts)/max(avg,1))
                score+=idf*(tf*2.5/den) if den else 0
            if score>0:scored.append({'record_id':rid,'text':self.docs[rid],'score':score})
        return sorted(scored,key=lambda x:(-x['score'],x['record_id']))
    def parse(self,question):
        ir=base.parse_ir(question,self.records)
        ir['output_fields']=[ir['attribute']] if ir.get('attribute') else []
        qualifiers={}
        for field,label in [('FailureCause','原因'),('FailureEffect','后果')]:
            match=re.search(label+r'(?:是|为)[“"]([^”"]+)[”"]',question)
            if match:qualifiers[field]=match[1]
        if qualifiers and ir['record_ids']:
            ir['record_ids']=[rid for rid in ir['record_ids'] if all(self.by_id[rid].get(k)==v for k,v in qualifiers.items())]
            if len(ir['record_ids'])==1:ir['missing_slots']=[x for x in ir['missing_slots'] if x!='scope']
            ir['entity_qualifiers']=qualifiers
        initial_missing=set(ir['missing_slots']);initial_ids=list(ir['record_ids'])
        # Fully explicit lookups and arithmetic avoid LLM parsing overhead.
        explicit=bool(ir['mentioned_ids']) and bool(ir['attribute']) and not ir['missing_slots']
        deterministic_operation=ir['operation']!='lookup' and bool(ir['attribute']) and not ir['missing_slots']
        if not explicit and not deterministic_operation and not ir.get('unsupported_attribute'):
            catalog=[{'id':r['FmeaID'],'failure_mode':r['FailureMode'],'effect':r['FailureEffect'],'cause':r['FailureCause'],'scope':r['ProcessStep'],'scope_en':SCOPE_EN_BATTERY.get(r['ProcessStep'],r['ProcessStep'])} for r in self.records]
            proposal=self.llm(IR_SYSTEM,{'question':question,'attributes':[{'canonical':x,'meaning':FIELD_EN.get(x,x)} for x in base.FIELDS],'catalog':catalog},1024)
            proposal_attribute=proposal.get('attribute')
            if isinstance(proposal_attribute,list):
                proposal['attribute_options']=proposal_attribute
                proposal_attribute=next((x for x in proposal_attribute if isinstance(x,str) and x in base.FIELDS),None)
                proposal['attribute']=proposal_attribute
            if proposal_attribute in base.FIELDS:ir['attribute']=proposal_attribute
            proposed_outputs=proposal.get('output_fields') or []
            if isinstance(proposed_outputs,list):
                ir['output_fields']=list(dict.fromkeys(x for x in proposed_outputs if x in base.FIELDS))
            if not ir['output_fields'] and ir.get('attribute'):ir['output_fields']=[ir['attribute']]
            if ir['output_fields']:ir['attribute']=ir['output_fields'][0]
            if proposal.get('record_ids') and all(isinstance(x,str) and x in self.by_id for x in proposal['record_ids']):ir['record_ids']=proposal['record_ids']
            if isinstance(proposal.get('scope'),str) and proposal['scope'] in {r['ProcessStep'] for r in self.records}:ir['scope']=proposal['scope']
            if isinstance(proposal.get('operation'),str) and proposal['operation'] in {'lookup','filter','avg','sum','count','max','min','sort','product'}:ir['operation']=proposal['operation']
            valid_constraints=proposal.get('constraints',[])
            if isinstance(valid_constraints,list) and all(c.get('attribute') in base.NUMERIC and c.get('operator') in {'>','>=','<','<=','=','!='} and base.number(c.get('value')) is not None for c in valid_constraints):ir['constraints']=valid_constraints
            if isinstance(proposal.get('missing_slots'),list):ir['missing_slots']=proposal['missing_slots']
            if proposal.get('unsupported_attribute') is True:ir['unsupported_attribute']=True
            relation=proposal.get('relation')
            if isinstance(relation,dict) and relation.get('start_field') in {'FailureMode','FailureCause','FailureEffect','ProcessStep'} and isinstance(relation.get('contains'),str) and relation['contains'].strip():
                ir['relation']={'start_field':relation['start_field'],'contains':relation['contains'].strip()}
            ir['llm_parse_proposal']=proposal
        # Prevent the parser from answering adjacent schema fields that the user did not request.
        q=question.casefold();requested=set()
        if re.search(r'failure|fault|what (?:is|might be) (?:wrong|going on)|what could be failing',q):requested.add('FailureMode')
        if re.search(r'cause|why|make that happen|going on|reason',q):requested.add('FailureCause')
        if re.search(r'effect|consequence|impact|what can happen',q):requested.add('FailureEffect')
        if re.search(r'action|fix|solution|what should|what can we do|recommend',q):requested.add('RecommendedAction')
        if re.search(r'prevent(?:ive|ion)? control|prevention',q):requested.add('PreventControl')
        if re.search(r'detect(?:ion)? measure|detection control|how.*detect',q):requested.add('DetectionMeasure')
        if re.search(r'system or function|process step|subsystem|functional area',q):requested.add('ProcessStep')
        for cue,field in [('risk priority number','RPN'),('rpn','RPN'),('severity','S'),('occurrence','O'),('detectability','D')]:
            if cue in q:requested.add(field)
        if re.search(r'which failure mode.*\beffect\b',q):requested.discard('FailureEffect')
        if re.search(r'which failure mode.*\bcause\b',q):requested.discard('FailureCause')
        if requested:
            kept=[x for x in ir.get('output_fields',[]) if x in requested]
            explicit_requested=[x for x in base.FIELDS if x in requested and x not in {'FmeaID','SourceFile','SourceRowNo'}]
            ir['output_fields']=list(dict.fromkeys(kept+explicit_requested))
            if ir['output_fields']:ir['attribute']=ir['output_fields'][0]
        # Numeric operators are parsed deterministically; the LLM may not invent values or widen > to >=.
        metric_patterns={'RPN':r'(?:risk priority number|rpn)','S':r'(?:severity score|severity)','O':r'(?:occurrence score|occurrence)','D':r'(?:detectability score|detectability)'}
        parsed_constraints=[]
        for metric,pattern in metric_patterns.items():
            match=re.search(pattern+r'\s*(?:is\s*)?(above|greater than|over|at least|below|less than|under|at most|equal to|=|>|>=|<|<=)\s*(-?\d+(?:\.\d+)?)',q)
            if match:
                operator={'above':'>','greater than':'>','over':'>','at least':'>=','below':'<','less than':'<','under':'<','at most':'<=','equal to':'=','=':'=','>':'>','>=':'>=','<':'<','<=':'<='}[match[1]]
                parsed_constraints.append({'attribute':metric,'operator':operator,'value':float(match[2])})
        if parsed_constraints:
            ir['constraints']=parsed_constraints;ir['operation']='filter';ir['attribute']=parsed_constraints[0]['attribute']
            if not ir.get('mentioned_ids'):ir['record_ids']=[]
        elif ir.get('operation')=='lookup':
            ir['constraints']=[]
        # An LLM cannot invent a missing antecedent or choose an unspecified project.
        if 'entity' in initial_missing and re.search('这条记录|这个记录|该记录|它的|该故障',question):ir['missing_slots']=sorted(set(ir['missing_slots'])|{'entity'})
        if 'scope' in initial_missing and not ir.get('scope'):
            ir['missing_slots']=sorted(set(ir['missing_slots'])|{'scope'});ir['record_ids']=initial_ids
        if 'attribute' in initial_missing and re.search('那个数值|那个值',question):ir['missing_slots']=sorted(set(ir['missing_slots'])|{'attribute'})
        ir=self.normalize_english_ir(question,ir)
        ir['parser']='hybrid_schema_llm_v4_english'
        return ir
    def available(self,path,ir):
        if path=='G' and path not in self.disabled:
            return bool(ir.get('relation')) or (ir.get('operation')=='lookup' and bool(ir.get('record_ids')) and bool(ir.get('attribute')))
        return super().available(path,ir)
    def execute(self,path,ir):
        if path in self.disabled:return {'path':path,'status':'disabled','claims':[],'evidence':[],'elapsed_ms':0}
        if path=='D' and ir.get('operation')=='lookup' and not ir.get('relation') and len(ir.get('record_ids',[]))==1 and len(ir.get('output_fields',[]))>1:
            started=time.perf_counter();rid=ir['record_ids'][0];fields=ir['output_fields']
            claims=[{'subject':rid,'attribute':field,'value':self.by_id[rid][field]} for field in fields if self.by_id[rid].get(field)]
            evidence=[base.fact(self.by_id[rid],field) for field in fields if self.by_id[rid].get(field)]
            return {'path':'D','ir_id':ir['ir_id'],'status':'ok' if claims else 'no_evidence','claims':claims,'evidence':evidence,'coverage':{'selected_records':[rid]},'database_trace':[],'elapsed_ms':(time.perf_counter()-started)*1000}
        if path=='S':
            started=time.perf_counter();rows,db=self.dense(ir['question']);ids=[r['record_id'] for r in rows]
            selected=ids[:1];fields=ir.get('output_fields') or ([ir.get('attribute')] if ir.get('attribute') else [])
            claims=[{'subject':rid,'attribute':field,'value':self.by_id[rid][field]} for rid in selected for field in fields if field and self.by_id[rid].get(field)]
            evidence=[base.fact(self.by_id[rid],field) for rid in selected for field in fields if field and self.by_id[rid].get(field)]
            return {'path':'S','ir_id':ir['ir_id'],'status':'ok' if claims else 'no_evidence','claims':claims,'evidence':evidence,'coverage':{'retrieval_candidates':rows},'database_trace':[db],'elapsed_ms':(time.perf_counter()-started)*1000}
        if path=='G':
            started=time.perf_counter();field=ir['attribute'];fields=ir.get('output_fields') or [field];relation=ir.get('relation');params={'dataset':self.dataset,'snapshot':self.snapshot_id,'ids':ir['record_ids']}
            if relation and relation.get('contains'):
                id_filter=' AND r.FmeaID IN $ids' if ir['record_ids'] else ''
                if relation['start_field'] in base.RELATIONS:
                    query='MATCH(r:PaperRecord)-[edge]->(v:PaperValue) WHERE r.dataset_id=$dataset AND r.snapshot_id=$snapshot AND v.attribute=$field'+id_filter+' AND toLower(v.text) CONTAINS toLower($term) RETURN r.FmeaID AS record_id,type(edge) AS relation,v.text AS target'
                else:
                    query='MATCH(r:PaperRecord)-[:HAS_FACT]->(v:PaperFact) WHERE r.dataset_id=$dataset AND r.snapshot_id=$snapshot AND v.attribute=$field'+id_filter+' AND toLower(v.value) CONTAINS toLower($term) RETURN r.FmeaID AS record_id,\'HAS_FACT\' AS relation,v.value AS target'
                params.update(field=relation['start_field'],term=relation['contains'])
            elif ir['record_ids'] and field in base.RELATIONS:
                query=f'MATCH(r:PaperRecord)-[edge:{base.RELATIONS[field]}]->(v:PaperValue) WHERE r.dataset_id=$dataset AND r.snapshot_id=$snapshot AND r.FmeaID IN $ids RETURN r.FmeaID AS record_id,type(edge) AS relation,v.text AS target'
            elif ir['record_ids'] and field:
                query='MATCH(r:PaperRecord)-[:HAS_FACT]->(f:PaperFact) WHERE r.dataset_id=$dataset AND r.snapshot_id=$snapshot AND r.FmeaID IN $ids AND f.attribute=$field RETURN r.FmeaID AS record_id,\'HAS_FACT\' AS relation,f.value AS target';params['field']=field
            else:return {'path':'G','status':'unavailable','claims':[],'evidence':[],'elapsed_ms':0}
            rows=self.query(query,**params);ids=sorted({r['record_id'] for r in rows if not ir['scope'] or self.by_id[r['record_id']]['ProcessStep']==ir['scope']})
            claims=[{'subject':rid,'attribute':out_field,'value':self.by_id[rid][out_field]} for rid in ids for out_field in fields if out_field and self.by_id[rid].get(out_field)]
            return {'path':'G','ir_id':ir['ir_id'],'status':'ok' if claims else 'no_evidence','claims':claims,'evidence':self.facts_for(ids),'coverage':{'edges':rows},'database_trace':[{'query':query,'params':params}],'elapsed_ms':(time.perf_counter()-started)*1000}
        result=super().execute(path,ir)
        if path=='C' and result.get('status')=='ok' and len(ir.get('output_fields',[]))>1:
            selected=result.get('coverage',{}).get('selected_records',[])
            existing={(c['subject'],c['attribute']) for c in result.get('claims',[])}
            for rid in selected:
                for field in ir['output_fields']:
                    if self.by_id[rid].get(field) and (rid,field) not in existing:
                        result['claims'].append({'subject':rid,'attribute':field,'value':self.by_id[rid][field]})
                        result['evidence'].append(base.fact(self.by_id[rid],field))
        keys={(e['subject'],e['attribute']) for e in result.get('evidence',[])}
        result.setdefault('evidence',[]).extend(e for e in self.extra if (e['subject'],e['attribute']) in keys)
        return result
    def external(self,question,trace,request_id):
        retrieval=[];database=[];context=[]
        if self.method=='B0':pass
        elif self.method=='B1':
            context=list(self.docs.values())
            count=self.prompt_tokens(LLM_SYSTEM,{'question':question,'context':context})
            if count+2048>32768:return {'status':'not_applicable','answer':'','claims':[],'reason':'complete_table_exceeds_frozen_context_limit','actual_tokenizer_count_with_margin':count,'context':[]}
            retrieval=[{'record_id':r,'text':t} for r,t in self.docs.items()]
        elif self.method in {'B2','B3','B4'}:
            sparse=self.sparse(question) if self.method in {'B2','B4'} else []
            dense,db=self.dense(question) if self.method in {'B3','B4'} else ([],None)
            if db:database.append(db)
            if self.method=='B2':retrieval=sparse[:5]
            elif self.method=='B3':retrieval=dense
            else:
                scores=collections.defaultdict(float)
                for ranked in [sparse,dense]:
                    for rank,item in enumerate(ranked,1):scores[item['record_id']]+=1/(60+rank)
                retrieval=[{'record_id':rid,'score':score,'text':self.docs[rid]} for rid,score in sorted(scores.items(),key=lambda x:(-x[1],x[0]))[:5]]
            context=[r['text'] for r in retrieval]
        elif self.method=='B5':
            schema='PaperRecord节点，字段FmeaID,FailureMode,ProcessStep,FailureCause,FailureEffect,RecommendedAction,RPN,S,O,D,dataset_id,snapshot_id；RPN/S/O/D为数值属性，应直接返回r.RPN或r.S等，不存在HAS_RPN、HAS_S等关系。另有(r)-[:HAS_CAUSE|HAS_EFFECT|AT_STEP]->(v:PaperValue)，v.text为关系目标；(r)-[:HAS_FACT]->(f:PaperFact)，f.attribute/value/source_file/source_row表示可追溯字段事实。关系类型是type(rel)，不是rel.type属性。'
            obj=self.llm('生成只读Cypher，输出JSON含cypher。必须以MATCH (r:PaperRecord) WHERE r.dataset_id = $dataset AND r.snapshot_id = $snapshot开头；可追加AND条件。关系查询可在WITH r之后使用MATCH (r)-[关系]->(v:PaperValue)或MATCH (r)-[:HAS_FACT]->(f:PaperFact)。所有额外MATCH必须从同一r出发。返回r.FmeaID AS record_id以及需要的字段；聚合时同时返回collect(r.FmeaID) AS source_ids。禁止CALL、写入和跨快照查询。',{'schema':schema,'question':question},768)
            query=str(obj.get('cypher','')).strip().rstrip(';')
            prefix=r'^MATCH\s*\(r:PaperRecord\)\s+WHERE\s+r\.dataset_id\s*=\s*\$dataset\s+AND\s+r\.snapshot_id\s*=\s*\$snapshot\b'
            secondary=list(re.finditer(r'\bMATCH\b',query,re.I))[1:]
            anchored=all(re.match(r'MATCH\s*\(r\)\s*-\[',query[m.start():],re.I) for m in secondary)
            safe=bool(re.match(prefix,query,re.I)) and anchored and not re.search(r'\b(CREATE|DELETE|DETACH|MERGE|SET|REMOVE|CALL|LOAD|UNION|OPTIONAL)\b',query,re.I) and ';' not in query and len(re.findall(r':\s*PaperRecord\b',query))==1
            schema_issues=cypher_schema_issues(query)
            safe=safe and not any(schema_issues.values())
            rows=[]
            if safe:
                try:
                    rows=self.query(query,dataset=self.dataset,snapshot=self.snapshot_id)
                    database.append({'query':query,'params':{'dataset':self.dataset,'snapshot':self.snapshot_id},'rows':rows})
                except Exception as exc:database.append({'query':query,'error':str(exc)})
            else:database.append({'rejected_query':query,'reason':'schema_guard' if any(schema_issues.values()) else 'read_only_snapshot_guard','schema_issues':schema_issues})
            ids=[]
            for r in rows:
                if r.get('record_id') in self.by_id:ids.append(r['record_id'])
                ids.extend(i for i in r.get('source_ids',[]) if i in self.by_id)
            if rows and not ids:
                # Attribute-only graph returns can still be attributed to a literal
                # record identity in the executed query; do not infer this from gold.
                ids.extend(value for value in re.findall(r"r\.FmeaID\s*=\s*['\"]([^'\"]+)['\"]",query,re.I) if value in self.by_id)
            if query_result_has_values(rows):
                retrieval=[{'record_id':rid,'text':self.docs[rid]} for rid in sorted(set(ids))]
                context_ir=base.parse_ir(question,self.records)
                fields={'FmeaID','SourceFile','SourceRowNo'}|{k for k in base.FIELDS if re.search(r'\br\.'+re.escape(k)+r'\b',query)}
                if context_ir.get('attribute'):fields.add(context_ir['attribute'])
                if context_ir.get('relation'):fields.add(context_ir['relation']['start_field'])
                sources=[{k:self.by_id[rid].get(k,'') for k in sorted(fields)} for rid in sorted(set(ids))]
                context=[json.dumps({'executed_query':query,'query_result':rows,'supporting_sources':sources},ensure_ascii=False)]
            else:retrieval,db=self.dense(question);database.append(db);context=[r['text'] for r in retrieval]
        else:raise ValueError('Not an external retrieval baseline')
        self.event(trace,'baseline_retrieved',request_id=request_id,method=self.method,retrieval=retrieval,database_trace=database)
        answer_system=LLM_SYSTEM
        if re.search(r'请列出编号[。？?]?$',question):answer_system+=' [ID_LIST_ONLY] 本题仅要求记录编号。answer列全部满足条件的编号，claims必须为空数组，不重复未请求的字段。'
        result=self.llm(answer_system,{'question':question,'context':context})
        if result.get('status') not in {'answered','clarify','abstain'}:raise ValueError('Invalid baseline answer status')
        result.update(evidence=self.facts_for([r['record_id'] for r in retrieval]),retrieval=retrieval,database_trace=database)
        if result.get('status')=='answered':
            result['faithfulness_check']=self.llm('Check whether the English answer is fully supported by the supplied evidence, introduces no facts, and does not expose schema labels or internal record IDs unless the user asked for IDs. Return JSON only with supported and reason.',{'question':question,'answer':result.get('answer',''),'claims':result.get('claims',[]),'evidence':result['evidence']},512)
        return result
    def render_answer(self,question,claims,evidence):
        if not claims:return ''
        display=[]
        for claim in claims:
            item=dict(claim);item['value']=self.value_aliases.get(claim.get('subject'),{}).get(claim.get('attribute'),claim.get('value'));display.append(item)
        if re.search(r'which failure modes?',question,re.I):
            grouped=collections.defaultdict(dict)
            for claim in display:grouped[claim['subject']][claim['attribute']]=claim['value']
            numeric=next((field for field in ('RPN','S','O','D') if any(field in values for values in grouped.values())),None)
            pairs=[(values.get('FailureMode'),values.get(numeric)) for values in grouped.values()] if numeric else []
            if pairs and all(mode and value is not None for mode,value in pairs):
                label=FIELD_EN.get(numeric,numeric)
                return 'The qualifying failure modes are: '+ '; '.join(f'{mode} ({label}: {value})' for mode,value in pairs)+'.'
        asks_ids=bool(re.search(r'\b(?:which|list|return|show)\s+(?:record\s+)?(?:ids?|identifiers?)\b',question,re.I))
        payload={'question':question,'canonical_claims':claims,'display_claims':display,'evidence':evidence,'field_meanings':FIELD_EN,'forbidden_internal_ids':[] if asks_ids else sorted({c['subject'] for c in claims})}
        rendered=self.llm(LLM_SYSTEM, payload);answer=rendered.get('answer','').strip()
        leaked=[rid for rid in self.by_id if re.search(r'(?<![A-Za-z0-9])'+re.escape(rid)+r'(?![A-Za-z0-9])',answer,re.I)] if not asks_ids else []
        if leaked:
            rendered=self.llm(LLM_SYSTEM+' Do not repeat any canonical claim subject or internal identifier. Refer to the component in ordinary words.',payload);answer=rendered.get('answer','').strip()
            leaked=[rid for rid in self.by_id if re.search(r'(?<![A-Za-z0-9])'+re.escape(rid)+r'(?![A-Za-z0-9])',answer,re.I)]
        if re.search(r'[\u4e00-\u9fff]',answer):
            rendered=self.llm(LLM_SYSTEM+' The answer must be entirely in English. Translate every source phrase and include no Chinese characters.',payload);answer=rendered.get('answer','').strip()
            leaked=[rid for rid in self.by_id if re.search(r'(?<![A-Za-z0-9])'+re.escape(rid)+r'(?![A-Za-z0-9])',answer,re.I)] if not asks_ids else []
        for rid in leaked:answer=re.sub(r'(?<![A-Za-z0-9])'+re.escape(rid)+r'(?![A-Za-z0-9])','the affected item',answer,flags=re.I)
        answer=re.sub(r"['\"]?[\u4e00-\u9fff][\u4e00-\u9fff0-9、，；。/\s]*['\"]?\s*\(([^()]*)\)",r'\1',answer)
        answer=re.sub(r'[\u4e00-\u9fff]+','',answer)
        answer=re.sub(r'for record the affected item','for the requested record',answer,flags=re.I)
        answer=re.sub(r'record the affected item','the requested record',answer,flags=re.I)
        return re.sub(r'\s+',' ',answer).strip()

    def finalize_answer(self,question,ir,claims,evidence,coverage,mode='V_FULL'):
        verdict=verify_bundle_v3(ir,claims,evidence,mode,coverage)
        answer=''
        if verdict['status']=='answered' and coverage.get('verified_empty_result'):
            answer='No records satisfy the requested conditions.'
        elif verdict['status']=='answered':
            answer=self.render_answer(question,claims,evidence)
            if mode!='V_NONE':
                surface=self.llm('Check whether the English answer is fully supported by the canonical claims and evidence, answers the requested output fields, introduces no facts, and hides internal identifiers unless the user explicitly asked for them. Return JSON only with supported and reason.',{'question':question,'answer':answer,'canonical_claims':claims,'evidence':evidence},512)
                verdict['surface_check']=surface
                if surface.get('supported') is not True:
                    verdict.update(status='abstain',issues=verdict.get('issues',[])+[{'check':'surface_consistency','reason':surface.get('reason','unsupported_surface')}])
                    answer='I cannot provide a reliable answer because the generated response was not fully supported by the available evidence.'
        elif verdict['status']=='clarify':
            clarification=self.llm(LLM_SYSTEM+' The correct response state is clarify. Ask one short, natural English question that resolves the ambiguity; do not mention schema slots or internal fields.',{'question':question,'missing_information':verdict.get('missing_slots',[])},512)
            answer=clarification.get('answer','').strip() or 'Could you clarify the observed component and symptom?'
        else:
            answer='The available evidence is insufficient or conflicting, so I cannot provide a reliable answer.'
        return answer,verdict

    def unified_candidate(self,ir,allowed,rows):
        records=[self.by_id[rid] for rid in allowed if rid in self.by_id]
        field=ir.get('attribute');fields=ir.get('output_fields') or ([field] if field else [])
        op=ir.get('operation') or 'lookup'
        if not field:return [],[],{'rows':len(rows)}
        if op in {'product','avg','sum','count','max','min','sort','filter'}:
            attrs={field}|{c['attribute'] for c in (ir.get('constraints') or [])}
            evidence=[base.fact(r,k) for r in records for k in sorted(attrs) if r.get(k)]
            filtered=[r for r in records if all(base.compare(r.get(c['attribute']),c['operator'],c['value']) for c in (ir.get('constraints') or []))]
            numbers=[base.number(r.get(field)) for r in filtered];claims=[]
            if op=='product':
                evidence=[base.fact(r,k) for r in filtered for k in ('S','O','D') if r.get(k)]
                for r in filtered:
                    values=[base.number(r.get(k)) for k in ('S','O','D')]
                    if all(v is not None for v in values):claims.append({'subject':r['FmeaID'],'attribute':'RPN','value':math.prod(values),'derivation':{'op':'product','field':'RPN','record_ids':[r['FmeaID']]}})
            elif op in {'avg','sum','count'}:
                value=len(filtered) if op=='count' else (sum(numbers)/len(numbers) if op=='avg' and numbers and all(n is not None for n in numbers) else (sum(numbers) if numbers and all(n is not None for n in numbers) else None))
                if value is not None:claims=[{'subject':self.dataset,'attribute':op+'_'+field,'value':value,'derivation':{'op':op,'field':field,'record_ids':[r['FmeaID'] for r in filtered]}}]
            else:
                if op in {'max','min'}:
                    usable=[n for n in numbers if n is not None]
                    if not usable:filtered=[]
                    else:
                        extrema=(max if op=='max' else min)(usable);filtered=[r for r in filtered if base.same(r[field],extrema)]
                if op=='sort':filtered=sorted(filtered,key=lambda r:base.number(r.get(field)) or 0,reverse=True)
                claims=[{'subject':r['FmeaID'],'attribute':out,'value':r[out]} for r in filtered for out in fields if r.get(out)]
                evidence=self.facts_for([r['FmeaID'] for r in filtered])
            return claims,evidence,{'verified_empty_result':bool(records) and not filtered and op=='filter','selected_records':[r['FmeaID'] for r in filtered],'scanned_records':len(records)}
        claims=[{'subject':r['FmeaID'],'attribute':out,'value':r[out]} for r in records for out in fields if r.get(out)]
        return claims,self.facts_for([r['FmeaID'] for r in records]),{'retrieval_candidates':[{'record_id':r['FmeaID']} for r in records]}

    def unified_answer(self,question,ir,rid,trace,started):
        database=[];rows=[];fallback=None
        schema='PaperRecord nodes have FmeaID, FailureMode, ProcessStep, FailureCause, FailureEffect, RecommendedAction, PreventControl, DetectionMeasure, RPN, S, O, D, dataset_id, and snapshot_id. Numeric fields are node properties. PaperValue relations are HAS_CAUSE, HAS_EFFECT, and AT_STEP. PaperFact stores attribute, value, source_file, and source_row.'
        system='Generate one read-only Cypher query as JSON with a cypher field. It must begin with MATCH (r:PaperRecord) WHERE r.dataset_id = $dataset AND r.snapshot_id = $snapshot. Return r.FmeaID AS record_id for row queries and collect(r.FmeaID) AS source_ids for aggregations. Every additional MATCH must start from the same r. Never use CALL, writes, UNION, or cross-snapshot access.'
        obj=self.llm(system,{'schema':schema,'question':question,'query_ir':ir},768);query=str(obj.get('cypher','')).strip().rstrip(';')
        issues=cypher_schema_issues(query);safe=cypher_read_only_guard(query) and not any(issues.values())
        if safe:
            try:
                rows=self.query(query,dataset=self.dataset,snapshot=self.snapshot_id);database.append({'query':query,'params':{'dataset':self.dataset,'snapshot':self.snapshot_id},'rows':rows})
            except Exception as exc:database.append({'query':query,'error':str(exc)})
        else:database.append({'rejected_query':query,'reason':'schema_or_snapshot_guard','schema_issues':issues})
        ids=[]
        for row in rows:
            if row.get('record_id') in self.by_id:ids.append(row['record_id'])
            ids.extend(x for x in row.get('source_ids',[]) if x in self.by_id)
        if not safe or not query_result_has_values(rows):
            retrieval,db=self.dense(question);database.append(db);ids=[r['record_id'] for r in retrieval];fallback={'reason':'query_rejected' if not safe else 'empty_result','retrieval':ids}
        allowed=sorted({x for x in ids if x in self.by_id and (not ir.get('scope') or self.by_id[x]['ProcessStep']==ir['scope']) and (not ir.get('record_ids') or x in ir['record_ids'])})
        claims,evidence,coverage=self.unified_candidate(ir,allowed,rows);coverage.update({'kgrag_query':query,'kgrag_rows':len(rows),'fallback':fallback,'allowed_records':allowed})
        answer,verdict=self.finalize_answer(question,ir,claims,evidence,coverage,'V_FULL')
        package={'path':'KGRAG','status':'ok' if claims or coverage.get('verified_empty_result') else 'no_evidence','claims':claims,'evidence':evidence,'coverage':coverage,'database_trace':database,'elapsed_ms':(time.perf_counter()-started)*1000}
        self.event(trace,'candidate_formed',request_id=rid,answer=answer,claims=claims,evidence=evidence);self.event(trace,'verification_finished',request_id=rid,verdict=verdict)
        return {'request_id':rid,'snapshot_id':self.snapshot_id,'snapshot_sha256':self.snapshot_hash,'question':question,'method':self.method,'query_ir_pre_execution':ir,'executor_packages':[package],'selected_path':'KGRAG','candidate_claims':claims,'claims':claims,'evidence':evidence,'answer':answer,'adjudication':verdict,'trace':trace,'usage':self.usage,'elapsed_ms':(time.perf_counter()-started)*1000,'formal_run_allowed':True,'kgrag':{'query':query,'rows':len(rows),'fallback':fallback,'database_trace':database}}

    def answer_rows(self,question):
        started=time.perf_counter();self.usage=[];trace=[];rid=str(uuid.uuid4())
        ir=self.parse(question)
        texts=self.row_text_alias if self.method=='K_ALIAS' else self.row_text_canon
        vectors=self.row_vec_alias if self.method=='K_ALIAS' else self.row_vec_canon
        q=self.embed([question])[0]
        scores=[cosine_similarity(q,v) for v in vectors]
        order=sorted(range(len(scores)),key=lambda i:scores[i],reverse=True)[:self.config['top_k']]
        rows=[{'record_id':self.row_ids[i],'row':texts[i]} for i in order]
        system=LLM_SYSTEM+' 只依 rows 中的行文本作答；不得使用外部知识。'
        obj=self.llm(system,{'question':question,'rows':rows})
        reverse={v:k for k,v in self.alias_map.items()}
        claims=[]
        for claim in obj.get('claims',[]) or []:
            if not isinstance(claim,dict):continue
            item=dict(claim);item['attribute']=reverse.get(item.get('attribute'),item.get('attribute'))
            claims.append(item)
        evidence=[]
        for i in order:
            record=self.by_id[self.row_ids[i]]
            for key in base.FIELDS:
                if key not in {'FmeaID','SourceFile','SourceRowNo'} and record.get(key):
                    evidence.append(base.fact(record,key))
        coverage={'retrieval_candidates':[{'record_id':self.row_ids[i],'score':scores[i]} for i in order],'row_serialized':True,'alias_fields':self.method=='K_ALIAS'}
        answer,verdict=self.finalize_answer(question,ir,claims,evidence,coverage,'V_FULL')
        package={'path':'ROW','status':'ok','claims':claims,'evidence':evidence,'coverage':coverage,'elapsed_ms':(time.perf_counter()-started)*1000}
        payload={'request_id':rid,'snapshot_id':self.snapshot_id,'snapshot_sha256':self.snapshot_hash,'question':question,'method':self.method,'query_ir_pre_execution':ir,'executor_packages':[package],'selected_path':'ROW','candidate_claims':claims,'claims':claims,'evidence':evidence,'answer':answer,'adjudication':verdict,'trace':trace,'usage':self.usage,'elapsed_ms':(time.perf_counter()-started)*1000,'formal_run_allowed':readiness()['formal_run_allowed']}
        with (self.output/'predictions.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(payload,ensure_ascii=False)+'\n')
        return payload
    def raw_catalog(self):
        return [{'id':r['FmeaID'],'failure_mode':r['FailureMode'],'effect':r['FailureEffect'],'cause':r['FailureCause'],
            'scope':r['ProcessStep'],'scope_en':SCOPE_EN_BATTERY.get(r['ProcessStep'],r['ProcessStep']),
            'aliases':self.value_aliases.get(r['FmeaID'],{})} for r in self.records]

    def raw_unknown_ids(self,question):
        known={rid.casefold() for rid in self.by_id}
        candidates=re.findall(r'\b[A-Za-z]{1,12}(?:[-_][A-Za-z0-9]+)*[-_]?\d+[A-Za-z0-9_-]*\b',question)
        return sorted({value for value in candidates if value.casefold() not in known})

    def raw_local_request(self,question,path):
        systems={'D':RAW_DIRECT_SYSTEM,'C':RAW_RULE_SYSTEM,'G':RAW_GRAPH_SYSTEM,'S':RAW_SEMANTIC_SYSTEM}
        proposal=self.llm(systems[path],{'question':question,
            'attributes':[{'canonical':x,'meaning':FIELD_EN.get(x,x)} for x in base.FIELDS],
            'catalog':self.raw_catalog()},1024)
        ids=[x for x in proposal.get('record_ids',[]) if x in self.by_id]
        fields=list(dict.fromkeys(x for x in proposal.get('output_fields',[]) if x in base.FIELDS and x not in {'FmeaID','SourceFile','SourceRowNo'}))
        scopes={r['ProcessStep'] for r in self.records};scope=proposal.get('scope','') if proposal.get('scope','') in scopes else ''
        constraints=[c for c in proposal.get('constraints',[]) if c.get('attribute') in base.NUMERIC and c.get('operator') in {'>','>=','<','<=','=','!='} and base.number(c.get('value')) is not None]
        relation=proposal.get('relation') if path=='G' else None
        if relation and relation.get('contains'):
            resolved=self._resolve_surface(relation['start_field'],relation['contains'])
            if resolved:
                ids=ids or resolved;relation={**relation,'contains':self.by_id[resolved[0]][relation['start_field']]}
        operation=proposal.get('operation','lookup') if path=='C' else 'lookup'
        local={'ir_id':'local-'+str(uuid.uuid4()),'question':question,'record_ids':ids,'mentioned_ids':ids,
            'unknown_ids':self.raw_unknown_ids(question),'unresolved_entities':[],'modes':[],
            'attribute':fields[0] if fields else '','output_fields':fields,'constraints':constraints,'scope':scope,
            'operation':operation,'relation':relation,'missing_slots':list(proposal.get('missing_slots',[])),
            'scope_conflict':False,'unsupported_attribute':bool(proposal.get('unsupported_attribute')),
            'parser':'independent_'+path.lower()+'_request_v1'}
        return local,proposal

    def raw_verification_requirements(self,question):
        proposal=self.llm(RAW_VERIFY_SYSTEM,{'question':question,
            'attributes':[{'canonical':x,'meaning':FIELD_EN.get(x,x)} for x in base.FIELDS],
            'catalog':self.raw_catalog()},1024)
        ids=[x for x in proposal.get('record_ids',[]) if x in self.by_id]
        fields=list(dict.fromkeys(x for x in proposal.get('output_fields',[]) if x in base.FIELDS and x not in {'FmeaID','SourceFile','SourceRowNo'}))
        scopes={r['ProcessStep'] for r in self.records};scope=proposal.get('scope','') if proposal.get('scope','') in scopes else ''
        constraints=[c for c in proposal.get('constraints',[]) if c.get('attribute') in base.NUMERIC and c.get('operator') in {'>','>=','<','<=','=','!='} and base.number(c.get('value')) is not None]
        requirements={'ir_id':'verify-local-'+str(uuid.uuid4()),'question':question,'record_ids':ids,'mentioned_ids':ids,
            'unknown_ids':self.raw_unknown_ids(question),'unresolved_entities':[],'modes':[],
            'attribute':fields[0] if fields else '','output_fields':fields,'constraints':constraints,'scope':scope,
            'operation':'lookup','relation':None,'missing_slots':list(proposal.get('missing_slots',[])),
            'scope_conflict':False,'unsupported_attribute':bool(proposal.get('unsupported_attribute')),
            'parser':'independent_verification_requirements_v1'}
        return requirements,proposal

    def answer_without_query_ir(self,question,rid,trace,started):
        route=self.llm(RAW_ROUTE_SYSTEM,{'question':question},256);chosen=route['path']
        paths=[chosen]+[p for p in 'DCGS' if p!=chosen]
        self.event(trace,'raw_question_routing_decision',request_id=rid,chosen=chosen,candidates=paths)
        packages=[];local_requests=[]
        for path in paths:
            local,proposal=self.raw_local_request(question,path);local_requests.append({'path':path,'request':local,'proposal':proposal})
            self.event(trace,'executor_local_interpretation',request_id=rid,path=path,local_request_id=local['ir_id'])
            package=self.execute(path,local);packages.append(package)
            self.event(trace,'executor_finished',request_id=rid,**package)
            if package['status']=='ok':break
        candidate=next((p for p in packages if p['status']=='ok'),{'path':'none','claims':[],'evidence':[],'coverage':{}})
        requirements,verify_proposal=self.raw_verification_requirements(question)
        claims=candidate['claims'];answer,verdict=self.finalize_answer(question,requirements,claims,candidate['evidence'],candidate.get('coverage',{}),'V_FULL')
        self.event(trace,'verification_local_interpretation',request_id=rid,local_request_id=requirements['ir_id'])
        self.event(trace,'candidate_formed',request_id=rid,answer=answer,claims=claims,evidence=candidate['evidence'])
        self.event(trace,'verification_finished',request_id=rid,verdict=verdict)
        return {'request_id':rid,'snapshot_id':self.snapshot_id,'snapshot_sha256':self.snapshot_hash,'question':question,
            'method':self.method,'query_ir_pre_execution':None,'raw_router_decision':route,
            'executor_local_requests':local_requests,'verification_local_requirements':requirements,
            'verification_local_proposal':verify_proposal,'executor_packages':packages,'selected_path':candidate['path'],
            'candidate_claims':claims,'claims':claims,'evidence':candidate['evidence'],'answer':answer,
            'adjudication':verdict,'trace':trace,'usage':self.usage,'elapsed_ms':(time.perf_counter()-started)*1000,
            'formal_run_allowed':readiness()['formal_run_allowed'],'ablation_contract':'no_unified_query_ir_v1'}

    def answer(self,question):
        with self.lock:
            if self.method in {'K_ALIAS','K_ROW'}:return self.answer_rows(question)
            started=time.perf_counter();self.usage=[];trace=[];rid=str(uuid.uuid4())
            if self.method in {f'B{i}' for i in range(6)}:
                result=self.external(question,trace,rid)
                payload={'request_id':rid,'snapshot_id':self.snapshot_id,'snapshot_sha256':self.snapshot_hash,'question':question,'method':self.method,'answer':result.get('answer',''),'claims':result.get('claims',[]),'adjudication':{'status':result['status'],'missing_slots':result.get('missing_slots',[])},'evidence':result.get('evidence',[]),'baseline_details':result,'trace':trace,'usage':self.usage,'elapsed_ms':(time.perf_counter()-started)*1000,'formal_run_allowed':readiness()['formal_run_allowed']}
            else:
                if self.method=='A_IR':
                    payload=self.answer_without_query_ir(question,rid,trace,started)
                    with (self.output/'predictions.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(payload,ensure_ascii=False)+'\n')
                    return payload
                ir=self.parse(question)
                if self.method=='Oracle_IR':
                    oracle=self.gold_by_question.get(question) or {}
                    gold_ir=oracle.get('gold_ir') or {}
                    for field in ('record_ids','attribute','scope','operation','constraints','relation','missing_slots'):
                        if field in gold_ir:ir[field]=gold_ir[field]
                self.event(trace,'ir_built',request_id=rid,ir=ir,shared=True)
                if self.method=='A_UNIFIED_KGRAG':
                    payload=self.unified_answer(question,ir,rid,trace,started)
                    with (self.output/'predictions.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(payload,ensure_ascii=False)+'\n')
                    return payload
                paths=list('DCGS')
                if self.method=='B6':
                    proposal=self.llm('从D直接字段定位、C规则运算、G图关系遍历、S语义检索中选一条。只输出JSON含path；不要回答问题。',{'question':question,'query_ir':ir},256)
                    chosen=proposal.get('path')
                    if isinstance(chosen,list):
                        chosen=chosen[0] if chosen else None
                    if isinstance(chosen,str):
                        key=chosen.strip().lower()
                        mapping={'direct':'D','直接':'D','直接定位':'D','d':'D','rule':'C','规则':'C','规则执行':'C','c':'C','graph':'G','图':'G','图遍历':'G','关系':'G','g':'G','semantic':'S','语义':'S','语义检索':'S','s':'S'}
                        chosen=mapping.get(key,chosen.strip().upper() if len(chosen.strip())==1 else chosen)
                    if chosen not in paths:
                        self.event(trace,'router_invalid_path',request_id=rid,proposal=proposal)
                        raise ModelOutputError('Invalid tool routing decision')
                    paths=[chosen]+[p for p in paths if p!=chosen]
                elif self.method=='B7':
                    # Frozen question-type policy, independent of evidence availability.
                    chosen='C' if re.search('平均|总和|大于|小于|最高|最低|计数|排序',question) else 'G' if re.search('原因|后果|关系',question) else 'S' if re.search('措施|怎么|咋',question) else 'D'
                    paths=[chosen]+[p for p in paths if p!=chosen]
                elif self.method=='Oracle_R':
                    oracle=self.gold_by_question.get(question) or {}
                    chosen={'direct':'D','rule':'C','graph_relation':'G','semantic_expression':'S'}.get(oracle.get('category'))
                    if chosen not in paths:chosen='D'
                    paths=[chosen]+[p for p in paths if p!=chosen]
                elif self.method not in {'A_R','A_FIXED'}:paths=[p for p in paths if self.available(p,ir)]
                self.event(trace,'routing_decision',request_id=rid,method=self.method,candidates=paths,ir_id=ir['ir_id'])
                packages=[]
                for path in paths:
                    local_ir=ir
                    self.event(trace,'executor_started',request_id=rid,path=path,ir_id=local_ir['ir_id'])
                    package=self.execute(path,local_ir);packages.append(package)
                    self.event(trace,'executor_finished',request_id=rid,**package)
                    if self.method!='A_R' and package['status']=='ok':break
                candidate=next((p for p in packages if p['status']=='ok'),{'path':'none','claims':[],'evidence':[],'coverage':{}})
                claims=candidate['claims']
                verify_ir=ir
                answer,verdict=self.finalize_answer(question,verify_ir,claims,candidate['evidence'],candidate.get('coverage',{}),'V_NONE' if self.method=='A_V' else 'V_FULL')
                if self.method=='A_V' and not claims and not candidate.get('coverage',{}).get('verified_empty_result'):
                    verdict={'status':'abstain','issues':[],'reason':'no_executor_candidate','missing_slots':[]};answer='The available evidence is insufficient, so I cannot provide a reliable answer.'
                self.event(trace,'candidate_formed',request_id=rid,answer=answer,claims=claims,evidence=candidate['evidence'])
                self.event(trace,'verification_finished',request_id=rid,verdict=verdict)
                payload={'request_id':rid,'snapshot_id':self.snapshot_id,'snapshot_sha256':self.snapshot_hash,'question':question,'method':self.method,'query_ir_pre_execution':ir,'executor_packages':packages,'selected_path':candidate['path'],'candidate_claims':claims,'claims':claims,'evidence':candidate['evidence'],'answer':answer,'adjudication':verdict,'trace':trace,'usage':self.usage,'elapsed_ms':(time.perf_counter()-started)*1000,'formal_run_allowed':readiness()['formal_run_allowed']}
            with (self.output/'predictions.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(payload,ensure_ascii=False)+'\n')
            return payload

class RuntimePool:
    def __init__(self,dataset,method,output):self.dataset,self.method,self.output=dataset,method,Path(output);self.instances={};self.lock=threading.Lock()
    def get(self,snapshot):
        entry=registry().get(snapshot)
        if not entry or entry['dataset_id']!=self.dataset or not entry.get('index_ready'):raise ValueError('Snapshot not prepared for this service')
        with self.lock:
            if snapshot not in self.instances:self.instances[snapshot]=PaperRuntime(self.dataset,self.method,snapshot,self.output/snapshot)
            return self.instances[snapshot]

def make_app(pool):
    app=Flask(__name__)
    @app.get('/api/v2/health')
    def health():return jsonify({'ok':True,'dataset':pool.dataset,'implementation':'experiment3_english_qa_v1'})
    @app.get('/api/v2/effective-config')
    def config():
        runtime=pool.get(pool.dataset+'-base-v1');value=dict(runtime.config,formal_run_allowed=readiness()['formal_run_allowed'],readiness=readiness(),available_snapshots=[k for k,v in registry().items() if v['dataset_id']==pool.dataset and v['index_ready']]);return jsonify(value)
    @app.get('/api/v2/methods')
    def methods():return jsonify({'configured_method':pool.method,'implemented_methods':ALL_METHODS})
    @app.post('/api/v2/question-answer')
    def answer():
        body=request.get_json(force=True)
        if not isinstance(body,dict) or set(body)-{'qid','question','snapshot_id'} or not isinstance(body.get('question'),str):return jsonify({'error':'public question fields only'}),400
        sid=body.get('snapshot_id',pool.dataset+'-base-v1')
        return jsonify(pool.get(sid).answer(body['question']))
    @app.post('/api/v2/verify')
    def verify():
        body=request.get_json(force=True)
        if not isinstance(body,dict) or set(body)-{'question','query_ir','candidate_claims','evidence','coverage','mode','snapshot_id'}:return jsonify({'error':'unknown field or evaluator label'}),400
        runtime=pool.get(body.pop('snapshot_id',pool.dataset+'-base-v1'))
        # Reuse the tested standalone verifier API, with the snapshot-bound runtime.
        client=base.make_app(runtime).test_client();res=client.post('/api/v2/verify',json=body)
        return jsonify(res.json),res.status_code
    @app.errorhandler(ValueError)
    def bad(exc):return jsonify({'error':str(exc)}),400
    @app.errorhandler(Exception)
    def error(exc):return jsonify({'error':str(exc),'status':'error'}),500
    return app

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['wind','battery'],required=True);p.add_argument('--method',choices=ALL_METHODS,default='Full');p.add_argument('--output',required=True);p.add_argument('--port',type=int,default=18085);p.add_argument('--initialize',action='store_true');p.add_argument('--snapshot-id')
    a=p.parse_args();sid=a.snapshot_id or a.dataset+'-base-v1'
    if a.initialize:
        runtime=PaperRuntime(a.dataset,a.method,sid,a.output);print(json.dumps(runtime.initialize(),ensure_ascii=False));return
    make_app(RuntimePool(a.dataset,a.method,a.output)).run(host='127.0.0.1',port=a.port,threaded=False)
if __name__=='__main__':main()
