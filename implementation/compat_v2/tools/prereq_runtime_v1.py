"""Experimental v2 execution harness, deliberately separate from demo code.

This is a new, versioned implementation; results are not interchangeable with
legacy Full. Public inputs never include evaluator labels. Source CSVs stay read-only.
"""
from __future__ import annotations
import argparse, csv, dataclasses, hashlib, json, math, os, re, threading, time, uuid
from pathlib import Path
from collections import defaultdict
from urllib.request import Request,urlopen
from flask import Flask,request,jsonify
from neo4j import GraphDatabase

ROOT=Path(__file__).resolve().parents[1]
FIELDS={
 'FmeaID':['FmeaID','fmea_id'], 'ProcessStep':['ProcessStep','item_function'],
 'FailureMode':['FailureMode','failure_mode'],'FailureCause':['FailureCause','failure_cause'],
 'FailureEffect':['FailureEffect','failure_effect'],'RecommendedAction':['RecommendedAction','recommended_action'],
 'PreventControl':['PreventControl','prevention_control'],'DetectionMeasure':['DetectionMeasure','detection_control'],
 'S':['S','severity'],'O':['O','occurrence'],'D':['D','detection'],'RPN':['RPN','rpn'],
 'SourceFile':['SourceFile'],'SourceRowNo':['SourceRowNo']}
ALIASES={
 'RPN':['RPN','风险优先数','风险值','风险分'], 'S':['严重度','严重性'],
 'O':['发生度','发生频率'], 'D':['探测度','可探测度','检测难度'],
 'FailureMode':['失效模式','故障名称'], 'FailureCause':['原因','为什么','为啥','机理'],
 'FailureEffect':['后果','影响','会怎样'], 'RecommendedAction':['建议措施','应对措施','怎么处理','咋处理','应对方法','改进措施'],
 'PreventControl':['预防控制','预防措施'],'DetectionMeasure':['探测措施','检测措施'],
 'ProcessStep':['项目','工序','功能位置']}
NUMERIC={'S','O','D','RPN'}
RELATIONS={'FailureCause':'HAS_CAUSE','FailureEffect':'HAS_EFFECT','ProcessStep':'AT_STEP'}
METHODS={'Full','A_IR','A_R','A_FIXED','A_V','A_D','A_C','A_G','A_S'}
MASKS={'V_FULL':set(),'V_ENTITY':{'entity'},'V_CONSTRAINT':{'constraint'},'V_SUFFICIENCY':{'sufficiency'},'V_CONFLICT':{'conflict'},'V_NONE':{'entity','constraint','sufficiency','conflict'}}
FORBIDDEN={'gold','gold_ir','gold_answer','expected_terms','expected_status','should_reject','valid_routes','preferred_route','expected_route'}

def digest(value):
    data=value if isinstance(value,bytes) else json.dumps(value,ensure_ascii=False,sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()

def norm(value):return re.sub(r'\s+',' ',str(value or '').strip()).casefold()
def clean(value):return '' if norm(value) in {'','-','n/a','nan','none'} else str(value).strip()
def number(value):
    try:return float(value)
    except (ValueError,TypeError):return None
def same(a,b):
    x,y=number(a),number(b)
    return math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-8) if x is not None and y is not None else norm(a)==norm(b)
def compare(a,op,b):
    a,b=number(a),number(b)
    if a is None or b is None:return False
    return {'>':a>b,'>=':a>=b,'<':a<b,'<=':a<=b,'=':same(a,b),'!=':not same(a,b)}[op]

def http_json(url,payload):
    req=Request(url,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urlopen(req,timeout=120) as response:return json.load(response)

def load_records(dataset):
    path=ROOT/'data'/'normalized'/f'{dataset}_canonical.csv'
    with path.open(encoding='utf-8-sig',newline='') as f:raw=list(csv.DictReader(f))
    records=[]
    for i,item in enumerate(raw,2):
        rec={field:clean(next((item[k] for k in aliases if k in item),'')) for field,aliases in FIELDS.items()}
        rec['SourceFile']=rec['SourceFile'] or path.name
        rec['SourceRowNo']=rec['SourceRowNo'] or str(i)
        rec['dataset_id']=dataset
        if not rec['FmeaID'] or not rec['FailureMode']:raise ValueError(f'Missing record identity at row {i}')
        records.append(rec)
    if len({r['FmeaID'] for r in records})!=len(records):raise ValueError('Duplicate record ID')
    return records,digest(path.read_bytes())

def parse_ir(question,records):
    q=norm(question)
    ids=[r['FmeaID'] for r in records if re.search(r'(?<![a-z0-9])'+re.escape(r['FmeaID'].casefold())+r'(?![a-z0-9])',q)]
    known={r['FmeaID'].casefold() for r in records}
    mentioned=re.findall(r'(?<![a-z0-9])([a-z]{1,8}\d{1,6})(?![a-z0-9])',q)
    unknown=[v.upper() for v in mentioned if v not in known]
    modes=sorted({r['FailureMode'] for r in records if norm(r['FailureMode']) in q},key=len,reverse=True)
    scope=next((s for s in sorted({r['ProcessStep'] for r in records},key=len,reverse=True) if s and norm(s) in q),'')
    attribute=''
    # Longer aliases and explicit fields precede ambiguous general phrases.
    matches=[(q.rfind(norm(alias))+len(alias),len(alias),field) for field,aliases in ALIASES.items() for alias in [field,*aliases] if norm(alias) in q and (len(alias)>1 or re.search(r'(?<![a-z0-9])'+norm(alias)+r'(?![a-z0-9])',q))]
    if matches:attribute=max(matches)[2]
    constraints=[]
    operators={'大于等于':'>=','小于等于':'<=','不少于':'>=','不超过':'<=','大于':'>','小于':'<','高于':'>','低于':'<','等于':'=','>':'>','>=':'>=','<':'<','<=':'<=','=':'='}
    for metric in NUMERIC:
        pattern=rf'(?<![a-z]){metric.casefold()}\s*(大于等于|小于等于|不少于|不超过|大于|小于|高于|低于|等于|>=|<=|>|<|=)\s*(-?\d+(?:\.\d+)?)'
        for m in re.finditer(pattern,q):constraints.append({'attribute':metric,'operator':operators[m[1]],'value':float(m[2])})
    operation=next((op for cues,op in [(['平均'],'avg'),(['总和','合计'],'sum'),(['多少条','几条','数量','计数'],'count'),(['最高','最大'],'max'),(['最低','最小'],'min'),(['排序'],'sort'),(['计算rpn','计算风险优先数'],'product')] if any(c in q for c in cues)), 'filter' if constraints else 'lookup')
    start_field=next((field for field,cues in [('FailureCause',['原因包含','原因中含','由原因']),('FailureEffect',['后果包含','后果中含','造成后果'])] if any(c in q for c in cues)),None)
    quoted=re.findall(r'[“"「](.*?)[”"」]',str(question))
    relation={'start_field':start_field,'contains':quoted[-1] if start_field and quoted else ''} if start_field else None
    if relation:attribute=attribute if attribute not in {start_field,'ProcessStep'} else 'FailureMode'
    target_ids=ids or [r['FmeaID'] for r in records if r['FailureMode'] in modes]
    scope_ids=[r['FmeaID'] for r in records if not scope or r['ProcessStep']==scope]
    conflicts=bool(target_ids and scope and not set(target_ids)&set(scope_ids))
    ambiguous=not ids and bool(modes) and len(set(target_ids)&set(scope_ids))>1 and operation=='lookup'
    missing=[]
    if operation=='lookup' and not target_ids and not unknown and not relation:
        if any(x in q for x in ['这个','该故障','这条','它的']):missing.append('entity')
    if ambiguous:missing.append('scope')
    if not attribute:missing.append('attribute')
    if target_ids and scope:target_ids=[x for x in target_ids if x in scope_ids]
    if not scope and any(x in q for x in ['这个项目','该项目','这个范围']):missing.append('scope')
    explicit_names=re.findall(r'失效模式[为是]?\s*[“"]([^”"]+)[”"]',str(question))
    unresolved=[x for x in explicit_names if x not in {r['FailureMode'] for r in records}]
    unsupported=bool(not attribute and re.search(r'供应商|制造日期|质保|实时温度|责任工程师|维修成本',q))
    return {'ir_id':str(uuid.uuid4()),'question':question,'record_ids':target_ids,'mentioned_ids':ids,'unknown_ids':unknown,'unresolved_entities':unresolved,'modes':modes,'attribute':attribute,'constraints':constraints,'scope':scope,'operation':operation,'relation':relation,'missing_slots':missing,'scope_conflict':conflicts,'unsupported_attribute':unsupported,'parser':'deterministic_schema_v1'}

def fact(record,field):
    return {'evidence_id':f"{record['dataset_id']}:{record['FmeaID']}:{field}",'subject':record['FmeaID'],'attribute':field,'value':record.get(field,''),'scope':record['ProcessStep'],'source':{'file':record['SourceFile'],'row':record['SourceRowNo']}}

def verify_bundle(ir,claims,evidence,mode='V_FULL',coverage=None):
    if mode not in MASKS:raise ValueError('Unknown verification mode')
    disabled=MASKS[mode];issues=[]
    if mode=='V_NONE':return {'status':'answered','issues':[],'checks_disabled':sorted(disabled),'missing_slots':[]}
    if ir.get('unknown_ids') or ir.get('scope_conflict') or ir.get('unsupported_attribute') or ir.get('unresolved_entities'):
        if 'entity' not in disabled:issues.append({'check':'entity','reason':'unknown_target_or_scope_conflict_or_unsupported'})
    if ir.get('missing_slots') and 'sufficiency' not in disabled:
        return {'status':'clarify','issues':[{'check':'sufficiency','reason':'missing_slots'}],'missing_slots':ir['missing_slots'],'checks_disabled':sorted(disabled)}
    if 'conflict' not in disabled:
        values=defaultdict(set)
        for e in evidence:values[(e.get('subject'),e.get('attribute'))].add(norm(e.get('value')))
        if any(len(v)>1 for v in values.values()):issues.append({'check':'conflict','reason':'contradictory_values'})
        if any(not e.get('source',{}).get('file') or not e.get('source',{}).get('row') for e in evidence):issues.append({'check':'conflict','reason':'missing_provenance'})
    if 'sufficiency' not in disabled and not claims and not (coverage or {}).get('verified_empty_result'):
        issues.append({'check':'sufficiency','reason':'no_supported_claims'})
    for claim in claims:
        subject,attribute=claim.get('subject'),claim.get('attribute')
        if 'constraint' not in disabled and ir.get('attribute') and attribute!=ir['attribute'] and not claim.get('derivation'):
            issues.append({'check':'constraint','reason':'wrong_requested_attribute'})
        if 'entity' not in disabled:
            if ir.get('record_ids') and subject not in ir['record_ids'] and not claim.get('derivation'):issues.append({'check':'entity','reason':'wrong_subject'})
            if ir.get('scope') and any(e.get('subject')==subject and e.get('scope') and e['scope']!=ir['scope'] for e in evidence):issues.append({'check':'entity','reason':'wrong_scope'})
        matches=[e for e in evidence if e.get('attribute')==attribute and ('entity' in disabled or e.get('subject')==subject)]
        derived=claim.get('derivation')
        if derived:
            inputs=[e for e in evidence if e.get('attribute')==derived['field'] and e.get('subject') in derived['record_ids']]
            nums=[number(e['value']) for e in inputs]
            if derived['op']=='count':computed=len({e['subject'] for e in inputs})
            elif derived['op']=='product':
                values={e['attribute']:number(e['value']) for e in evidence if e.get('subject')==subject and e.get('attribute') in NUMERIC}
                computed=values['S']*values['O']*values['D'] if all(values.get(k) is not None for k in ('S','O','D')) else None
            elif nums and all(v is not None for v in nums):computed=sum(nums)/len(nums) if derived['op']=='avg' else sum(nums)
            else:computed=None
            matches=[{'value':computed}] if computed is not None else []
        if 'sufficiency' not in disabled and not matches:issues.append({'check':'sufficiency','reason':'required_field_absent'})
        if 'constraint' not in disabled and matches and not any(same(e['value'],claim.get('value')) for e in matches):issues.append({'check':'constraint','reason':'claim_value_not_supported'})
        if 'constraint' not in disabled:
            for c in ir.get('constraints',[]):
                if attribute==c['attribute'] and not compare(claim.get('value'),c['operator'],c['value']):issues.append({'check':'constraint','reason':'query_condition_violated'})
    return {'status':'abstain' if issues else 'answered','issues':issues,'missing_slots':[],'checks_disabled':sorted(disabled)}

class Runtime:
    def __init__(self,dataset,method,output,disabled=()):
        if method not in METHODS:raise ValueError('Unknown method')
        self.dataset,self.method,self.output=dataset,method,Path(output)
        self.output.mkdir(parents=True,exist_ok=True)
        self.records,self.data_hash=load_records(dataset)
        self.by_id={r['FmeaID']:r for r in self.records}
        self.driver=GraphDatabase.driver('bolt://127.0.0.1:17687',auth=None)
        self.driver.verify_connectivity()
        self.disabled=set(disabled)|({method[-1]} if method in {'A_D','A_C','A_G','A_S'} else set())
        self.lock=threading.Lock()
        self.model=os.getenv('EXP_MODEL','qwen2.5:7b')
        self.embedding=os.getenv('EXP_EMBEDDING','nomic-embed-text')
        self.ollama='http://127.0.0.1:11434'
        self.index=f'exp_prereq_{dataset}'
        self.dimension=None
        with urlopen(self.ollama+'/api/tags',timeout=10) as response:tags=json.load(response).get('models',[])
        model_digests={t['name']:t.get('digest') for t in tags}
        self.config={'implementation':'prereq_runtime_v1','dataset':dataset,'method':method,'disabled_executors':sorted(self.disabled),'shared_ir':method!='A_IR','route_policy':'all' if method=='A_R' else 'fixed' if method=='A_FIXED' else 'evidence','verification':method!='A_V','neo4j_url':'bolt://127.0.0.1:17687','database':'neo4j','model':self.model,'model_digest':model_digests.get(self.model),'embedding_model':self.embedding,'embedding_digest':model_digests.get(self.embedding+':latest',model_digests.get(self.embedding)),'data_sha256':self.data_hash,'code_sha256':digest(Path(__file__).read_bytes()),'parser':'deterministic_schema_v1','formal_run_allowed':False,'limitations':['new_experimental_implementation_not_legacy_Full','embedding_not_yet_frozen','human_gold_review_pending']}
        (self.output/'effective_config.json').write_text(json.dumps(self.config,ensure_ascii=False,indent=2))
    def query(self,q,**params):
        with self.driver.session(database='neo4j') as session:return [r.data() for r in session.run(q,**params)]
    def embed(self,texts):
        body=http_json(self.ollama+'/api/embed',{'model':self.embedding,'input':texts})
        vectors=body.get('embeddings')
        if not vectors or not vectors[0]:raise RuntimeError('Real embedding model unavailable')
        return vectors
    def initialize(self):
        # Guarded, dataset-scoped upsert in the isolated instance. Never clear demo.
        rows=[dict(r,text=json.dumps(r,ensure_ascii=False)) for r in self.records]
        self.query('CREATE CONSTRAINT exp_record_key IF NOT EXISTS FOR (r:ExpRecord) REQUIRE (r.dataset_id,r.FmeaID) IS UNIQUE')
        self.query('UNWIND $rows AS row MERGE (r:ExpRecord {dataset_id:row.dataset_id,FmeaID:row.FmeaID}) SET r += row',rows=rows)
        for field,rel in RELATIONS.items():
            edges=[{'id':r['FmeaID'],'key':digest([self.dataset,field,r[field]]),'text':r[field],'row':r['SourceRowNo'],'source':r['SourceFile']} for r in self.records if r[field]]
            self.query(f'UNWIND $edges AS e MATCH(r:ExpRecord {{dataset_id:$dataset,FmeaID:e.id}}) MERGE(v:ExpValue {{key:e.key}}) SET v.text=e.text,v.attribute=$field,v.dataset_id=$dataset MERGE(r)-[rel:{rel}]->(v) SET rel.source_file=e.source,rel.source_row=e.row',edges=edges,dataset=self.dataset,field=field)
        vectors=[]
        for start in range(0,len(rows),32):vectors.extend(self.embed([r['text'] for r in rows[start:start+32]]))
        self.dimension=len(vectors[0])
        label='ExpChunk_'+self.dataset
        chunks=[{'id':r['FmeaID'],'text':r['text'],'embedding':v} for r,v in zip(rows,vectors)]
        self.query(f'UNWIND $chunks AS c MERGE(n:{label} {{record_id:c.id}}) SET n.text=c.text,n.embedding=c.embedding,n.dataset_id=$dataset',chunks=chunks,dataset=self.dataset)
        self.query(f"CREATE VECTOR INDEX {self.index} IF NOT EXISTS FOR (n:{label}) ON (n.embedding) OPTIONS {{indexConfig: {{`vector.dimensions`: {self.dimension}, `vector.similarity_function`: 'cosine'}}}}")
        self.query('CALL db.awaitIndexes(60)')
        return {'records':len(rows),'embedding_dimension':self.dimension,'embedding_model':self.embedding,'snapshot_hash':self.data_hash,'database_url':self.config['neo4j_url']}
    def event(self,trace,kind,**values):
        event={'sequence':len(trace)+1,'timestamp_ns':time.time_ns(),'event':kind,**values};trace.append(event)
        with (self.output/'request_trace.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(event,ensure_ascii=False)+'\n')
    def available(self,path,ir):
        if path in self.disabled:return False
        if path=='D':return ir['operation']=='lookup' and not ir['relation'] and len(ir['record_ids'])==1 and bool(ir['attribute'])
        if path=='C':return ir['operation']!='lookup' and ir['attribute'] in NUMERIC
        if path=='G':return bool(ir['relation']) or (bool(ir['record_ids']) and ir['attribute'] in RELATIONS)
        return True
    def execute(self,path,ir):
        started=time.perf_counter();evidence=[];claims=[];extra={};db=[]
        if path in self.disabled:return {'path':path,'status':'disabled','claims':[],'evidence':[],'elapsed_ms':0}
        selected=[r for r in self.records if (not ir['scope'] or r['ProcessStep']==ir['scope']) and (not ir['record_ids'] or r['FmeaID'] in ir['record_ids'])]
        field=ir['attribute']
        if path=='D':
            if ir['operation']!='lookup' or ir['relation'] or len(ir['record_ids'])!=1 or not field:return {'path':path,'status':'unavailable','claims':[],'evidence':[],'elapsed_ms':(time.perf_counter()-started)*1000}
            for r in selected:
                if r.get(field):evidence.append(fact(r,field));claims.append({'subject':r['FmeaID'],'attribute':field,'value':r[field]})
        elif path=='C':
            if ir['operation']=='lookup' or field not in NUMERIC:return {'path':path,'status':'unavailable','claims':[],'evidence':[],'elapsed_ms':(time.perf_counter()-started)*1000}
            base=selected
            evidence=[fact(r,k) for r in base for k in sorted({field}|{c['attribute'] for c in ir['constraints']}) if r.get(k)]
            filtered=[r for r in base if all(compare(r.get(c['attribute']),c['operator'],c['value']) for c in ir['constraints'])]
            nums=[number(r.get(field)) for r in filtered]
            if ir['operation']=='product':
                evidence=[fact(r,k) for r in filtered for k in ('S','O','D') if r.get(k)]
                for r in filtered:
                    vals=[number(r.get(k)) for k in ('S','O','D')]
                    if all(v is not None for v in vals):claims.append({'subject':r['FmeaID'],'attribute':'RPN','value':math.prod(vals),'derivation':{'op':'product','field':'RPN','record_ids':[r['FmeaID']]}})
            elif ir['operation'] in {'avg','sum','count'} and (filtered or ir['operation']=='count'):
                value=len(filtered) if ir['operation']=='count' else sum(nums)/len(nums) if ir['operation']=='avg' and all(n is not None for n in nums) else sum(nums) if all(n is not None for n in nums) else None
                if value is not None:claims=[{'subject':self.dataset,'attribute':ir['operation']+'_'+field,'value':value,'derivation':{'op':ir['operation'],'field':field,'record_ids':[r['FmeaID'] for r in filtered]}}]
            else:
                if ir['operation'] in {'max','min'} and filtered:
                    extrema=(max if ir['operation']=='max' else min)(n for n in nums if n is not None)
                    filtered=[r for r in filtered if same(r[field],extrema)]
                if ir['operation']=='sort':filtered=sorted(filtered,key=lambda r:number(r.get(field)) or 0,reverse=True)
                for r in filtered:claims.append({'subject':r['FmeaID'],'attribute':field,'value':r[field]})
            extra={'verified_empty_result':bool(base) and not filtered and ir['operation']=='filter','scanned_records':len(base),'selected_records':[r['FmeaID'] for r in filtered]}
        elif path=='G':
            relation=ir.get('relation')
            if relation and relation['contains']:
                query='MATCH (r:ExpRecord)-[edge]->(v:ExpValue) WHERE r.dataset_id=$dataset AND v.attribute=$field AND toLower(v.text) CONTAINS toLower($term) RETURN r, type(edge) AS relation, v.text AS target, edge.source_file AS source_file, edge.source_row AS source_row'
                rows=self.query(query,dataset=self.dataset,field=relation['start_field'],term=relation['contains'])
            elif ir['record_ids'] and field in RELATIONS:
                query=f'MATCH (r:ExpRecord)-[edge:{RELATIONS[field]}]->(v:ExpValue) WHERE r.dataset_id=$dataset AND r.FmeaID IN $ids RETURN r, type(edge) AS relation, v.text AS target, edge.source_file AS source_file, edge.source_row AS source_row'
                rows=self.query(query,dataset=self.dataset,ids=ir['record_ids'])
            else:return {'path':path,'status':'unavailable','claims':[],'evidence':[],'elapsed_ms':(time.perf_counter()-started)*1000}
            db.append({'query':query,'params':{'dataset':self.dataset,'ids':ir['record_ids'],'field':relation['start_field'] if relation else field,'term':relation['contains'] if relation else ''}})
            for row in rows:
                r=row['r']
                if ir['scope'] and r['ProcessStep']!=ir['scope']:continue
                target=field or 'FailureMode'
                if r.get(target):evidence.append(fact(r,target));claims.append({'subject':r['FmeaID'],'attribute':target,'value':r[target]})
                extra.setdefault('edges',[]).append({'subject':r['FmeaID'],'relation':row['relation'],'target':row['target'],'source':{'file':row['source_file'],'row':row['source_row']}})
        elif path=='S':
            vector=self.embed([ir['question']])[0]
            query='CALL db.index.vector.queryNodes($index, $k, $embedding) YIELD node, score RETURN node.record_id AS record_id,score,node.text AS text'
            rows=self.query(query,index=self.index,k=3,embedding=vector)
            db.append({'query':query,'params':{'index':self.index,'k':3,'embedding_dimension':len(vector)}})
            extra['retrieval_candidates']=[{'record_id':row['record_id'],'score':row['score']} for row in rows]
            if rows and field:
                r=self.by_id[rows[0]['record_id']]
                if r.get(field):evidence.append(fact(r,field));claims.append({'subject':r['FmeaID'],'attribute':field,'value':r[field]})
        else:raise ValueError('Unknown executor')
        return {'path':path,'ir_id':ir['ir_id'],'status':'ok' if claims or extra.get('verified_empty_result') else 'no_evidence','claims':claims,'evidence':evidence,'coverage':extra,'database_trace':db,'elapsed_ms':(time.perf_counter()-started)*1000}
    def answer(self,question):
        with self.lock:
            started=time.perf_counter();trace=[];rid=str(uuid.uuid4())
            ir=parse_ir(question,self.records)
            self.event(trace,'ir_built',request_id=rid,ir=ir,shared=self.method!='A_IR')
            paths=['D','C','G','S']
            if self.method not in {'A_R','A_FIXED'}:paths=[p for p in paths if self.available(p,ir)]
            self.event(trace,'routing_decision',request_id=rid,policy=self.config['route_policy'],candidates=paths,ir_id=ir['ir_id'])
            results=[]
            for path in paths:
                executor_ir=ir if self.method!='A_IR' else parse_ir(question,self.records)
                if self.method=='A_IR':self.event(trace,'executor_ir_built',request_id=rid,path=path,ir=executor_ir)
                self.event(trace,'executor_started',request_id=rid,path=path,ir_id=executor_ir['ir_id'])
                try:result=self.execute(path,executor_ir)
                except Exception as exc:
                    self.event(trace,'executor_failed',request_id=rid,path=path,error=str(exc));raise
                results.append(result)
                self.event(trace,'executor_finished',request_id=rid,**result)
                if self.method!='A_R' and result['status']=='ok':break
            # Fixed merge: first successful executor; retain all raw packages.
            chosen=next((r for r in results if r['status']=='ok'),{'path':'none','claims':[],'evidence':[],'coverage':{}})
            self.event(trace,'candidate_formed',request_id=rid,path=chosen['path'],claims=chosen['claims'],evidence=chosen['evidence'])
            verification_ir=ir if self.method!='A_IR' else parse_ir(question,self.records)
            verdict=verify_bundle(verification_ir,chosen['claims'],chosen['evidence'],'V_NONE' if self.method=='A_V' else 'V_FULL',chosen.get('coverage'))
            if self.method=='A_V' and not chosen['claims'] and not chosen.get('coverage',{}).get('verified_empty_result'):
                verdict={'status':'abstain','issues':[],'reason':'no_executor_candidate','missing_slots':[],'verification_bypassed':True}
            self.event(trace,'verification_finished',request_id=rid,verdict=verdict)
            if verdict['status']=='answered':
                answer='；'.join(f"{c['subject']}的{c['attribute']}为{c['value']}" for c in chosen['claims']) or ('没有满足条件的记录。' if chosen.get('coverage',{}).get('verified_empty_result') else '未取得可用候选答案。')
            elif verdict['status']=='clarify':answer='请补充：'+ '、'.join(verdict['missing_slots'])+'。'
            else:answer='当前证据不足或与问题要求不一致，无法可靠回答。'
            payload={'request_id':rid,'question':question,'query_ir_pre_execution':ir if self.method!='A_IR' else None,'executor_packages':results,'selected_path':chosen['path'],'candidate_claims':chosen['claims'],'evidence':chosen['evidence'],'adjudication':verdict,'answer':answer,'route':chosen['path'],'elapsed_ms':(time.perf_counter()-started)*1000,'trace':trace,'implementation':'prereq_runtime_v1','formal_result':False}
            with (self.output/'predictions.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(payload,ensure_ascii=False)+'\n')
            return payload

def make_app(runtime):
    app=Flask(__name__)
    @app.get('/api/v2/effective-config')
    def config():return jsonify(runtime.config)
    @app.get('/api/v2/health')
    def health():runtime.driver.verify_connectivity();return jsonify({'ok':True,'method':runtime.method,'dataset':runtime.dataset})
    @app.post('/api/v2/question-answer')
    def answer():
        body=request.get_json(force=True)
        if set(body)-{'question','qid'} or not isinstance(body.get('question'),str):return jsonify({'error':'only public question and optional qid allowed'}),400
        return jsonify(runtime.answer(body['question']))
    @app.post('/api/v2/verify')
    def verify():
        body=request.get_json(force=True)
        if set(body)&FORBIDDEN:return jsonify({'error':'evaluator labels forbidden'}),400
        allowed={'question','query_ir','candidate_claims','evidence','mode','coverage'}
        if set(body)-allowed:return jsonify({'error':'unknown fields'}),400
        ir=body.get('query_ir') or parse_ir(body['question'],runtime.records)
        started=time.perf_counter();mode=body.get('mode','V_FULL')
        if mode=='LLM_Verifier':
            payload={'question':body.get('question',ir.get('question','')),'query_ir':ir,'candidate_claims':body.get('candidate_claims',[]),'evidence':body.get('evidence',[])}
            result=http_json(runtime.ollama+'/api/chat',{'model':runtime.model,'stream':False,'format':'json','options':{'temperature':0,'num_predict':512},'messages':[{'role':'system','content':'核查问题、候选声明与证据。仅输出JSON：status为answered、clarify或abstain，并给出issues和missing_slots。不得使用外部知识。'},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}]})
            verdict=json.loads(result['message']['content'])
            if verdict.get('status') not in {'answered','clarify','abstain'}:raise ValueError('Invalid LLM verifier status')
            verdict['usage']={k:result.get(k) for k in ['prompt_eval_count','eval_count','total_duration']}
        else:verdict=verify_bundle(ir,body.get('candidate_claims',[]),body.get('evidence',[]),mode,body.get('coverage'))
        output={'mode':mode,'verdict':verdict,'input_sha256':digest(body),'elapsed_ms':(time.perf_counter()-started)*1000}
        with runtime.lock:
            with (runtime.output/'verification_api.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'input':body,'output':output},ensure_ascii=False)+'\n')
        return jsonify(output)
    @app.errorhandler(Exception)
    def error(exc):return jsonify({'error':str(exc),'status':'error'}),500
    return app

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['wind','battery'],required=True);p.add_argument('--method',choices=sorted(METHODS),default='Full');p.add_argument('--output',required=True);p.add_argument('--port',type=int,default=18082);p.add_argument('--initialize',action='store_true');p.add_argument('--disable',action='append',choices=list('DCGS'),default=[])
    a=p.parse_args();runtime=Runtime(a.dataset,a.method,a.output,a.disable)
    if a.initialize:print(json.dumps(runtime.initialize(),ensure_ascii=False));return
    make_app(runtime).run(host='127.0.0.1',port=a.port,threaded=False)

if __name__=='__main__':main()
