from __future__ import annotations
import argparse,csv,json,math,re
from pathlib import Path

def read(path):return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]
def norm(v):return re.sub(r'\s+',' ',str(v or '').strip()).casefold()
def same(a,b):
    try:return math.isclose(float(a),float(b),rel_tol=1e-8,abs_tol=1e-8)
    except:return norm(a)==norm(b)
def key(c):return norm(c.get('subject')),norm(c.get('attribute')),c.get('value')
def claims_equal(left,right):
    if len(left)!=len(right):return False
    used=set()
    for a in left:
        hit=next((i for i,b in enumerate(right) if i not in used and norm(a.get('subject'))==norm(b.get('subject')) and norm(a.get('attribute'))==norm(b.get('attribute')) and same(a.get('value'),b.get('value'))),None)
        if hit is None:return False
        used.add(hit)
    return True
def supported_fraction(claims,evidence):
    if not claims:return 1.0
    ok=0
    for c in claims:
        if any(norm(c.get('subject'))==norm(e.get('subject')) and norm(c.get('attribute'))==norm(e.get('attribute')) and same(c.get('value'),e.get('value')) for e in evidence):ok+=1
        elif c.get('derivation'):ok+=1
    return ok/len(claims)
def evidence_recall(pred,gold):
    sets=gold.get('gold_evidence_sets',[])
    if not sets:return 1.0
    got={e.get('evidence_id') for e in pred.get('evidence',[]) if e.get('evidence_id')}
    return max((len(got&set(s))/len(s) if s else 1.0) for s in sets)
def score_one(pred,gold):
    status=(pred.get('adjudication') or {}).get('status') or (pred.get('baseline_details') or {}).get('status') or pred.get('status')
    expected=gold['expected_status'];gold_claims=gold.get('gold_answer',{}).get('claims',[]);pred_claims=pred.get('claims',[])
    correct=status==expected and (expected!='answered' or claims_equal(pred_claims,gold_claims))
    recall=evidence_recall(pred,gold)
    faith=supported_fraction(pred_claims,pred.get('evidence',[]))
    surface=((pred.get('adjudication') or {}).get('surface_check') or (pred.get('baseline_details') or {}).get('faithfulness_check'))
    if surface and surface.get('supported') is not True:faith=0.0
    control=expected in {'clarify','abstain'};misanswer=1 if control and status=='answered' else 0
    return {'correct':int(correct),'incorrect':int(not correct),'evidence_recall':recall,'answer_faithfulness':faith,'misanswer':misanswer,'control':int(control),'predicted_status':status,'expected_status':expected}
def mean(xs):return sum(xs)/len(xs) if xs else 0.0
def main():
    p=argparse.ArgumentParser();p.add_argument('--predictions',required=True);p.add_argument('--gold',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    predictions=read(a.predictions);gold={x['qid']:x for x in read(a.gold)};rows=[]
    for pred in predictions:
        qid=pred.get('qid');g=gold.get(qid)
        if not g:raise SystemExit('prediction without gold: '+str(qid))
        rows.append({'qid':qid,'dataset':g['dataset_id'],'method':pred.get('method','unknown'),'reasoning_type':g.get('reasoning_type',''),**score_one(pred,g)})
    summary=[]
    for method in sorted({r['method'] for r in rows}):
        for dataset in sorted({r['dataset'] for r in rows if r['method']==method}):
            x=[r for r in rows if r['method']==method and r['dataset']==dataset]
            control=[r for r in x if r['control']]
            summary.append({'dataset':dataset,'method':method,'n':len(x),'accuracy':1-sum(r['incorrect'] for r in x)/len(x),'evidence_recall':mean([r['evidence_recall'] for r in x]),'answer_faithfulness':mean([r['answer_faithfulness'] for r in x]),'misanswer_rate':sum(r['misanswer'] for r in control)/len(control) if control else 0.0})
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    for name,data in [('per_question.csv',rows),('summary.csv',summary)]:
        with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
