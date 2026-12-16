from pathlib import Path
import json,csv,math,statistics,hashlib
from score_experiment3 import score_one
from evaluation_support import paired_bootstrap,strict_canonical_support,summarize
root=Path(__file__).resolve().parents[1]
def records(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]
def table(name):
    with (root/'results'/name).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))
def check(condition,where):
    if not condition: raise ValueError(str(where))
def compare(a,b,where):
    if isinstance(a,str): check(a==b,where)
    else: check(math.isclose(a,float(b),abs_tol=1e-9,rel_tol=1e-10),(where,a,b))
def index(rows,cols,n):
    out={tuple(str(x[k]) for k in cols.split()):x for x in rows}
    check(len(out)==len(rows)==n,cols)
    return out

def main():
    ref=index(table('per_question.csv'),'method_key domain round qid',3000)
    rounds=index(table('per_round.csv'),'method_key domain round',30)
    full=index(table('main_comparison.csv'),'Domain Method',10)
    ci=index(table('paired_confidence_intervals.csv'),'domain comparison metric',24)
    columns={'accuracy':'Accuracy','evidence_recall':'Evidence recall','answer_faithfulness':'Answer fidelity','misanswer_rate':'Misanswer rate','mean_latency_ms':'Mean response time'}
    for d,label in [('battery','Battery DFMEA'),('wind','Floating wind FMEA')]:
        path=root/'data'/d
        q=index(records(path/'questions.jsonl'),'qid',100)
        g=index(records(path/'gold.jsonl'),'qid',100)
        check(q.keys()==g.keys(),d)
        grouped={}
        for method in ['EviRoute','LightRAG','HippoRAG','T-RAG','B5']:
            data={k:[] for k in q}
            sums=[]
            for r in ['1','2','3']:
                pred=index(records(root/'predictions'/method/d/('round_'+r+'.jsonl')),'qid',100)
                check(q.keys()==pred.keys(),(d,method,r))
                rows=[]
                for k,v in pred.items():
                    key=(method,d,r,*k)
                    row=score_one(v,g[k])
                    row.update(strict_canonical_support(v,row['predicted_status']))
                    row['latency_ms']=v['latency_ms']
                    for field,value in row.items():compare(value,ref[key][field],(key,field))
                    rows.append(row)
                    data[k].append(row)
                summed=summarize(rows)
                expected=rounds[method,d,r]
                for field,value in summed.items(): compare(value,expected[field],(d,method,r,field))
                sums.append(summed)
            name=expected['method']
            grouped[name]=data
            for field,col in columns.items():
                values=[s[field] for s in sums]
                compare(statistics.mean(values),full[label,name][col],(name,col))
                compare(statistics.stdev(values),full[label,name][col+'_sd'],(name,col))
            print(d,name,'accuracy',round(statistics.mean(x['accuracy'] for x in sums),5))
        for name in grouped:
            if name=='EviRoute':continue
            for metric,field in [('accuracy','correct'),('evidence_recall','evidence_recall'),('answer_faithfulness','answer_faithfulness')]:
                def by_id(n):return {k[0]:[x[field] for x in v] for k,v in grouped[n].items()}
                actual=paired_bootstrap(by_id('EviRoute'),by_id(name))
                expected=ci[d,'EviRoute - '+name,metric]
                for k,v in actual.items():compare(v,expected[k],(d,name,metric,k))
    print('PASS: 3000 predictions, 30 rounds, 10 aggregate rows, 24 paired intervals')
if __name__=='__main__':main()
