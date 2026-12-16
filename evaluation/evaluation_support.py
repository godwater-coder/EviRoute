"""Independent statistical aggregation and source-only supplemental checks."""
import math,random,statistics
METRICS=['accuracy','evidence_recall','answer_faithfulness','misanswer_rate','mean_latency_ms']
def mean(values):return statistics.mean(values) if values else 0.0
def percentile(ordered,q):
 if not ordered:return 0.0
 place=(len(ordered)-1)*q;lo=int(place);hi=min(lo+1,len(ordered)-1)
 return ordered[lo]+(ordered[hi]-ordered[lo])*(place-lo)
def paired_bootstrap(left,right,repetitions=2000,seed=20261127):
 if set(left)!=set(right) or not left:raise ValueError('Paired qid sets differ or are empty')
 qids=sorted(left);diff=[mean(left[q])-mean(right[q]) for q in qids]
 rng=random.Random(seed);n=len(diff)
 samples=sorted(sum(diff[rng.randrange(n)] for _ in range(n))/n for _ in range(repetitions))
 return {'difference':mean(diff),'ci95_low':percentile(samples,0.025),'ci95_high':percentile(samples,0.975),'pairs':n,'bootstrap_repetitions':repetitions,'bootstrap_seed':seed}
def same(a,b):
 try:return math.isclose(float(a),float(b),rel_tol=1e-8,abs_tol=1e-8)
 except (TypeError,ValueError):return str(a).strip().casefold()==str(b).strip().casefold()
def strict_derivation_supported(claim,evidence):
 derivation=claim.get('derivation') or {};op=derivation.get('op');field=derivation.get('field');ids=derivation.get('record_ids')
 if not isinstance(ids,list) or not ids or len(set(ids))!=len(ids):return False
 bykey={(e.get('subject'),e.get('attribute')):e.get('value') for e in evidence}
 try:
  if op=='product':
   if len(ids)!=1 or any((ids[0],k) not in bykey for k in ['S','O','D']):return False
   computed=math.prod(float(bykey[(ids[0],k)]) for k in ['S','O','D'])
  else:
   if any((rid,field) not in bykey for rid in ids):return False
   if op=='count':computed=len(ids)
   else:
    values=[float(bykey[(rid,field)]) for rid in ids]
    if not all(math.isfinite(v) for v in values):return False
    if op=='sum':computed=sum(values)
    elif op=='avg':computed=mean(values)
    elif op=='min':computed=min(values)
    elif op=='max':computed=max(values)
    else:return False
  return same(computed,claim.get('value'))
 except (TypeError,ValueError,OverflowError):return False
def strict_canonical_support(pred,status):
 # This supplement assesses asserted structured claims, not full-text semantic entailment.
 claims=pred.get('claims',[]) if status=='answered' else []
 evidence=pred.get('evidence',[]);supported=0;unverified_derivations=0
 for claim in claims:
  direct=any(str(claim.get('subject')).casefold()==str(e.get('subject')).casefold() and str(claim.get('attribute')).casefold()==str(e.get('attribute')).casefold() and same(claim.get('value'),e.get('value')) for e in evidence)
  derivation_ok=bool(claim.get('derivation')) and strict_derivation_supported(claim,evidence)
  supported+=int(direct or derivation_ok)
  if claim.get('derivation') and not derivation_ok:unverified_derivations+=1
 return {'strict_canonical_support':supported/len(claims) if claims else 1.0,'asserted_structured_claims':len(claims),'supported_structured_claims':supported,'unverified_derivations':unverified_derivations}
def summarize(rows):
 controls=[r for r in rows if r['control']]
 return {'n':len(rows),'accuracy':1-mean([r['incorrect'] for r in rows]),'evidence_recall':mean([r['evidence_recall'] for r in rows]),'answer_faithfulness':mean([r['answer_faithfulness'] for r in rows]),'misanswer_rate':sum(r['misanswer'] for r in controls)/len(controls) if controls else 0.0,'control_questions':len(controls),'mean_latency_ms':mean([r['latency_ms'] for r in rows]),'strict_canonical_support':mean([r['strict_canonical_support'] for r in rows])}
