"""Read-only check of paper results. Run from any directory with Python >=3.10."""
from pathlib import Path
import csv,math,statistics as stats
from collections import defaultdict
root=Path(__file__).resolve().parent
def read(name):
    with (root/name).open(encoding='utf8',newline='') as fp:
        yield from csv.DictReader(fp)
if not __debug__:
    raise SystemExit("Run this check without -O so that assertions are enabled.")
data=list(read('results/controller/test/summary.csv'))
assert len(data)==26880
contrasts=list(read('results/analysis/comparisons.csv'))
assert len(contrasts)==4 and {(r['schedule'],r['baseline']) for r in contrasts}=={
    (schedule,lag) for schedule in ('blocked','interleaved') for lag in ('lag1','lag4')
}
for query in contrasts:
    order=defaultdict(list)
    for row in data:
        if row['schedule']!=query['schedule']:continue
        if row['method'] in ('scan',query['baseline']):
            order[row['order']].append(float(row['local_gap'])*(1 if row['method']=='scan' else -1))
    assert len(order)==24 and all(len(x)==80 for x in order.values())
    x=[math.fsum(o)/40 for o in order.values()]
    m=stats.mean(x)
    h=stats.stdev(x)*float(query['t_critical'])/math.sqrt(len(x))
    for k,y in [('mean',m),('lo',m-h),('hi',m+h)]:
        assert abs(y-float(query[k]))<1e-10
    print('S2',query['schedule'],query['baseline'],f'{m*100:+.3f} [{(m-h)*100:.3f}, {(m+h)*100:.3f}] pp')
for label,name,L,expected in [('Grayscale','mechanism_raw',14,2.310),('resnet20','transfer_raw',18,.289),('mobile','transfer_raw',18,.435)]:
    order=defaultdict(list)
    for r in read('results/extended/'+name+'.csv'):
        if label=='Grayscale':
            if r['layout']!='free' or r['dataset']=='rgb' or r['method']!='scan':continue
        elif r['model']!=label: continue
        if int(r['L']) in (1,L):
            order[r['order']].append(float(r['wrong'])*(1 if int(r['L'])==L else -1))
    assert len(order)==12 and all(len(o)==(80 if L==14 else 8) for o in order.values())
    w=200*stats.mean(stats.mean(o) for o in order.values())
    assert round(w,3)==expected
    print('Table 3',label,f'{w:+.3f} extra errors per 100 arrivals')
print('Checks passed.')
