"""Regenerate descriptive summaries from raw CSV or gzipped CSV; standard library only."""
import csv, gzip, math, sys
from collections import defaultdict
from pathlib import Path

def summarize(rows, keys, metrics, output):
    groups=defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    with open(output,'w',newline='') as f:
        writer=csv.writer(f); writer.writerow(keys+metrics)
        for key,rs in sorted(groups.items()):
            means=[]
            for m in metrics:
                v=[float(r[m]) for r in rs if math.isfinite(float(r[m]))]
                means.append(format(sum(v)/len(v),'.8g') if v else '')
            writer.writerow(list(key)+means)

def main(path):
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rt',newline='') as f:
        rows=list(csv.DictReader(f))
    root=Path(__file__).resolve().parent
    train=[r for r in rows if r['posterior']=='map' and r['split']=='iid']
    summarize(train,['optimizer'],['train_objective','train_products','hessian_ritz_min','hessian_ritz_max','fisher_ritz_min','fisher_ritz_max','nll','brier'],root/'summary_training.csv')
    # Both splits have 32 queries; averaging their errors is appropriate and total product count repeats equally.
    summarize(rows,['posterior'],['inference_products_total','variance_rel_error','certificate_met'],root/'summary_inference.csv')
    summarize(rows,['posterior','split'],['nll','brier','accuracy','ece'],root/'summary_prediction.csv')
    print('rows',len(rows),'trained models',len(train))

if __name__=='__main__': main(sys.argv[1] if len(sys.argv)>1 else 'results.csv.gz')
