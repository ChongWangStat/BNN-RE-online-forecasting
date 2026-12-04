"""Full-predictor group precision profile. Writes only aggregate results."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from prep_real import load, RESPONSE, EVENT_FIELDS
p=argparse.ArgumentParser()
p.add_argument('workbook'); p.add_argument('private_npz',type=Path); p.add_argument('aggregate_dir',type=Path)
args=p.parse_args()
tr,blocks,info=load(args.workbook)
test=pd.concat(blocks[1:]); n=len(test)
a=np.load(args.private_npz)
series={}
for method in ('BNN','BNN-RE','BNN-RE-T','LMM-RE','BNN-RE frozen'):
    z=np.concatenate([a[f'{method}|cons|{k}'] if method!='BNN-RE frozen' else a[f'BNN-RE|frozen|{k}'] for k in range(2,6)],axis=2)
    assert z.shape==(50,4,n) and np.allclose(z[:,3],test[RESPONSE].to_numpy())
    series[method]=dict(w=(z[:,1]-z[:,0]).mean(0),c=((z[:,0]<z[:,3])&(z[:,3]<z[:,1])).mean(0))
ww=series['BNN-RE']['w']; cc=series['BNN-RE']['c']
history=test.SowSource.map(tr.SowSource.value_counts()).to_numpy()
ev=(1-np.prod([test[f'{v}_no'].to_numpy(float) for v in EVENT_FIELDS],axis=0)).astype(bool)
res={'field_reps':50,'n_groups':n,'n_sources':test.SowSource.nunique()}
res['field_precision_profile']={'width_quantiles':np.quantile(ww,[0,.1,.25,.5,.75,.9,1]).tolist(),'width_tertiles':[dict(n=len(i),mean_width=float(ww[i].mean()),coverage=float(cc[i].mean()),median_training_groups=float(np.median(history[i]))) for i in np.array_split(np.argsort(ww),3)],'spearman_history_width':float(pd.Series(history).corr(pd.Series(ww),method='spearman')),'nursery_event_summary':[dict(event=bool(e),n=int((ev==e).sum()),mean_width=float(ww[ev==e].mean()),coverage=float(cc[ev==e].mean())) for e in [False,True]]}
# Exploratory example corresponding to the reviewer's question: recorded placement
# statuses, not a complete history of prior-phase health events. Historical threshold
# is the median of the source-specific mean log mortalities in training only.
hist=tr.groupby('SowSource')[RESPONSE].mean()
historical=test.SowSource.map(hist).to_numpy()
favorable=(test['PRRSatPlacement_Negative'].to_numpy()==1)&(test['MYCOatPlacement_Negative'].to_numpy()==1)&(historical<=hist.median())
res['field_precision_profile']['favorable_source_example']={'training_source_median_log_mortality':float(hist.median()),'training_source_median_geometric_mortality':float(np.exp(hist.median())),'groups':[dict(favorable=bool(k),n=int((favorable==k).sum()),mean_width=float(ww[favorable==k].mean()),coverage=float(cc[favorable==k].mean())) for k in [True,False]]}
res['field_group_gain']={}
for baseline in ('BNN','LMM-RE'):
    d=series[baseline]['w']-ww;g=100*(1-np.exp(-d));bins=np.array_split(np.argsort(d),3)
    res['field_group_gain'][baseline]={'quantiles':np.quantile(g,[0,.25,.5,.75,1]).tolist(),'tertiles':[dict(n=len(i),gain=float(g[i].mean()),cover_BNNRE=float(cc[i].mean()),cover_baseline=float(series[baseline]['c'][i].mean())) for i in bins]}
args.aggregate_dir.mkdir(parents=True,exist_ok=True)
(args.aggregate_dir/'field_group_precision_50.json').write_text(json.dumps(res,indent=2,default=float))
print(json.dumps(res,indent=2,default=float))
