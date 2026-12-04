"""Aggregate predictor-ablation sensitivity; requires authorized workbook and private prediction NPZs.
No individual predictions or source identifiers are written. Run from repository root:
python summarize_predictor_sensitivity.py WORKBOOK PRIVATE_ROOT AGGREGATE_DIR [seed=567]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from prep_real import load, RESPONSE
from conformal import calibrate_sequence

xlsx, private, out = sys.argv[1:4]
seed = int(sys.argv[4]) if len(sys.argv)>4 else 567
private, out = Path(private), Path(out)
out.mkdir(parents=True, exist_ok=True)
tr, blocks, info = load(xlsx)
assert len(tr)==2295 and [len(b) for b in blocks]==[52,56,55,55,36]
sets = ['full','no_events_week']
methods = ['BNN','BNN-RE','BNN-RE-T','BNN-RE-C','LMM-RE','BNN-RE frozen']
all_results = {}
rows=[]

def calibrated_arr(arr, q):
    z=arr.copy()
    center=(z[:,0]+z[:,1])/2
    half=(z[:,1]-z[:,0])/2
    z[:,0],z[:,1]=center-q[:,None]*half,center+q[:,None]*half
    return z

for subset in sets:
    f=private/subset/f'field_{seed}.npz'
    a=np.load(f)
    R=a['BNN-RE|initial|1'].shape[0]
    assert R==50
    needed=['BNN','BNN-RE','BNN-RE-T','LMM-RE']
    assert all(f'{m}|cons|5' in a for m in needed)
    reseq=[a['BNN-RE|initial|1']]+[a[f'BNN-RE|cons|{k}'] for k in range(2,6)]
    calq=np.array([[v['q'] for v in calibrate_sequence([b[r] for b in reseq],alpha=.04)] for r in range(R)])
    for m in methods:
        orig='BNN-RE' if m in ['BNN-RE-T','BNN-RE-C','BNN-RE frozen'] else m
        seq=[a[f'{orig}|initial|1']]
        for k in range(2,6):
            if m=='BNN-RE-C':z=calibrated_arr(reseq[k-1],calq[:,k-1]);seq.append(z)
            elif m=='BNN-RE frozen':seq.append(a[f'BNN-RE|frozen|{k}'])
            else:seq.append(a[f'{m}|cons|{k}'])
        for k,z in enumerate(seq):
            assert z.shape==(R,4,len(blocks[k])) and np.allclose(z[:,3,:],blocks[k][RESPONSE].to_numpy())
            assert np.isfinite(z).all() and np.all(z[:,1,:]>z[:,0,:])
        width=np.concatenate([z[:,1]-z[:,0] for z in seq],axis=1)
        covered=np.concatenate([(z[:,0]<z[:,3])&(z[:,3]<z[:,1]) for z in seq],axis=1)
        mse=np.concatenate([(z[:,2]-z[:,3])**2 for z in seq],axis=1)
        for k,z in enumerate(seq):
            w=z[:,1]-z[:,0];c=(z[:,0]<z[:,3])&(z[:,3]<z[:,1]);e=(z[:,2]-z[:,3])**2
            rows.append(dict(predictor_set=subset,method=m,block=k+1,n=z.shape[2],fits=R,width=w.mean(),coverage=c.mean(),rmse=np.sqrt(e.mean()),width_mcse=w.mean(1).std(ddof=1)/np.sqrt(R),coverage_mcse=c.mean(1).std(ddof=1)/np.sqrt(R)))
        all_results[(subset,m)]={'width':width,'coverage':covered,'mse':mse}

pd.DataFrame(rows).to_csv(out/'predictor_sensitivity_by_block.csv',index=False)
summary=[];pairs=[];model_pairs=[]
for period,start in [('all_254',0),('updated_202',len(blocks[0]))]:
    sources=np.array(pd.concat(blocks).SowSource)[start:]
    unique,idx=np.unique(sources,return_inverse=True)
    rng=np.random.default_rng(2026)
    weights=rng.multinomial(len(unique),np.repeat(1/len(unique),len(unique)),size=5000)[:,idx]
    den=weights.sum(axis=1)
    assert np.all(den>0)
    def boot(v):
        return np.quantile(weights@v/den,[.025,.975])
    for subset in sets:
        for m in methods:
            z=all_results[(subset,m)];w=z['width'][:,start:].mean(0);c=z['coverage'][:,start:].mean(0);mse=z['mse'][:,start:].mean(0)
            wl,wu=boot(w);cl,cu=boot(c)
            summary.append(dict(period=period,predictor_set=subset,method=m,n=len(w),sources=len(unique),fits=R,width=w.mean(),width_lower=wl,width_upper=wu,coverage=c.mean(),coverage_lower=cl,coverage_upper=cu,rmse=np.sqrt(mse.mean()),width_mcse=z['width'][:,start:].mean(1).std(ddof=1)/np.sqrt(R),coverage_mcse=z['coverage'][:,start:].mean(1).std(ddof=1)/np.sqrt(R)))
            if subset=='full':continue
            base=all_results[('full',m)];dw=w-base['width'][:,start:].mean(0);dc=c-base['coverage'][:,start:].mean(0)
            wl,wu=boot(dw);cl,cu=boot(dc)
            pairs.append(dict(period=period,predictor_set=subset,method=m,width_difference=dw.mean(),width_diff_lower=wl,width_diff_upper=wu,coverage_difference=dc.mean(),coverage_diff_lower=cl,coverage_diff_upper=cu,ratio_change_pct=100*np.expm1(dw.mean())))
        for m,b in [('BNN-RE','BNN-RE frozen'),('BNN-RE-T','BNN-RE'),('BNN-RE-T','BNN-RE frozen'),('BNN-RE','BNN'),('BNN-RE','LMM-RE')]:
            z=all_results[(subset,m)];base=all_results[(subset,b)]
            dw=z['width'][:,start:].mean(0)-base['width'][:,start:].mean(0);dc=z['coverage'][:,start:].mean(0)-base['coverage'][:,start:].mean(0)
            wl,wu=boot(dw);cl,cu=boot(dc)
            model_pairs.append(dict(period=period,predictor_set=subset,method=m,comparator=b,width_difference=dw.mean(),width_diff_lower=wl,width_diff_upper=wu,coverage_difference=dc.mean(),coverage_diff_lower=cl,coverage_diff_upper=cu))
pd.DataFrame(summary).to_csv(out/'predictor_sensitivity_summary.csv',index=False)
pd.DataFrame(pairs).to_csv(out/'predictor_sensitivity_vs_full.csv',index=False)
pd.DataFrame(model_pairs).to_csv(out/'predictor_sensitivity_model_comparisons.csv',index=False)
print(pd.DataFrame(summary).query("period=='updated_202'")[['predictor_set','method','width','coverage','rmse']].round(4).to_string(index=False))
print(pd.DataFrame(pairs).query("period=='updated_202' and method in ['BNN-RE','BNN-RE-T']").round(4).to_string(index=False))
