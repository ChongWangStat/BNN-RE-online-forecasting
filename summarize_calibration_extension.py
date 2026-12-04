"""Combine the first independent batch with completed disjoint calibration batches.
Usage: python summarize_calibration_extension.py PRIVATE_BATCH_ROOT OUTPUT_DIR
Each extension folder is cal_{form}_{start}, containing perobs_{form}.npz.
Only complete balanced 20-replicate batches enter the summary; the output
contains simulation replicate-level coverage/width, not individual records.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from conformal import calibrate_sequence
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'revision_results'/'fresh_sim_replicates.csv'
FORMS=('linear','nonlinear','nn')
SCHEDULES=('cons','cumu')
BATCH=20

def summarize(work, out, base=BASE):
    d=pd.read_csv(base)[['form','schedule','rep','update','cal_c','cal_w']].copy()
    d['data_seed']=d.rep+1040
    rows=[]; done=[]
    for start in range(BATCH,100,BATCH):
        files=[work/f'cal_{form}_{start}'/f'perobs_{form}.npz' for form in FORMS]
        if not all(f.is_file() for f in files): break
        for form,file in zip(FORMS,files):
            with np.load(file,allow_pickle=False) as z:
                initial=z['BNN-RE|initial|1']
                assert initial.shape==(BATCH,4,60), (file,initial.shape)
                for sched in SCHEDULES:
                    blocks=[initial]+[z[f'BNN-RE(a)|{sched}|{k}'] for k in range(2,6)]
                    assert all(x.shape==(BATCH,4,60) for x in blocks)
                    for rep in range(BATCH):
                        calibrated=calibrate_sequence([a[rep] for a in blocks],alpha=.04)
                        for update,result in enumerate(calibrated[1:],1):
                            rows.append((form,sched,start+rep,update,result['cover'],result['width'],1040+start+rep))
        done.append(start)
    if rows: d=pd.concat([d,pd.DataFrame(rows,columns=d.columns)],ignore_index=True)
    assert not d.duplicated(['form','schedule','rep','update']).any()
    n=BATCH*(len(done)+1)
    assert len(d)==len(FORMS)*len(SCHEDULES)*4*n
    assert set(d.data_seed)==set(range(1040,1040+n))
    d=d.sort_values(['form','schedule','rep','update'])
    s=d.groupby(['form','schedule','update']).agg(reps=('rep','size'),cal_c=('cal_c','mean'),cal_w=('cal_w','mean'),cal_mcse=('cal_c','sem')).reset_index()
    assert s.reps.eq(n).all() and len(s)==24
    f=d.groupby(['form','schedule','rep']).cal_c.mean().groupby(['form','schedule']).agg(['mean','sem']).reset_index()
    out.mkdir(parents=True,exist_ok=True)
    d.to_csv(out/'calibration_independent_replicates.csv',index=False)
    s.to_csv(out/'calibration_independent_summary.csv',index=False)
    f.to_csv(out/'calibration_independent_four_update_means.csv',index=False)
    print(f'{n} independent datasets per form ({3*n} total), seeds 1040–{1039+n}')
    print('Coverage range:',s.cal_c.min(),s.cal_c.max(),'; max MCSE:',s.cal_mcse.max())
    print('Four-update coverage range:',f['mean'].min(),f['mean'].max())
    print(s.to_string(index=False))

if __name__=='__main__':
    summarize(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]) if len(sys.argv)>3 else BASE)
