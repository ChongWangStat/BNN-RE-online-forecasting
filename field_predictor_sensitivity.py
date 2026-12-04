"""Reviewer-requested paired direct-PyTorch field sensitivity analysis.
Usage: python field_predictor_sensitivity.py XLSX PRIVATE_OUTDIR N_FITS SEED SUBSET
The NPZ output contains individual production-group predictions; never publish it.
"""
import os,sys,time,math
from pathlib import Path
import numpy as np,pandas as pd,torch
from prep_real import load,Design
from config import HID,LR,STEPS,NDRAW,N0
xlsx,out,R,seed,subset=sys.argv[1:6];R=int(R);seed=int(seed);torch.set_num_threads(int(os.environ.get('THREADS','1')))
Path(out).mkdir(parents=True,exist_ok=True)
train,blocks,info=load(xlsx)
assert len(train)==2295 and [len(b) for b in blocks]==[52,56,55,55,36]
EVENT_FIELDS=['LateralCoronavirus','LateralPRRS','LateralEnteric','OtherHealthIssue']
assert subset in ('full','no_events','no_events_week')
removed=[c for c in train.columns if subset!='full' and (any(c.startswith(f+'_') for f in EVENT_FIELDS) or (subset=='no_events_week' and c=='week_num'))]
assert len(removed)=={'full':0,'no_events':11,'no_events_week':12}[subset], removed
train=train.drop(columns=removed);blocks=[b.drop(columns=removed) for b in blocks];D=Design(train);P=len(D.xcols);K_TR=info['n_sources_train']
print(subset,'inputs',P,'removed',removed,'train',len(train),'blocks',[len(b) for b in blocks],flush=True)
src=(Path(__file__).parent/'sim_batched.py').read_text(); funcs=src.split('# ---------------------------------------------------------------- latent layout')[1].split('# ---------------------------------------------------------------- run')[0]
S_LO,S_HI,W_SCALE,INIT_SCALE,LOG2PI=.4,.8,1.,.1,math.log(2*math.pi)
exec(funcs)
def batch(df):
 x,y,z,_=D.xyz(df);return x.unsqueeze(0).expand(R,-1,-1).contiguous(),y.unsqueeze(0).expand(R,-1),z.argmax(1).unsqueeze(0).expand(R,-1)
X,y,S=batch(train);B=[batch(b) for b in blocks];PEROBS={};start=time.time()
def log(m,st,k,params,h,re):
 x,y,s=B[k]; ev=predict_eval(*params,h,re,x,y,s,seed=seed+100+k,M=NDRAW,keep=PEROBS,key=f'{m}|{st}|{k+1}');print(m,st,k+1,round(float(ev['width'].mean()),3),round(float(ev['cover'].mean()),4),round(time.time()-start,1),flush=True)
for m,re,h in [('BNN',False,HID),('BNN-RE',True,HID),('LMM-RE',True,0)]:
 initial=fit(X,y,S,h,re,None,False,STEPS,LR,seed=seed)
 log(m,'initial',0,initial,h,re)
 if m=='BNN-RE':
  for k in range(1,5):log(m,'frozen',k,initial,h,re)
 for nm,temp in [(m,False)]+([('BNN-RE-T',True)] if m=='BNN-RE' else []):
  prev=initial;n_prev=X.shape[1]
  for k in range(1,5):
   pr=recycled(*prev,temper_n=n_prev if temp else None)
   prev=fit(*B[k-1],h,re,pr,False,STEPS,LR,seed=seed+k)
   log(nm,'cons',k,prev,h,re);n_prev=N0+B[k-1][0].shape[1]
 np.savez_compressed(Path(out)/f'field_{seed}.npz',**PEROBS)
print('COMPLETE',time.time()-start,flush=True)
