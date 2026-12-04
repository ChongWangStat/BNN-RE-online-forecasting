import numpy as np,pandas as pd,json,glob,os,argparse
from pathlib import Path
from conformal import calibrate_sequence
from prep_real import clean,load,RESPONSE,EVENT_FIELDS
parser=argparse.ArgumentParser(description='Recompute revision aggregates from confidential local inputs; no individual records are written to the aggregate output.')
parser.add_argument('xlsx',help='Authorized production workbook')
parser.add_argument('private_runs',type=Path,help='Folder containing field/ and fresh_linear/, fresh_nonlinear/, fresh_nn/ outputs')
parser.add_argument('aggregate_out',type=Path,help='Destination for publishable aggregates')
parser.add_argument('--field-file',default='field_567.npz',help='Combined paired field predictions under private_runs/field/')
args=parser.parse_args()
HERE=args.private_runs; OUT=args.aggregate_out; OUT.mkdir(parents=True,exist_ok=True); xlsx=args.xlsx
tr,blocks,info=load(xlsx);cleaned,_=clean(xlsx);cleaned['mort']=np.exp(cleaned[RESPONSE]);cleaned['event']=(cleaned[EVENT_FIELDS]!='no').any(axis=1)
res={}; rows=[]
for k,g in cleaned.groupby('year_num'):
 y=g.mort.to_numpy(); rows.append(dict(year=int(k),n=len(y),median=np.median(y),q1=np.quantile(y,.25),q3=np.quantile(y,.75),event_pct=100*g.event.mean()))
res['year']=rows;res['test_blocks']=[]
for k,b in enumerate(blocks,1):
 y=np.exp(b[RESPONSE]);events=1-np.prod([b[f'{c}_no'].to_numpy(float) for c in EVENT_FIELDS],axis=0);res['test_blocks'].append(dict(block=k,n=len(b),median=np.median(y),q1=np.quantile(y,.25),q3=np.quantile(y,.75),sd_log=b[RESPONSE].std(),event_count=int(events.sum())))
res['health_events']={c:int((cleaned[c]!='no').sum()) for c in EVENT_FIELDS};res['sources_train']=tr.SowSource.nunique(); res['sources_test']=pd.concat(blocks).SowSource.nunique()
# archived variance component estimates from original 50 fits
orig=Path(__file__).resolve().parent/'results_real'; df=pd.concat([pd.read_csv(f) for f in orig.glob('summary_seed*.csv')]);
z=df[(df.method=='BNN-RE')&(df.strategy=='initial')];res['orig_variance']={k:float(z[k].mean()) for k in ['sigma_e','sigma_u']}
# Independent fresh simulation results, per replication; frozen and update use the same initial fit.
sim=[]
for form in ('linear','nonlinear','nn'):
 p=HERE/f'fresh_{form}'/f'perobs_{form}.npz'
 if not p.exists():continue
 a=np.load(p);R=a['BNN-RE|initial|1'].shape[0]
 for st in ('cons','cumu'):
  for r in range(R):
   seq=[a['BNN-RE|initial|1'][r]]+[a[f'BNN-RE(a)|{st}|{k}'][r] for k in range(2,6)];cal=calibrate_sequence(seq,alpha=.04)
   for k in range(2,6):
    def met(z):return float((z[1]-z[0]).mean()),float(((z[0]<z[3])&(z[3]<z[1])).mean())
    w,c=met(seq[k-1]);fw,fc=met(a[f'BNN-RE|frozen|{k}'][r]);tw,tc=met(a[f'BNN-RE(c)|{st}|{k}'][r]);v=cal[k-1];sim.append(dict(form=form,schedule=st,rep=r,update=k-1,re_w=w,re_c=c,frozen_w=fw,frozen_c=fc,t_w=tw,t_c=tc,cal_w=v['width'],cal_c=v['cover']))
if sim:
 d=pd.DataFrame(sim);d.to_csv(OUT/'fresh_sim_replicates.csv',index=False);summary=d.groupby(['form','schedule','update']).agg(reps=('rep','size'),**{f'{x}':(x,'mean') for x in ('re_w','re_c','frozen_w','frozen_c','t_w','t_c','cal_w','cal_c')},cal_mcse=('cal_c','sem')).reset_index();summary.to_csv(OUT/'fresh_sim_summary.csv',index=False);res['sim']=summary.to_dict('records');res['sim_range']={c:[float(summary[c].min()),float(summary[c].max())] for c in ['cal_c','cal_mcse','re_c','t_c','frozen_c']}
 # Average all four updated blocks per replicate, summary across replicates per form/schedule
 d['delta_re']=d.re_w-d.frozen_w;d['delta_t']=d.t_w-d.frozen_w
 v=d.groupby(['form','schedule','rep'])[['delta_re','delta_t','re_c','t_c','frozen_c','cal_c']].mean().reset_index();u=v.groupby(['form','schedule']).agg({k:['mean','sem'] for k in ['delta_re','delta_t','re_c','t_c','frozen_c','cal_c']});print('FRESH SIMULATION SUMMARY\n',summary.round(4).to_string(index=False));print('4-update summary\n',u.round(4).to_string());res['sim_4block']=v.groupby(['form','schedule'])[['delta_re','delta_t','re_c','t_c','frozen_c','cal_c']].mean().reset_index().to_dict('records')
# Alternative direct-PyTorch field analysis only if all methods completed.
p=HERE/'field'/args.field_file
if p.exists():
 a=np.load(p);needed=['BNN','BNN-RE','BNN-RE-T','LMM-RE'];
 if all(f'{m}|cons|5' in a.files for m in needed):
  mnames=needed+['BNN-RE frozen'];src=np.array(pd.concat(blocks[1:]).SowSource);yall=pd.concat(blocks[1:])[RESPONSE].to_numpy();series={};R=a['BNN|initial|1'].shape[0];res['field_reps']=R
  for m in mnames:
   z=np.concatenate([a[f'{m}|cons|{k}'] if m!='BNN-RE frozen' else a[f'BNN-RE|frozen|{k}'] for k in range(2,6)],axis=2);assert np.allclose(z[:,3,:],yall);series[m]=dict(w=(z[:,1,:]-z[:,0,:]).mean(0),c=((z[:,0,:]<z[:,3,:])&(z[:,3,:]<z[:,1,:])).mean(0))
  # Compare on the same 202 groups, mean over direct-VI fits.
  unique,idx=np.unique(src,return_inverse=True);rng=np.random.default_rng(2026);W=rng.multinomial(len(unique),np.repeat(1/len(unique),len(unique)),size=2000)[:,idx];den=W.sum(axis=1)
  def boot(v): b=W@v/den;return [float(v.mean()),*np.quantile(b,[.025,.975]).tolist()]
  res['field']={m:{'w':boot(z['w']),'c':boot(z['c'])} for m,z in series.items()};res['field_source_count']=len(unique);res['field_pairs']={}
  for m,b in [('BNN-RE','BNN'),('BNN-RE','LMM-RE'),('BNN-RE-T','BNN-RE'),('BNN-RE','BNN-RE frozen'),('BNN-RE-T','BNN-RE frozen')]:
   res['field_pairs'][m+' vs '+b]={k:boot(series[m][k]-series[b][k]) for k in ('w','c')}
  res['field_group_gain']={}
  ww=series['BNN-RE']['w']; cc=series['BNN-RE']['c']; history=pd.concat(blocks[1:]).SowSource.map(tr.SowSource.value_counts()).to_numpy(); ev=(1-np.prod([pd.concat(blocks[1:])[f'{v}_no'].to_numpy(float) for v in EVENT_FIELDS],axis=0)).astype(bool)
  res['field_precision_profile']={'width_quantiles':np.quantile(ww,[0,.1,.25,.5,.75,.9,1]).tolist(),'width_tertiles':[dict(n=len(i),mean_width=float(ww[i].mean()),coverage=float(cc[i].mean()),median_training_groups=float(np.median(history[i]))) for i in np.array_split(np.argsort(ww),3)],'spearman_history_width':float(pd.Series(history).corr(pd.Series(ww),method='spearman')),'nursery_event_summary':[dict(event=bool(e),n=int((ev==e).sum()),mean_width=float(ww[ev==e].mean()),coverage=float(cc[ev==e].mean())) for e in [False,True]]}
  for baseline in ('BNN','LMM-RE'):
   d=series[baseline]['w']-series['BNN-RE']['w'];g=100*(1-np.exp(-d));bins=np.array_split(np.argsort(d),3);res['field_group_gain'][baseline]={'quantiles':np.quantile(g,[0,.25,.5,.75,1]).tolist(),'tertiles':[dict(n=len(i),gain=float(g[i].mean()),cover_BNNRE=float(series['BNN-RE']['c'][i].mean()),cover_baseline=float(series[baseline]['c'][i].mean())) for i in bins]}
  print('FIELD SENSITIVITY',json.dumps({k:v for k,v in res.items() if k.startswith('field')},indent=1))
json.dump(res,open(OUT/'verified_numbers.json','w'),indent=2,default=float);print('descriptive numbers',json.dumps({k:v for k,v in res.items() if k in ['year','test_blocks','orig_variance']},indent=1))
