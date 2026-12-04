"""Regenerate the revision's reported aggregates and Table 6 from public summaries.
No production workbook or per-group predictions are required. Private cluster
bootstrap resampling itself requires authorized data and summarize_predictor_sensitivity.py.
Usage: python reproduce_revision.py [OUTPUT_DIRECTORY]
"""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent
OUT=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'revision_reproduced'
OUT.mkdir(parents=True,exist_ok=True)
A=ROOT/'revision_results'; j=json.loads((A/'verified_numbers.json').read_text())
d=pd.read_csv(A/'fresh_sim_replicates.csv')
metrics=['re_w','re_c','frozen_w','frozen_c','t_w','t_c','cal_w','cal_c']
s=d.groupby(['form','schedule','update']).agg(reps=('rep','size'),**{x:(x,'mean') for x in metrics},cal_mcse=('cal_c','sem')).reset_index()
reference=pd.read_csv(A/'fresh_sim_summary.csv')
pd.testing.assert_frame_equal(s,reference,check_exact=False,rtol=1e-10,atol=1e-12)
s.to_csv(OUT/'fresh_sim_summary.csv',index=False)
assert len(d)==60*2*4 and s.reps.eq(20).all()
for k in ['cal_c','cal_mcse','re_c','t_c','frozen_c']:
    assert np.allclose([s[k].min(),s[k].max()],j['sim_range'][k])
d['delta_re']=d.re_w-d.frozen_w; d['delta_t']=d.t_w-d.frozen_w
v=d.groupby(['form','schedule','rep'])[['delta_re','delta_t','re_c','t_c','frozen_c','cal_c']].mean().reset_index()
four=v.groupby(['form','schedule'])[['delta_re','delta_t','re_c','t_c','frozen_c','cal_c']].mean().reset_index()
pd.testing.assert_frame_equal(four,pd.DataFrame(j['sim_4block']),check_exact=False,rtol=1e-10,atol=1e-12)
four.to_csv(OUT/'fresh_sim_four_update_means.csv',index=False)
# Original 50 Pyro runs: means weighted by numbers of evaluated groups in each updated block.
real=pd.concat([pd.read_csv(p) for p in sorted((ROOT/'results_real').glob('summary_seed*.csv'))],ignore_index=True)
t=pd.concat([pd.read_csv(p) for p in sorted((ROOT/'results_real_tempered').glob('summary_seed*.csv'))],ignore_index=True);t['method']='BNN-RE-T'
c=pd.concat([pd.read_csv(p) for p in sorted((ROOT/'results_real').glob('calib_seed*.csv'))],ignore_index=True)
r=pd.concat([real,t,c],ignore_index=True);r=r[r.eval_block.isin([2,3,4,5]) & r.strategy.isin(['cons','cumu'])].copy()
assert r.seed.nunique()==50
r['n']=r.eval_block.map({2:56,3:55,4:55,5:36})
r['width_n']=r.width*r.n;r['cover_n']=r.cover*r.n
q=r.groupby(['method','strategy'])[['width_n','cover_n','n']].sum();q['width']=q.width_n/q.n;q['coverage']=q.cover_n/q.n
q[['width','coverage']].to_csv(OUT/'original_pyro_weighted.csv')
# Public bootstrap outputs are aggregates of the confidential analysis, not resampled individual data.
rows=[]
for m,z in j['field'].items():
    rows.append([m,*z['w'],*z['c']])
pd.DataFrame(rows,columns=['method','width','width_lo','width_hi','coverage','coverage_lo','coverage_hi']).to_csv(OUT/'field_bootstrap_summary.csv',index=False)
rows=[]
for m,z in j['field_pairs'].items():rows.append([m,*z['w'],*z['c']])
pd.DataFrame(rows,columns=['comparison','width_difference','width_lo','width_hi','coverage_difference','coverage_lo','coverage_hi']).to_csv(OUT/'field_paired_bootstrap.csv',index=False)
rows=[]
for baseline,z in j['field_group_gain'].items():
    for label,v in zip(['Lowest','Middle','Highest'],z['tertiles']):
        rows.append([baseline,label,v['n'],v['gain'],100*v['cover_baseline'],100*v['cover_BNNRE']])
table=pd.DataFrame(rows,columns=['Baseline','Third','Groups','Gain (%)','Baseline cover (%)','BNN-RE cover (%)'])
table.to_csv(OUT/'table6.csv',index=False)
lines=[r'\begin{tabular}{llrrrr}',r'\hline',r'Baseline & Third & Groups & Gain (\%) & Baseline cover (\%) & BNN-RE cover (\%) \\',r'\hline']
for row in rows:
    lines.append(f'{row[0]} & {row[1]} & {row[2]} & {row[3]:.1f} & {row[4]:.1f} & {row[5]:.1f} '+r'\\')
lines += [r'\hline',r'\end{tabular}']
(OUT/'table6.tex').write_text('\n'.join(lines)+'\n')
pd.DataFrame(j['year']).to_csv(OUT/'mortality_by_year.csv',index=False)
pd.DataFrame(j['test_blocks']).to_csv(OUT/'mortality_by_block.csv',index=False)
pd.DataFrame(j['health_events'].items(),columns=['event','n']).to_csv(OUT/'health_events.csv',index=False)
(OUT/'field_precision_profile.json').write_text(json.dumps(j['field_precision_profile'],indent=2)+'\n')
print('Validated 60 independent simulation replicates, 24 scenario/update cells, and 50 original field seeds.')
print('Original field weighted means:\n',q[['width','coverage']].round(5).to_string())
print('Table 6:\n',table.round(1).to_string(index=False))
# Verify the full and reduced predictor summaries against the block-level aggregates.
from shutil import copy2
assert j['field_reps']==50 and j['field_bootstrap_resamples']==5000
b=pd.read_csv(A/'predictor_sensitivity_by_block.csv'); fs=pd.read_csv(A/'predictor_sensitivity_summary.csv'); mp=pd.read_csv(A/'predictor_sensitivity_model_comparisons.csv'); ab=pd.read_csv(A/'predictor_sensitivity_vs_full.csv')
assert len(b)==60 and b.fits.eq(50).all() and len(fs)==24 and fs.fits.eq(50).all()
assert set(b.predictor_set)=={'full','no_events_week'} and b.groupby(['predictor_set','method']).size().eq(5).all()
for row in fs.itertuples():
    z=b[(b.predictor_set==row.predictor_set)&(b.method==row.method)]
    if row.period=='updated_202':z=z[z.block>1]
    assert z.n.sum()==row.n
    for k in ('width','coverage'): assert np.isclose(np.average(z[k],weights=z.n),getattr(row,k),rtol=1e-6,atol=1e-8)
    if row.period=='updated_202' and row.predictor_set=='full':
        assert np.allclose(j['field'][row.method]['w'],[row.width,row.width_lower,row.width_upper])
        assert np.allclose(j['field'][row.method]['c'],[row.coverage,row.coverage_lower,row.coverage_upper])
for row in mp.itertuples():
    z=fs[(fs.period==row.period)&(fs.predictor_set==row.predictor_set)].set_index('method')
    assert np.isclose(z.loc[row.method,'width']-z.loc[row.comparator,'width'],row.width_difference,atol=1e-6)
    assert np.isclose(z.loc[row.method,'coverage']-z.loc[row.comparator,'coverage'],row.coverage_difference,atol=1e-10)
for row in ab.itertuples():
    z=fs[(fs.period==row.period)&(fs.method==row.method)].set_index('predictor_set')
    assert np.isclose(z.loc[row.predictor_set,'width']-z.loc['full','width'],row.width_difference,atol=1e-6)
    assert np.isclose(z.loc[row.predictor_set,'coverage']-z.loc['full','coverage'],row.coverage_difference,atol=1e-10)
    assert np.isclose(100*np.expm1(row.width_difference),row.ratio_change_pct,atol=1e-4)
for name in ('predictor_sensitivity_by_block.csv','predictor_sensitivity_summary.csv','predictor_sensitivity_model_comparisons.csv','predictor_sensitivity_vs_full.csv','field_group_precision_50.json'):copy2(A/name,OUT/name)
assert json.loads((A/'field_group_precision_50.json').read_text())['field_group_gain']==j['field_group_gain']
print('Validated both 50-fit predictor sets and reconstructed all revision aggregates in',OUT)

# Independent calibration extension: use only complete balanced batches.
d=pd.read_csv(A/'calibration_independent_replicates.csv')
assert not d.duplicated(['form','schedule','rep','update']).any()
s=d.groupby(['form','schedule','update']).agg(reps=('rep','size'),cal_c=('cal_c','mean'),cal_w=('cal_w','mean'),cal_mcse=('cal_c','sem')).reset_index()
n=int(s.reps.iloc[0]); assert n in (20,40,60,80,100) and len(s)==24 and s.reps.eq(n).all()
assert len(d)==24*n and set(d.data_seed)==set(range(1040,1040+n))
assert (d.data_seed==d.rep+1040).all()
f=d.groupby(['form','schedule','rep']).cal_c.mean().groupby(['form','schedule']).agg(['mean','sem']).reset_index()
for name,frame in [('calibration_independent_summary',s),('calibration_independent_four_update_means',f)]:
    pd.testing.assert_frame_equal(frame,pd.read_csv(A/(name+'.csv')),check_exact=False,rtol=1e-10,atol=1e-12)
    frame.to_csv(OUT/(name+'.csv'),index=False)
print(f'Validated {n*3} independent calibration datasets ({n} per form), 24 balanced form/schedule/update cells; coverage {100*s.cal_c.min():.2f}--{100*s.cal_c.max():.2f}%; max MCSE {100*s.cal_mcse.max():.2f} percentage points.')
