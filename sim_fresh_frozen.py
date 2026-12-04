"""Independent main-scenario simulation with an unchanged initial-model comparator.
Usage: python sim_fresh_frozen.py XLSX PRIVATE_OUTDIR FORM N_REPS
Fresh data-generation seeds are 1040+i; fixed calibration level is applied by summarize_revision.py.
"""
import os, sys, time, numpy as np, pandas as pd
from pathlib import Path
here=Path(__file__).parent
xlsx, out, form, R = sys.argv[1:5]
src=(here/'sim_batched.py').read_text().replace('np.random.default_rng(40 + i)','np.random.default_rng(1040 + i)').replace('random_state=40 + i','random_state=1040 + i')
head, tail=src.split('# ---------------------------------------------------------------- run')
sys.argv=['sim_batched.py',xlsx,out,form,R,'5']
g={'__file__':str(here/'sim_batched.py'),'__name__':'revision_sim'}
tail=tail.replace("log(method, 'initial', 0, loc0, sc0, idx0, H, use_re)","log(method, 'initial', 0, loc0, sc0, idx0, H, use_re)\n    if method == 'BNN-RE':\n        for k in range(1, KB): log(method, 'frozen', k, loc0, sc0, idx0, H, use_re)")
os.environ['METHODS']='BNN-RE';os.environ['VARIANTS']='a,c';os.environ['CUMU']='1'
# These are the original main-scenario parameters, not a reverse-drift sensitivity run.
os.environ['SU_TE']='0.40';os.environ['SE_TE']='0.50';os.environ['TAG']=''
exec(compile(head+'# ---------------------------------------------------------------- run'+tail,str(here/'sim_batched.py'),'exec'),g)
