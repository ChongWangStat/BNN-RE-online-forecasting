"""Extend independent fixed-96% BNN-RE-C evaluation with disjoint data/RNG seeds.
The original independent batch used seeds 1040--1059. Further batches use
1040+START through 1040+START+N-1; the same BNN-RE model and settings.
The separate frozen/tempered comparisons retain the original 20 replicates.
Usage: python sim_calibration_extension.py XLSX PRIVATE_OUT FORM START N
"""
import os, sys
from pathlib import Path
here=Path(__file__).resolve().parent
xlsx,out,form,start,n=sys.argv[1:6]; start=int(start)
assert start>=20 and int(n)>0
src=(here/'sim_batched.py').read_text().replace('np.random.default_rng(40 + i)',f'np.random.default_rng({1040+start} + i)').replace('random_state=40 + i',f'random_state={1040+start} + i')
src=src.replace('torch.manual_seed(seed)',f'torch.manual_seed(seed + {10000*start})')
os.environ.update(METHODS='BNN-RE',VARIANTS='a',CUMU='1',SU_TE='0.40',SE_TE='0.50',TAG='')
sys.argv=['sim_batched.py',xlsx,out,form,n,'5']
exec(compile(src,str(here/'sim_batched.py'),'exec'),{'__file__':str(here/'sim_batched.py'),'__name__':'revision_calibration'})
