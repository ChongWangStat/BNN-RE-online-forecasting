"""Optional original-Pyro verification of the paired revision comparisons.
Usage: python validate_field_pyro.py XLSX PRIVATE_OUTDIR [SEED ...]
Defaults to the original 50 seeds (567-616). This additional driver has been
syntax checked, not executed in the revision environment (Pyro was unavailable).
Output is confidential group-level data: do not publish the NPZ file.
"""
import argparse, math
from pathlib import Path
import numpy as np
import torch
from prep_real import load, Design
from config import HID, LR, STEPS, NDRAW, N0, JIT, METHODS_REAL

def run(xlsx, out, seeds):
    from bnnre_lib import make_model, fit, recycled_prior, predict, evaluate
    torch.set_num_threads(1)
    train, blocks, info = load(xlsx)
    assert info['n_train'] == 2295 and info['block_sizes'] == [52,56,55,55,36]
    design = Design(train)
    x, y, z, _ = design.xyz(train)
    B = [design.xyz(b) for b in blocks]
    n_src, p = len(design.levels), x.shape[1]
    all_runs = {}
    def record(perobs, method, schedule, k, model, guide, seed):
        xb, yb, zb, _ = B[k]
        ev = evaluate(predict(model, guide, xb, zb, seed, NDRAW), yb)
        perobs[f'{method}|{schedule}|{k+1}'] = np.stack([ev[v] for v in ('lo','hi','mean','y')]).astype(np.float32)
    for seed in seeds:
        perobs = {}
        for name, use_re, hid in METHODS_REAL:
            model = make_model(p, hid, n_src, use_re)
            guide, _ = fit(model, x, z, y, seed, LR, STEPS, jit=JIT)
            initial = recycled_prior(guide)  # independent cloned tensors, before further fits clear the store
            record(perobs,name,'initial',0,model,guide,seed)
            if name == 'BNN-RE':
                for k in range(1,5):
                    record(perobs,name,'frozen',k,model,guide,seed)
            variants = [(name,False)] + ([('BNN-RE-T',True)] if name=='BNN-RE' else [])
            for method, temper in variants:
                prev, n_prev = initial, x.shape[0]
                for k in range(1,5):
                    prior = dict(prev)
                    if temper:
                        loc, scale = prior['eta_e']
                        prior['eta_e'] = (loc,scale*math.sqrt(n_prev/N0))
                    model = make_model(p,hid,n_src,use_re,prior=prior)
                    xb,yb,zb,_ = B[k-1]
                    guide,_ = fit(model,xb,zb,yb,seed,LR,STEPS,jit=JIT)
                    prev = recycled_prior(guide)
                    record(perobs,method,'cons',k,model,guide,seed)
                    n_prev = N0+xb.shape[0]
        for key, arr in perobs.items():
            all_runs.setdefault(key,[]).append(arr)
        print(f'Completed original-Pyro verification seed {seed}',flush=True)
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'field_pyro.npz', **{k:np.stack(v) for k,v in all_runs.items()})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('xlsx'); p.add_argument('out',type=Path); p.add_argument('seeds',type=int,nargs='*')
    args=p.parse_args(); run(args.xlsx,args.out,args.seeds or list(range(567,617)))
