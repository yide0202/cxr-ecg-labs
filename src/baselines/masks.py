"""Fixed-seed, per-epoch balanced seven-combination sampling, train only."""
import numpy as np
import torch
from runtime import COMBINATIONS,check

def epoch_masks(n,seed,epoch,distribution):
    weights=np.ones(7)/7 if distribution=='uniform7' else np.array([1/12]*6+[.5]) if distribution=='full50' else None
    check(weights is not None,'Unknown mask distribution')
    exact=weights*n;counts=np.floor(exact).astype(int)
    # Largest-remainder allocation; stable tie rule rotated by epoch avoids always
    # favoring the same combination. Every count differs from target by <1 row.
    order=np.roll(np.arange(7),epoch%7)
    ranked=sorted(order,key=lambda i:-(exact[i]-counts[i]))
    for i in ranked[:n-counts.sum()]:counts[i]+=1
    ids=np.repeat(np.arange(7),counts)
    rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,1701]));rng.shuffle(ids)
    table=np.array([[v=='1' for v in c] for c in COMBINATIONS],dtype=bool)
    masks=table[ids]
    check(masks.any(1).all(),'Invalid generated mask')
    return torch.from_numpy(masks),counts.tolist()
