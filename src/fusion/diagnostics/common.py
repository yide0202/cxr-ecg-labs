"""Additive U14 analysis; all final-fit scientific artifacts stay read-only."""
from pathlib import Path
import hashlib,json,sys,os
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
MAIN=ROOT.parent
sys.dont_write_bytecode=True
if str(ROOT/'src') not in sys.path:sys.path.insert(0,str(ROOT/'src'))
LOCK_SHA='f93276f9f5a04fa652dd0c82ff3ab732be7ea75653403be3f2b58f2467aace01'
SEEDS=list(range(20260904,20260909))
COMBINATIONS=['001','010','100','011','101','110','111']
METHODS=['C2','E0','Labs','complete_concat','weighted_fusion','complete_transformer','zerofill_concat','zerofill_weighted','zerofill_transformer','proposed','proposed_no_consistency','combination_specific','medfuse_style','drfuse_style']
MISSING_METHODS=METHODS[6:]
METRICS=['AUPRC','AUROC','F1','Sensitivity','Specificity','Brier','ECE','loss']
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def check(value,message):
    if not value:raise RuntimeError(message)
def target(rel):
    p=(ROOT/rel).resolve();check(p.is_relative_to(ROOT),'Output outside formal suite');p.parent.mkdir(parents=True,exist_ok=True);return p
def write_json(rel,data):
    p=target(rel);check(not p.exists(),'Refusing existing U14 output '+str(p))
    with p.open('x',encoding='utf-8') as f:json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
    return p
def save_csv(rel,frame):
    p=target(rel);check(not p.exists(),'Refusing existing U14 output '+str(p));frame.to_csv(p,index=False);return p
def step_pass(step):
    p=ROOT/f'01_inventory/u14/step{step}_acceptance.json';check(p.is_file() and read(p)['status']=='PASS',f'Step {step} has not passed')
def verify_lock():
    from final_lock import require_final_lock
    return require_final_lock(LOCK_SHA)
def ece(labels,probabilities,bins=15,weights=None):
    y=np.asarray(labels,float);p=np.asarray(probabilities,float);w=np.ones_like(p) if weights is None else np.asarray(weights,float)
    ix=np.minimum((p*bins).astype(int),bins-1)
    residual=np.bincount(ix,weights=w*(p-y),minlength=bins)
    return float(np.abs(residual).sum()/w.sum())
def metric_values(y,z):
    from evaluator import metrics
    from scipy.special import expit
    m=metrics(y,z);m['ECE']=ece(y,expit(np.asarray(z,float)));return m
