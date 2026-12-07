"""Local completion inventory for prescribed U09 CXR artifacts, not an integrity verdict."""
from pathlib import Path
import argparse,datetime,hashlib,json
import pandas as pd
from src.data.features_checks import ROOT

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--complete',action='store_true');args=parser.parse_args()
    inv=ROOT/'01_inventory/u09'; table=pd.read_csv(ROOT/'09_tables/cxr_model_selection.csv')
    outputs=['src/training/trainer.py','src/evaluation/evaluator.py','09_tables/cxr_model_selection.csv']
    for run in table.run_id:
        for name in ['config.yaml','environment.txt','train.log','best.ckpt','predictions.parquet','metrics.json','run_manifest.json']:
            outputs.append(f'06_runs/{run}/{name}')
    for p in outputs:
        if not (ROOT/p).is_file() or not (ROOT/p).stat().st_size:raise FileNotFoundError(p)
    cohort_hash=digest(ROOT/'02_cohort/cohort_index_v1.parquet')
    if cohort_hash!='76d9bbb664eebdb077c9155f72fd2ad6c64b4c3ce330ab1cd1e514bfff9ce954':raise RuntimeError('Cohort changed')
    model_sources=['src/data/tri_modal_dataset.py','src/data/dataloader_factory.py','src/data/cxr_train_transform.py','src/data/cxr_val_transform.py']
    initial=json.loads((ROOT/'06_runs/cxr_seed01/run_manifest.json').read_text())
    for p in model_sources:
        if digest(ROOT/p)!=initial['source_hashes'][p]:raise RuntimeError('Frozen U05/U08 implementation changed')
    status='TRAINING_COMPLETE_REPORT_PENDING'
    if args.complete:
        audit=json.loads((inv/'EXPERIMENT_AUDIT.json').read_text(encoding='utf-8'))
        if audit['verdict'].upper()=='FAIL':raise RuntimeError('Integrity blocker')
        doc='06_runs/U09_CXR执行与结果简报.docx'
        if not (ROOT/doc).is_file():raise FileNotFoundError(doc)
        outputs.extend([doc,'01_inventory/u09/EXPERIMENT_AUDIT.md','01_inventory/u09/EXPERIMENT_AUDIT.json'])
        status='COMPLETE_WITH_DOCUMENTED_LIMITATIONS'
    manifest=dict(unit='U09_CXR',scope='steps65-68 only',status=status,completed_training_steps=[65,66,67,68],
        remaining_U09_steps=[69,70,71,72,73,74],auto_continue=False,selected_run=table.loc[table.selected,'run_id'].item(),
        cohort_sha256=cohort_hash,configurations=len(table),seeds=table.seed.nunique(),test_evaluations=0,
        prior_U05_U08_source_files_unchanged=True,required_outputs={p:digest(ROOT/p) for p in outputs},
        recorded_at=datetime.datetime.now().astimezone().isoformat())
    (inv/'u09_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in manifest.items() if k!='required_outputs'},ensure_ascii=False))

if __name__=='__main__':main()
