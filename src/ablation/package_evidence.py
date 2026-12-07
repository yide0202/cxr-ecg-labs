from pathlib import Path
import csv,json,hashlib,shutil
W=Path(__file__).resolve().parent; B=W.parent.parent; E=Path(__import__('os').environ['TOPIC1_WORK_ROOT'] + '/Topic1_第18节消融与鲁棒性补充实验'); O=Path(__import__('os').environ['TOPIC1_P108_ROOT'] + '/supplementary_3503_v1/statistics')
x=json.loads((W/'stats_audit/table_ready.json').read_text(encoding='utf8'));a=json.loads((W/'design_audit/design_audit.json').read_text(encoding='utf8'))
out=B/'supplementary/p108_mechanisms_20261103';out.mkdir(parents=True,exist_ok=True); receipts=[]
def writecsv(name,rows):
 p=out/name;p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf-8-sig',newline='')as f:
  z=csv.DictWriter(f,fieldnames=list(rows[0]));z.writeheader();z.writerows(rows)
 return p
core={r['model']for r in x['main_table_rows']}
# Statistical aggregates only; no admission/patient rows or prediction arrays copied.
writecsv('mechanism_absolute_intervals.csv',[r for r in x['all_absolute']if r['model']in core and not r['condition'].startswith('rate_')])
writecsv('mechanism_paired_intervals.csv',[r for r in x['all_contrasts']if r['left']in core and r['right']in core and not r['condition'].startswith('rate_')])
writecsv('mechanism_seed_differences.csv',[r for r in x['all_seed_contrasts']if r['comparison_id'] in {z['comparison_id']for z in x['all_contrasts']if z['left']in core and z['right']in core} and not r['condition'].startswith('rate_')])
writecsv('sensitivity_absolute_intervals.csv',[r for r in x['all_absolute']if r['model']not in core or r['model']=='reference'])
writecsv('sensitivity_paired_intervals.csv',[r for r in x['all_contrasts']if r['right']not in core])
writecsv('robustness_pressure_absolute.csv',[r for r in x['all_absolute']if r['condition'].startswith('rate_')])
writecsv('robustness_pressure_paired.csv',[r for r in x['all_contrasts']if r['condition'].startswith('rate_')])
reg=[]
params={'reference':585729,'no_modality_dropout':585729,'no_attention_mask':585729,'concat_fusion':370049,'no_consistency':585729,'sensitivity_d256':1695745,'sensitivity_layers1':453249,'sensitivity_dropout03':585729,'sampling25':585729,'sampling75':585729}
for model,rr in a['conditions'].items():
 for r in rr:
  cp=Path(r['checkpoint']).parent
  cc=[cp/n for n in ['config.yaml','config.json'] if (cp/n).is_file()]
  assert len(cc)==1,(model,r['seed'],cc)
  reg.append(dict(model=model,trainable_parameters=params[model],config_path=str(cc[0]),config_sha256=hashlib.sha256(cc[0].read_bytes()).hexdigest(),**r))
writecsv('mechanism_run_registry.csv',[r for r in reg if r['model']in core]);writecsv('all_condition_run_registry.csv',reg)
def copy(src,name):
 p=out/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,p);receipts.append(dict(source=str(src),output=str(p),sha256=hashlib.sha256(src.read_bytes()).hexdigest()));assert hashlib.sha256(p.read_bytes()).hexdigest()==receipts[-1]['sha256']
copy(E/'evaluation/statistics/metrics_and_macros_each_seed.csv','all_conditions_each_seed.csv')
copy(E/'evaluation/statistics/BOOTSTRAP_RECEIPT.json','bootstrap_receipt.json')
for n in ['metric_summary.csv','cluster_ci_models.csv','cluster_ci_contrasts.csv','per_seed_metrics.csv']:
 copy(O/n,'earlier_factorial/'+n)
for n in ['EXPERIMENT_PLAN.json','ALL_MODELS_FROZEN.json','ENVIRONMENT.json']:
 copy(E/'configs'/n,'configurations/'+n)
# Pressure counts contain aggregate counts only.
for p in E.rglob('pressure_mask_counts.csv'):
 copy(p,'robustness_pressure_mask_counts.csv');break
(out/'README.md').write_text('''# P1-08 mechanism and sensitivity evidence

Table 4: five core model conditions. Delta is the explicitly named reference minus variant; the no-modality-dropout contrast uses no_consistency as reference, while the other core contrasts use reference. Main-table deltas concern macro6_incomplete only.

Table S4: all seven combinations and macro6/macro7, mean and sample SD across five frozen fits. mechanism_absolute_intervals.csv and mechanism_paired_intervals.csv retain all marginal/paired intervals. all_conditions_each_seed.csv retains five-fit scores without patient-level records. Seed differences remain separate from patient uncertainty.

Table S5: earlier lambda=0 factorial results, retained in earlier_factorial with original values and original independent matrix (SeedSequence([20261102,2]), 2,000 draws). Its source labels A/B/C/D/E are mapped below; these identifiers are file keys, not paper table labels.
A = complete-only, key mask off, lambda0; B = complete-only, key mask on, lambda0; C = modality dropout, key mask off, lambda0; D = modality dropout, key mask on, lambda0; E = registered model, modality dropout/key mask on, lambda0.1.

Table S6 and robustness: sensitivity_* and robustness_* files retain additional architecture settings and all five original-mask pressure levels for all conditions. Existing sampling/teacher Tables A10-A12 remain unchanged; the present original-matrix analysis of reused sampling fits is an additional preserved result, not a replacement of those earlier intervals. Pressure scores are calculated on admission-level mixed cohorts before averaging five fits; no macro-AUPRC substitution.

New tables use the original 2,000 patient-cluster draws (seed 20260908), not the earlier factorial matrix. All intervals are descriptive/exploratory, conditional on fixed fits; no new confirmatory family or equivalence claim. This writing revision added no training/inference. The source experiment had 25 new fits (10 core,15 architecture) plus25 reused models.

Model keys: reference=Our model; no_modality_dropout=No modality dropout; no_attention_mask=No key mask; concat_fusion=Concat+MLP with type embeddings and lambda0.1 (370049 parameters); no_consistency=No consistency. This concat model is not the Table5 no-teacher MLP (369665 parameters).

Config and checkpoint paths/hashes are in the registries and configurations. This package contains aggregate results and configuration records, not patient-level clinical data, identifiers or predictions. Authorized source access is required to repeat patient-level scoring. source_receipts.json records copied originals. All source directories were read-only.
''',encoding='utf8')
(out/'source_receipts.json').write_text(json.dumps(receipts,ensure_ascii=False,indent=2),encoding='utf8')
manifest={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest()for p in out.rglob('*')if p.is_file() and p.name!='MANIFEST.json'}
(out/'MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
print('aggregate supplement',len(manifest),'files',out)
