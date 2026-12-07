"""U07 49-56. Official Symile feature definition; sklearn/SciPy implementations.
Raw files and frozen cohort are never modified. Run one acceptance-gated step at a time.
"""
from __future__ import annotations
import argparse, hashlib, inspect, json, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from check_labs_missingness import read_labs_dictionary, RELEASE_DIR

ROOT=Path(__import__('os').environ['TOPIC1_SOURCE_ROOT'])
OUT=ROOT/'03_processed/labs/v1'
AUD=OUT/'audit'
RAW=ROOT/'00_raw_readonly'
CONSTANTS=RAW/RELEASE_DIR/'code/constants.py'
OFFICIAL_TENSORS=RAW/RELEASE_DIR/'code/process_and_save_tensors.py'
QLOW,QHIGH=0.005,0.995
KEY=['hadm_id','itemid']

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def save_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)

def csv(path,frame): frame.to_csv(path,index=False,encoding='utf-8-sig')
def load(name): return json.loads((OUT/name).read_text(encoding='utf-8'))
def check(ok,message):
    if not ok: raise RuntimeError(message)

def context():
    OUT.mkdir(parents=True,exist_ok=True); AUD.mkdir(exist_ok=True)
    cp=ROOT/'02_cohort/cohort_index_v1.parquet'; h=sha(cp)
    check(h==(ROOT/'02_cohort/cohort_index_v1.sha256').read_text().split()[0],'Frozen cohort hash mismatch')
    c=pd.read_parquet(cp)
    check(len(c)==6088 and c.sample_id.is_unique and c.hadm_id.is_unique,'Unexpected cohort keys/count')
    check(c.groupby('subject_id').split.nunique().max()==1,'Patient split leakage')
    check(c.split.value_counts().to_dict()=={'train':5419,'validation':418,'test':251},'Split counts changed')
    ecg=json.loads((ROOT/'03_processed/ecg/v1/step48_acceptance.json').read_text())
    check(ecg['status']=='PASS' and ecg['cohort_sha256']==h,'U06 not passed for current cohort')
    labs=read_labs_dictionary(CONSTANTS); ids=sorted(map(int,labs))
    check(len(ids)==50 and len(set(labs.values()))==50,'Official 50-feature names are not unique')
    return c,h,labs,ids

def previous(step,h):
    if step>49:
        p=load(f'step{step-1}_acceptance.json')
        check(p['status']=='PASS' and p['cohort_sha256']==h,'Previous step not passed')
        for f,v in p['output_hashes'].items(): check(sha(OUT/f)==v,f'Previous artifact changed: {f}')

def accept(step,h,files,**results):
    obj={'step':step,'status':'PASS','cohort_sha256':h,
         'output_hashes':{str(f):sha(OUT/f) for f in files},**results}
    save_json(OUT/f'step{step}_acceptance.json',obj)
    done=[s for s in range(49,step+1) if (OUT/f'step{s}_acceptance.json').exists()]
    save_json(OUT/'u07_status.json',{'unit':'U07','status':'COMPLETE' if step==56 else 'IN_PROGRESS','completed_steps':done,'next_step':None if step==56 else step+1,'cohort_sha256':h,'frozen_cohort_modified':False})
    print(json.dumps(obj,ensure_ascii=False),flush=True)

def window(h):
    m=load('audit/labs_source_scan.json')
    check(m['cohort_sha256']==h,'Raw scan belongs to a different cohort')
    x=pd.read_parquet(AUD/'labs_window_numeric.parquet')
    check(np.isfinite(x.valuenum).all(),'Nonfinite numeric raw lab value')
    check(x.hours_from_admit.between(0,24).all(),'Labs outside 0-24h')
    check(not (x.source_hadm_id.notna() & x.source_hadm_id.ne(x.hadm_id)).any(),'Source admission contradiction')
    x['source_unit']=x.valueuom.fillna('<NOT_RECORDED>').astype(str).str.strip()
    return x

def selected(c):
    x=pd.read_parquet(ROOT/'02_cohort/labs_time_index.parquet')
    return x.merge(c[['subject_id','hadm_id','split']],on=['subject_id','hadm_id'],validate='many_to_one')

def dictionary(): return pd.read_csv(OUT/'labs_feature_dictionary.csv',keep_default_na=False)
def raw_matrix(c,ids):
    x=pd.read_parquet(AUD/'labs_selected_harmonized.parquet')
    w=x.pivot(index='hadm_id',columns='itemid',values='harmonized_value').reindex(index=c.hadm_id,columns=ids)
    return w.to_numpy(dtype=np.float64)

def step49(c,h,labs,ids):
    x=window(h); s=selected(c); rows=[]
    for j,i in enumerate(ids):
        units=sorted(x.loc[x.itemid.eq(i),'source_unit'].unique())
        if i==51249:
            check(set(units)<= {'%','g/dL'},'Unknown MCHC unit'); target='g/dL'
            note='Dataset-specific label harmonization; verified in step 50, not a general percent-to-concentration conversion'
        elif i==51237:
            check(units==['<NOT_RECORDED>'],'Unexpected INR unit'); target='1'
            note='INR dimensionless ratio, LOINC 6301-6'
        elif i in (50934,50947,51678):
            check(units==['<NOT_RECORDED>'],'Unexpected H/L/I unit'); target='native_unspecified'
            note='Source provides no physical unit. Preserve native numerical scale; do not infer SI units or instrument equivalence'
        else:
            check(len(units)==1 and units[0]!='<NOT_RECORDED>',f'Unresolved units for itemid {i}: {units}')
            target=units[0]; note='Source native unit preserved'
        rows.append({'feature_order':j+1,'itemid':i,'feature_name':labs[str(i)],'target_unit':target,
          'source_units':'|'.join(units),'value_column':f'value_{i}','indicator_column':f'indicator_{i}',
          'indicator_definition':'0=missing before imputation; 1=observed (official Symile convention)',
          'allowed_range_rule':'train_observed_quantiles_after_unit_harmonization',
          'allowed_lower_quantile':QLOW,'allowed_upper_quantile':QHIGH,
          'range_fit_step':52,'raw_admissibility':'finite numeric; null retained as internal missingness',
          'range_note':'Model clipping range, NOT a clinical normal/reference interval; numeric bounds in labs_clipping.json',
          'unit_note':note})
    d=pd.DataFrame(rows); check(d.itemid.is_unique and d.feature_name.is_unique and d.feature_order.is_unique,'Nonunique dictionary')
    csv(OUT/'labs_feature_dictionary.csv',d)
    save_json(AUD/'implementation_sources.json',{'official_feature_source':str(CONSTANTS.relative_to(ROOT)),'constants_sha256':sha(CONSTANTS),'official_indicator_source':str(OFFICIAL_TENSORS.relative_to(ROOT)),'indicator_source_sha256':sha(OFFICIAL_TENSORS),'official_repository':'https://github.com/rajesh-lab/symile','mimic_labevents':'https://mimic.mit.edu/docs/iv/modules/hosp/labevents.html','mchc_definition':'https://loinc.org/786-4/','inr_definition':'https://loinc.org/6301-6/','mimic_mchc_code':'https://github.com/MIT-LCP/mimic-code/blob/main/mimic-iv/concepts/measurement/complete_blood_count.sql'})
    train=s[s.split.eq('train')].groupby('itemid').valuenum.agg(['count','nunique'])
    check(len(train)==50 and train['count'].min()>0 and train['nunique'].gt(1).all(),'Missing or constant train feature')
    accept(49,h,['labs_feature_dictionary.csv','audit/implementation_sources.json'],
        features=50,rows=len(c),selected_observed_values=len(s),train_min_observed=int(train['count'].min()),
        source_scan=load('audit/labs_source_scan.json'),range_rule=f'train Q{QLOW} to Q{QHIGH}; numeric fitting only at step 52',
        unresolved_physical_unit_features=[50934,50947,51678],
        small_issues=['Old apply_patch executable path changed after application update; located current executable and reran successfully.',
                      'Initial hash sidecar lookup used .parquet.sha256; resolved actual cohort_index_v1.sha256 before processing.',
                      'H/L/I have no recorded physical unit; locked native_unspecified without inventing a unit.'])

def step50(c,h,labs,ids):
    x=window(h); d=dictionary(); s=selected(c)
    # Verify MCHC scale against matched-specimen Hgb/Hct, without using labels.
    z=x[x.itemid.isin([51221,51222,51249])].copy()
    g=z.groupby(['hadm_id','specimen_id','itemid']).valuenum
    unique_keys=g.nunique().le(1)
    safe=unique_keys[unique_keys].index
    z=z.set_index(['hadm_id','specimen_id','itemid']).loc[safe].reset_index()
    z=z.drop_duplicates(['hadm_id','specimen_id','itemid'])
    p=z.pivot(index=['hadm_id','specimen_id'],columns='itemid',values='valuenum').dropna()
    u=z[z.itemid.eq(51249)].set_index(['hadm_id','specimen_id']).source_unit
    p['source_unit']=u.reindex(p.index); p['formula']=100*p[51222]/p[51221]
    p=p[np.isfinite(p.formula)&p.formula.gt(0)]
    p['absolute_difference']=(p[51249]-p.formula).abs()
    summaries=[]
    for unit,t in p.groupby('source_unit'):
        md=float(t.absolute_difference.median())
        check(len(t)>100 and md<0.2,'MCHC unit-scale confirmation failed')
        summaries.append({'unit':unit,'matched_specimens':len(t),'median_absolute_difference_g_dL':md,
          'max_absolute_difference_g_dL':float(t.absolute_difference.max()),
          'above_0_5_difference':int(t.absolute_difference.gt(.5).sum())})
    check({t['unit'] for t in summaries}=={'%','g/dL'},'Missing MCHC unit group verification')
    csv(AUD/'mchc_unit_formula_audit.csv',pd.DataFrame(summaries))
    rows=[]
    for r in d.to_dict('records'):
        i=r['itemid']
        for unit,t in x[x.itemid.eq(i)].groupby('source_unit'):
            nselected=int((s.itemid.eq(i)&s.valueuom.fillna('<NOT_RECORDED>').eq(unit)).sum())
            rows.append({'itemid':i,'feature_name':r['feature_name'],'source_unit':unit,'target_unit':r['target_unit'],
              'multiplier':1.0,'offset':0.0,'window_numeric_count':len(t),'selected_primary_count':nselected,
              'conversion_formula':'target = source * 1 + 0','decision':r['unit_note'],'status':'RESOLVED',
              'unit_evidence_limit':'physical unit not supplied' if i in (50934,50947,51678) else ''})
    conv=pd.DataFrame(rows)
    check(conv[['itemid','source_unit']].duplicated().sum()==0,'Duplicate conversion key')
    x=x.merge(conv[['itemid','source_unit','target_unit','multiplier','offset']],on=['itemid','source_unit'],validate='many_to_one')
    x['harmonized_value']=x.valuenum*x.multiplier+x.offset
    check(len(x)==int(conv.window_numeric_count.sum()) and np.isfinite(x.harmonized_value).all(),'Unit coverage/finite failure')
    csv(OUT/'labs_unit_conversion.csv',conv); x.to_parquet(AUD/'labs_window_harmonized.parquet',index=False)
    accept(50,h,['labs_unit_conversion.csv','audit/mchc_unit_formula_audit.csv','audit/labs_window_harmonized.parquet'],
        conversion_rows=len(conv),unmapped_unit_rows=0,remaining_unit_conflicts=0,
        mchc_percent_primary_values=int(conv.loc[conv.itemid.eq(51249)&conv.source_unit.eq('%'),'selected_primary_count'].sum()),
        mchc_formula_check=summaries,physical_unit_not_supplied_features=[50934,50947,51678],
        small_issues=['MCHC %/g/dL labels mapped to g/dL with factor 1, supported by official raw-valuenum route and matched-specimen formula. This is dataset-specific label harmonization.',
                      'INR missing unit labeled dimensionless 1. H/L/I retained native unspecified scale; physical-unit documentation remains unavailable.'])

def step51(c,h,labs,ids):
    x=pd.read_parquet(AUD/'labs_window_harmonized.parquet')
    check(not x.duplicated(['hadm_id','labevent_id']).any(),'Repeated raw labevent key')
    x=x.sort_values(KEY+['charttime','labevent_id'],kind='stable')
    b=x.drop_duplicates(KEY,keep='first').copy()
    group=x.groupby(KEY)
    counts=group.size().rename('candidate_count')
    times=x.groupby(KEY+['charttime']).size()
    same_extra=(times-1).clip(lower=0).groupby(level=KEY).sum().rename('same_time_extra_rows')
    conflict=x.groupby(KEY+['charttime']).harmonized_value.nunique().gt(1).groupby(level=KEY).sum().rename('conflicting_time_groups')
    earliest=x.merge(b[KEY+['charttime']],on=KEY+['charttime'],validate='many_to_one')
    et=earliest.groupby(KEY).agg(earliest_time_rows=('labevent_id','size'),earliest_distinct_values=('harmonized_value','nunique'))
    b=b.merge(counts,on=KEY,validate='one_to_one').merge(same_extra,on=KEY).merge(conflict,on=KEY).merge(et,on=KEY)
    s=selected(c)
    a=b[KEY+['labevent_id','valuenum','charttime','candidate_count']].merge(s[KEY+['labevent_id','valuenum','charttime','candidate_count']],on=KEY,suffixes=('_new','_u04'),validate='one_to_one')
    check(len(a)==len(s)==len(b),'U04 Labs key set changed')
    for col in ['labevent_id','valuenum','charttime','candidate_count']:
        check(a[f'{col}_new'].eq(a[f'{col}_u04']).all(),f'Source re-read disagrees with U04 {col}; stop before later steps')
    b=b.merge(c[['sample_id','subject_id','hadm_id','split']],on=['subject_id','hadm_id'],validate='many_to_one')
    b['selection_rule']='earliest nonnull numeric charttime in inclusive 0-24h; tie = smallest labevent_id'
    b['decision']=np.where(b.earliest_distinct_values.gt(1),'earliest conflicting tie: minimum labevent_id',np.where(b.candidate_count.gt(1),'earliest retained; other measurements not used','single numeric value'))
    log=c[['sample_id','subject_id','hadm_id','split']].merge(pd.DataFrame({'itemid':ids}),how='cross')
    fields=['itemid','hadm_id','labevent_id','charttime','hours_from_admit','value','valuenum','source_unit','target_unit','harmonized_value','candidate_count','same_time_extra_rows','conflicting_time_groups','earliest_time_rows','earliest_distinct_values','selection_rule','decision']
    log=log.merge(b[fields],on=KEY,how='left',validate='one_to_one')
    for col in ['candidate_count','same_time_extra_rows','conflicting_time_groups','earliest_time_rows','earliest_distinct_values']:
        log[col]=log[col].fillna(0).astype(int)
    log['selection_rule']=log.selection_rule.fillna('no nonnull numeric value in 0-24h')
    log['decision']=log.decision.fillna('internal feature missing; preserve admission')
    check(len(log)==len(c)*50 and not log.duplicated(KEY).any(),'Labs primary key uniqueness failed')
    b.to_parquet(AUD/'labs_selected_harmonized.parquet',index=False); csv(OUT/'labs_duplicate_log.csv',log)
    accept(51,h,['labs_duplicate_log.csv','audit/labs_selected_harmonized.parquet'],
        admission_feature_slots=len(log),primary_values=len(b),missing_slots=int(log.candidate_count.eq(0).sum()),
        repeated_measurement_pairs=int(b.candidate_count.gt(1).sum()),
        same_time_duplicate_pairs=int(b.same_time_extra_rows.gt(0).sum()),
        conflicting_earliest_pairs=int(b.earliest_distinct_values.gt(1).sum()),
        source_selection_disagreements=0,outside_window=0,
        small_issues=['Repeated/same-time values resolved using the existing U04 earliest charttime then minimum labevent_id rule; no averaging or outcome-based selection.'])

def clipped(raw):
    p=load('labs_clipping.json')
    lo=np.array([r['lower_bound'] for r in p['features']],dtype=float)
    hi=np.array([r['upper_bound'] for r in p['features']],dtype=float)
    return np.clip(raw,lo,hi)

def step52(c,h,labs,ids):
    x=raw_matrix(c,ids); train=c.split.eq('train').to_numpy(); tx=x[train]
    check((~np.isnan(tx)).sum(axis=0).min()>0,'All-missing train feature: cannot fit quantiles')
    bounds=np.nanquantile(tx,[QLOW,QHIGH],axis=0,method='linear')
    check(np.isfinite(bounds).all() and (bounds[0]<bounds[1]).all(),'Nonfinite or collapsed training clipping boundary')
    rows=[]; totals={}
    for j,i in enumerate(ids):
        lo,hi=map(float,bounds[:,j]); splits={}
        for split in ['train','validation','test']:
            v=x[c.split.eq(split).to_numpy(),j]; valid=v[~np.isnan(v)]; after=np.clip(valid,lo,hi)
            below=int((valid<lo).sum()); above=int((valid>hi).sum())
            splits[split]={'rows':len(v),'observed':len(valid),'missing':int(np.isnan(v).sum()),
                'below_before':below,'above_before':above,'clipped_count':below+above,
                'outside_after':int(((after<lo)|(after>hi)).sum()),
                'observed_min_before':float(valid.min()),'observed_max_before':float(valid.max()),
                'observed_min_after':float(after.min()),'observed_max_after':float(after.max())}
            totals[split]=totals.get(split,0)+below+above
        rows.append({'feature_order':j+1,'itemid':i,'name':labs[str(i)],
            'lower_bound':lo,'upper_bound':hi,'train_observed_count':int((~np.isnan(tx[:,j])).sum()),'splits':splits})
    p={'cohort_sha256':h,'fit_split':'train','fit_admissions':int(train.sum()),'validation_test_fit_admissions':0,
       'quantile_lower':QLOW,'quantile_upper':QHIGH,'quantile_method':'numpy.nanquantile(method=linear)',
       'rule_fixed_at_step':49,'feature_itemids':ids,'features':rows,'clipped_counts':totals,
       'fitted_on':'harmonized earliest observed values only, before imputation',
       'purpose':'Model outlier truncation, not clinical normal ranges; raw source values retained'}
    save_json(OUT/'labs_clipping.json',p)
    check(np.array_equal(np.isnan(x),np.isnan(clipped(x))),'Clipping changed missingness')
    accept(52,h,['labs_clipping.json'],features=50,fit_admissions=int(train.sum()),
        validation_test_fit_admissions=0,clipped_counts=totals,outside_after=0,
        small_issues=['Protocol does not specify quantile percentages; 0.5%/99.5% were fixed at step 49 and fitted on train only.'])

def step53(c,h,labs,ids):
    import sklearn
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    raw=raw_matrix(c,ids); x=clipped(raw); train=c.split.eq('train').to_numpy()
    pipe=Pipeline([('imputer',SimpleImputer(strategy='median',keep_empty_features=True)),
                   ('scaler',StandardScaler())])
    pipe.fit(x[train])
    imp=pipe.named_steps['imputer']; scaler=pipe.named_steps['scaler']
    check(np.isfinite(imp.statistics_).all() and (scaler.var_>0).all(),'Degenerate/nonfinite train feature after clipping')
    # Independent direct moment reconstruction for the prescribed train-only parameters.
    med=np.nanmedian(x[train],axis=0); filled=np.where(np.isnan(x[train]),med,x[train])
    np.testing.assert_allclose(imp.statistics_,med,rtol=0,atol=0)
    np.testing.assert_allclose(scaler.mean_,filled.mean(axis=0),rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(scaler.var_,filled.var(axis=0),rtol=1e-12,atol=1e-12)
    with (OUT/'labs_scaler.pkl').open('wb') as f:
        pickle.dump({'pipeline':pipe,'feature_itemids':ids,'cohort_sha256':h,
            'clipping_sha256':sha(OUT/'labs_clipping.json'),'fit_split':'train'},f,protocol=5)
    with (OUT/'labs_scaler.pkl').open('rb') as f: saved=pickle.load(f)
    z=pipe.transform(x)
    np.testing.assert_array_equal(z,saved['pipeline'].transform(x))
    check(z.shape==(len(c),50) and np.isfinite(z).all(),'Invalid standardized matrix')
    sources={}
    for cls in [SimpleImputer,StandardScaler]:
        path=Path(inspect.getfile(cls))
        sources[cls.__name__]={'version':sklearn.__version__,'installed_source':str(path),'source_sha256':sha(path),
          'url':f'https://scikit-learn.org/1.7/modules/generated/{cls.__module__.split("._")[0]}.{cls.__name__}.html'}
    stats={'cohort_sha256':h,'fit_split':'train','fit_admissions':int(train.sum()),
        'fit_subjects':int(c.loc[train,'subject_id'].nunique()),'validation_test_fit_admissions':0,
        'fit_sample_ids_sha256':hashlib.sha256('\n'.join(c.loc[train,'sample_id']).encode()).hexdigest(),
        'pipeline_order':['unit harmonization','earliest numeric selection','train quantile clipping','train median imputation','train imputed mean/std standardization'],
        'ddof':0,'statistics_scope':'train only; mean/std computed AFTER median imputation',
        'feature_itemids':ids,'features':[{'feature_order':j+1,'itemid':i,'name':labs[str(i)],
            'train_observed':int((~np.isnan(raw[train,j])).sum()),'median_after_clipping':float(imp.statistics_[j]),
            'mean_after_imputation':float(scaler.mean_[j]),'variance_after_imputation':float(scaler.var_[j]),
            'std_after_imputation':float(scaler.scale_[j])} for j,i in enumerate(ids)],
        'implementations':sources,'reload_exact_match':True}
    save_json(OUT/'stats.json',stats)
    accept(53,h,['labs_scaler.pkl','stats.json'],features=50,fit_admissions=int(train.sum()),
        validation_test_fit_admissions=0,train_mean_max_abs=float(np.abs(z[train].mean(axis=0)).max()),
        train_std_max_error=float(np.abs(z[train].std(axis=0)-1).max()),reload_exact_match=True,
        small_issues=['Official release percentile features/statistics are not reused because U07 prescribes fresh train-only median and z-score preprocessing.'])

def step54(c,h,labs,ids):
    raw=raw_matrix(c,ids)
    with (OUT/'labs_scaler.pkl').open('rb') as f: obj=pickle.load(f)
    check(obj['feature_itemids']==ids and obj['cohort_sha256']==h and obj['clipping_sha256']==sha(OUT/'labs_clipping.json'),'Scaler provenance mismatch')
    values=obj['pipeline'].transform(clipped(raw)).astype(np.float32)
    # Reuse the official Symile semantics: pd.isna -> 0, otherwise -> 1.
    indicators=(~pd.isna(raw)).astype(np.uint8)
    d=dictionary(); cols=d.value_column.tolist()+d.indicator_column.tolist()
    indexcols=['sample_id','subject_id','hadm_id','split','hospital_expire_flag']
    frame=pd.DataFrame(np.concatenate([values,indicators.astype(np.float32)],axis=1),
        columns=cols,index=pd.MultiIndex.from_frame(c[indexcols]))
    for k in d.indicator_column: frame[k]=frame[k].astype(np.uint8)
    frame.to_parquet(OUT/'labs_features_v1.parquet',index=True)
    rt=pd.read_parquet(OUT/'labs_features_v1.parquet')
    pd.testing.assert_frame_equal(frame,rt,check_exact=True)
    check(rt.shape==(len(c),100),'Final feature dimension not 100')
    check(np.array_equal(rt[d.indicator_column].to_numpy(),~np.isnan(raw)),'Indicator alignment failure')
    check((indicators.sum(axis=1)>0).all(),'Entire Labs modality missing in complete-reference cohort')
    accept(54,h,['labs_features_v1.parquet'],rows=len(c),model_feature_dim=100,value_dim=50,indicator_dim=50,
        observed_indicator_ones=int(indicators.sum()),missing_indicator_zeros=int((indicators==0).sum()),
        complete_labs_modality_missing_rows=0,feature_columns=cols,index_metadata_fields=indexcols,
        small_issues=['Official missing indicators encode missing=0/present=1, opposite to some libraries; explicitly locked and checked. Index IDs, split and label are metadata, not model features.'])

def step55(c,h,labs,ids):
    import scipy
    from scipy.stats import ks_2samp, fisher_exact, false_discovery_control
    raw=raw_matrix(c,ids); clip=load('labs_clipping.json'); rows=[]
    tr=c.split.eq('train').to_numpy()
    for split in ['validation','test']:
        mask=c.split.eq(split).to_numpy()
        for j,i in enumerate(ids):
            a0,b0=raw[tr,j],raw[mask,j]; a,b=a0[np.isfinite(a0)],b0[np.isfinite(b0)]
            lo,hi=clip['features'][j]['lower_bound'],clip['features'][j]['upper_bound']
            na,nb=len(a0)-len(a),len(b0)-len(b)
            ea,eb=int(((a<lo)|(a>hi)).sum()),int(((b<lo)|(b>hi)).sum())
            ks=ks_2samp(a,b,method='asymp')
            mp=float(fisher_exact([[na,len(a)],[nb,len(b)]]).pvalue)
            ep=float(fisher_exact([[ea,len(a)-ea],[eb,len(b)-eb]]).pvalue)
            rows.append({'itemid':i,'feature_name':labs[str(i)],'comparison':f'train_vs_{split}',
                'train_n':len(a0),'other_n':len(b0),'train_observed':len(a),'other_observed':len(b),
                'train_missing_rate':na/len(a0),'other_missing_rate':nb/len(b0),
                'missing_rate_difference':nb/len(b0)-na/len(a0),
                'train_mean_observed':float(a.mean()),'other_mean_observed':float(b.mean()),
                'train_std_observed':float(a.std()),'other_std_observed':float(b.std()),
                'train_median_observed':float(np.median(a)),'other_median_observed':float(np.median(b)),
                'train_q25':float(np.quantile(a,.25)),'train_q75':float(np.quantile(a,.75)),
                'other_q25':float(np.quantile(b,.25)),'other_q75':float(np.quantile(b,.75)),
                'train_min':float(a.min()),'train_max':float(a.max()),
                'other_min':float(b.min()),'other_max':float(b.max()),
                'train_extreme_count':ea,'other_extreme_count':eb,'train_extreme_rate':ea/len(a),'other_extreme_rate':eb/len(b),
                'ks_statistic':float(ks.statistic),'distribution_p':float(ks.pvalue),'missingness_p':mp,'extreme_p':ep})
    df=pd.DataFrame(rows); pcols=['distribution_p','missingness_p','extreme_p']; qcols=['distribution_q','missingness_q','extreme_q']
    p=df[pcols].to_numpy()
    check(np.isfinite(p).all(),'Uncomputable split-shift test')
    df[qcols]=false_discovery_control(p.ravel(),method='bh').reshape(p.shape)
    df['risk_flag']=df[qcols].lt(.05).any(axis=1)
    df['risk_reasons']=df.apply(lambda r:'|'.join(q.replace('_q','') for q in qcols if r[q]<.05),axis=1)
    df['decision']=np.where(df.risk_flag,'register risk; preserve fixed split and train-fitted preprocessing','no adjusted significance')
    df['test_scope']='Exploratory admission-level screening, BH across 300 tests, q<0.05; not patient-cluster-adjusted inference'
    csv(OUT/'labs_split_shift.csv',df)
    risks=df[df.risk_flag]
    save_json(AUD/'labs_risk_list.json',{'cohort_sha256':h,'step':55,'screening_rule':'any BH-adjusted q<0.05 across 300 tests',
       'risk_comparisons':len(risks),'unique_features':int(risks.itemid.nunique()),
       'items':risks[['itemid','feature_name','comparison','risk_reasons','distribution_q','missingness_q','extreme_q','missing_rate_difference']].to_dict('records'),
       'decision':'Document risks only; do not refit, resplit, drop features or admissions based on validation/test.',
       'limitation':'Repeated admissions are correlated; p/q values are exploratory, not cluster-adjusted significance claims.',
       'scipy_version':scipy.__version__})
    accept(55,h,['labs_split_shift.csv','audit/labs_risk_list.json'],comparisons=100,adjusted_tests=300,
        significant_comparisons=len(risks),significant_features=int(risks.itemid.nunique()),
        risk_itemids=sorted(map(int,risks.itemid.unique())),split_or_parameters_changed=False,
        small_issues=['Significant distribution/missingness/extreme differences are recorded in the risk list, not used to change preprocessing. Exploratory tests do not adjust for within-patient admission correlation.'])

def step56(c,h,labs,ids,*,cohort_path=None):
    import torch, psutil
    from torch.utils.data import DataLoader, TensorDataset
    started=time.perf_counter(); frame=pd.read_parquet(OUT/'labs_features_v1.parquet'); d=dictionary()
    cols=d.value_column.tolist()+d.indicator_column.tolist()
    check(frame.columns.tolist()==cols and frame.shape==(len(c),100),'Parquet dimensions/order changed')
    mi=frame.index.to_frame(index=False)
    expected=c[['sample_id','subject_id','hadm_id','split','hospital_expire_flag']].reset_index(drop=True)
    pd.testing.assert_frame_equal(mi,expected,check_dtype=False,check_exact=True)
    raw=raw_matrix(c,ids)
    with (OUT/'labs_scaler.pkl').open('rb') as f: obj=pickle.load(f)
    check(obj['cohort_sha256']==h and obj['feature_itemids']==ids,'Scaler mismatch')
    reference=obj['pipeline'].transform(clipped(raw)).astype(np.float32)
    indicators=(~np.isnan(raw)).astype(np.float32)
    arr=frame.to_numpy(dtype=np.float32); check(np.isfinite(arr).all(),'Nonfinite model feature')
    splits=[]; observed=0; process=psutil.Process(); peak=process.memory_info().rss
    for split in ['train','validation','test']:
        pos=np.flatnonzero(c.split.eq(split).to_numpy())
        ds=TensorDataset(torch.from_numpy(arr[pos]),torch.from_numpy(c.hospital_expire_flag.to_numpy(dtype=np.int64)[pos]),torch.from_numpy(pos))
        loader=DataLoader(ds,batch_size=128,shuffle=False,num_workers=0)
        st=time.perf_counter(); seen=0
        for values,labels,index in loader:
            idx=index.numpy(); a=values.numpy()
            check(a.shape==(len(idx),100) and np.isfinite(a).all(),'Batch dimension/finite failure')
            np.testing.assert_array_equal(a[:,:50],reference[idx])
            np.testing.assert_array_equal(a[:,50:],indicators[idx])
            np.testing.assert_array_equal(labels.numpy(),c.hospital_expire_flag.to_numpy()[idx])
            check(np.isin(a[:,50:],[0,1]).all(),'Nonbinary indicators')
            seen+=len(idx); observed+=len(idx); peak=max(peak,process.memory_info().rss)
        sec=time.perf_counter()-st; check(seen==len(pos),'Incomplete split epoch')
        splits.append({'split':split,'rows':seen,'seconds':sec,'samples_per_second':seen/sec,
            'value_min':float(arr[pos,:50].min()),'value_max':float(arr[pos,:50].max())})
    check(observed==len(c),'Full cohort not traversed')
    # Check all prior required artifacts against accepted hashes, not just existence.
    for step in range(49,56):
        g=load(f'step{step}_acceptance.json')
        check(g['status']=='PASS' and g['cohort_sha256']==h,'Prior acceptance mismatch')
        for f,v in g['output_hashes'].items(): check(sha(OUT/f)==v,f'Artifact changed: {f}')
    inventory=pd.read_csv(ROOT/'01_inventory/raw_hashes.csv')
    expected_raw=inventory.loc[inventory.relative_path.eq('labevents.csv.gz'),'sha256'].item()
    check(sha(RAW/'labevents.csv.gz')==expected_raw,'Original Labs hash changed')
    check(sha(cohort_path or ROOT/'02_cohort/cohort_index_v1.parquet')==h,'Frozen cohort changed during U07')
    report={'step':56,'status':'PASS','rows':observed,'dimension':100,'read_errors':0,'nan_inf':0,
        'dimension_drift':0,'indicator_mismatches':0,'index_mismatches':0,'label_mismatches':0,
        'serialized_transform_exact_match':True,'raw_hash_matches_u02':True,'cohort_sha256':h,
        'splits':splits,'peak_process_rss_MiB':peak/(1024**2),'total_seconds_including_validation':time.perf_counter()-started,
        'speed_scope':'In-memory DataLoader traversal after Parquet read, not training speed or disk throughput',
        'model_updates':0,'batch_size':128,'num_workers':0}
    (OUT/'labs_loader_audit.log').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    accept(56,h,['labs_loader_audit.log'],**{k:v for k,v in report.items() if k not in ['step','status','cohort_sha256']})

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--step',type=int,choices=range(49,57),required=True)
    args=parser.parse_args(); c,h,labs,ids=context(); previous(args.step,h)
    try: globals()[f'step{args.step}'](c,h,labs,ids)
    except Exception as exc:
        save_json(OUT/f'step{args.step}_failure.json',{'step':args.step,'status':'FAIL','error':repr(exc),'cohort_sha256':h,'later_steps_not_authorized_until_resolved':True})
        raise

if __name__=='__main__': main()
