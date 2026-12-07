"""Recompute supplied aggregate statistics and render figures."""
from pathlib import Path
import argparse, os, subprocess, sys
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=Path('outputs'))
    ap.add_argument('--calibration-bins',type=Path,help='Authorized external risk_bins_15.csv; optional')
    ap.add_argument('--no-figures',action='store_true')
    a=ap.parse_args(); out=a.output.resolve()
    if out.exists() or out==P or P.is_relative_to(out):
        ap.error('Choose a new output directory')
    out.mkdir(parents=True); tables=out/'tables'; tables.mkdir()
    completed = []
    def check(name,count,err=0.0):
        completed.append(name)
        print(f'{name}: {count} rows matched')
    def compare(calc, reference, keys, pairs, filename, tolerance=2e-10):
        for frame in [calc,reference]:
            for k in keys: frame[k]=frame[k].astype(str)
        z=calc.merge(reference,on=keys,how='outer',suffixes=('_recomputed','_saved'),indicator=True)
        if (z['_merge']!='both').any():
            raise AssertionError(f'{filename}: group mismatch: '+str(z[z['_merge']!='both'][keys].head().to_dict('records')))
        error=0.
        for left,right in pairs:
            lc=left+'_recomputed' if left in reference else left
            rc=right+'_saved' if right in calc else right
            x=pd.to_numeric(z[lc],errors='coerce').to_numpy(); y=pd.to_numeric(z[rc],errors='coerce').to_numpy()
            if not np.allclose(x,y,rtol=1e-8,atol=tolerance,equal_nan=True):
                ix=np.where(~np.isclose(x,y,rtol=1e-8,atol=tolerance,equal_nan=True))[0]
                raise AssertionError(f'{filename}: {left} disagreement: '+str(z.iloc[ix[:3]][keys+[lc,rc]].to_dict('records')))
            finite=np.isfinite(x)&np.isfinite(y)
            if finite.any():error=max(error,float(np.abs(x[finite]-y[finite]).max()))
        calc.to_csv(tables/filename,index=False,float_format='%.17g');check(filename,len(calc),error)
    def long_summary(path,keys):
        d=pd.read_csv(path,dtype={'mask':str,'condition':str})
        return d.groupby(keys,dropna=False).value.agg(['mean','std','count']).reset_index(),d
    try:
        # Table 5 derives from per-seed aggregate scores.
        calc,raw=long_summary(P/'results/observed/statistics/Table_A32_per_seed_actual_mask_metrics.csv',['scope','mask','metric'])
        constants=pd.read_csv(P/'results/observed/statistics/constant_risk_Brier_references.csv',dtype={'mask':str})
        brier=raw[raw.metric=='Brier'].merge(constants[['scope','mask','retrospective_constant_Brier','fixed_development_Brier']],on=['scope','mask'])
        additions=[]
        for metric,column in [('Brier_minus_retrospective_constant','retrospective_constant_Brier'),('Brier_minus_fixed_development','fixed_development_Brier')]:
            delta=brier.copy();delta['value']=delta['value']-delta[column];delta['metric']=metric;additions.append(delta[raw.columns])
        allraw=pd.concat([raw]+additions,ignore_index=True)
        calc=allraw.groupby(['scope','mask','metric'],dropna=False).value.agg(['mean','std','count']).reset_index()
        ref=pd.read_csv(P/'results/observed/statistics/Table5_actual_mask_results.csv',dtype={'mask':str})
        calc=calc.merge(ref[['scope','mask','metric']].drop_duplicates(),on=['scope','mask','metric'],how='inner')
        compare(calc,ref,['scope','mask','metric'],[('mean','mean'),('std','sd')],'observed_summary.csv')

        # Weighted model seeds and paired comparisons.
        d=pd.read_csv(P/'results/weighted/metrics_each_seed.csv',dtype={'condition':str})
        ref=pd.read_csv(P/'results/weighted/metrics_mean_sd_patient_ci.csv',dtype={'condition':str})
        metrics=[c for c in ref.metric.unique() if c in d]
        long=d.melt(id_vars=['model_id','condition','seed'],value_vars=metrics,var_name='metric',value_name='value')
        calc=long.groupby(['model_id','condition','metric'],dropna=False).value.agg(['mean','std','count']).reset_index()
        compare(calc,ref[ref.metric.isin(metrics)],['model_id','condition','metric'],[('mean','mean_5_seeds'),('std','sample_SD')],'weighted_summary.csv')

        # Observed-input recalibration: repeated uncertainty rows share point estimates.
        calc,raw=long_summary(P/'results/calibration/per_seed_metrics.csv',['mask','method','metric'])
        ref=pd.read_csv(P/'results/calibration/observed_Table_A34_summary.csv',dtype={'mask':str})
        pointref=ref[['mask','method','metric','mean5','sd5']].drop_duplicates()
        compare(calc,pointref,['mask','method','metric'],[('mean','mean5'),('std','sd5')],'calibration_summary.csv')

        # Stress: model-seed summaries then variation over the ten frozen allocations.
        calc,raw=long_summary(P/'results/weighted/Table_A35_each_model_seed.csv',['model','mask_seed','rate','metric'])
        ref=pd.read_csv(P/'results/weighted/Table_A35_each_allocation.csv')
        compare(calc,ref,['model','mask_seed','rate','metric'],[('mean','mean'),('std','sd')],'pressure_summary.csv')
        ten=calc[calc.mask_seed.astype(str)!='20260904']
        if not (ten.groupby(['model','rate','metric']).size()==10).all():raise AssertionError('Expected ten additional saved allocations')
        varying=ten.groupby(['model','rate','metric'],dropna=False)['mean'].agg(mask_mean='mean',mask_sd='std',mask_min='min',mask_max='max').reset_index()
        ref=pd.read_csv(P/'results/weighted/Table_A35_mask_variability.csv')
        compare(varying,ref,['model','rate','metric'],[(k,k)for k in ['mask_mean','mask_sd','mask_min','mask_max']],'allocation_summary.csv')

        # Count-derived mortality and fixed-risk Brier algebra.
        countpaths=[P/'results/observed/statistics/Table5_actual_mask_counts.csv',P/'results/case_mix/statistics/group_counts.csv']
        for path in countpaths:
            d=pd.read_csv(path); valid=d.admissions>0; x=d.loc[valid,'deaths']/d.loc[valid,'admissions'];y=d.loc[valid,'mortality']
            if not np.allclose(x,y,atol=1e-12):raise AssertionError(path.name+' mortality mismatch')
            d['recomputed_mortality']=d.deaths/d.admissions.replace(0,np.nan)
            d.to_csv(tables/(path.stem+'_recomputed.csv'),index=False)
            check(path.name+' mortality',int(valid.sum()),float(np.max(np.abs(x-y))))
        if not a.no_figures:
            figures=out/'figures'; figures.mkdir()
            env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1'
            env['MPLCONFIGDIR']=str(out/'plotting_cache')
            env['TOPIC1_FIGURE_OUTPUT']=str(figures)
            names = ['figure_1a.py','figure_1b.py','figure_4.py','figure_5.py']
            if a.calibration_bins:
                if not a.calibration_bins.is_file():
                    raise FileNotFoundError(a.calibration_bins)
                env['TOPIC1_CALIBRATION_BINS'] = str(a.calibration_bins.resolve())
                names.append('calibration.py')
            for name in names:
                p=subprocess.run([sys.executable,'-B',str(P/'scripts/figures'/name)],cwd=out,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
                (out/(Path(name).stem+'.log')).write_text(p.stdout+'\n'+p.stderr,encoding='utf-8')
                if p.returncode: raise RuntimeError(name+' failed; inspect output log')
                print(f'Rendered {name}')
    except Exception:
        raise
    print(f'Completed {len(completed)} aggregate comparisons. Output: {out}')

if __name__=='__main__': main()
