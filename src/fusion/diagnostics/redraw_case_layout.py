"""Layout-only revision from saved attribution arrays; no model is constructed."""
from common import *
from interpretation import plot_case

def main():
    step_pass(107)
    from final_test_data import _raw_manifest
    _raw_manifest(LOCK_SHA)
    manifest=read(ROOT/'07_analysis/interpretability/figure_manifest.json')
    figure_id='proposed_0651c0504255_111'
    chosen=[r for r in manifest['figures'] if r['figure_id']==figure_id]
    check(len(chosen)==1,'Figure target not unique')
    rec=chosen[0]
    attrs=pd.read_csv(ROOT/'07_analysis/interpretability/attribution_index.csv',dtype={'mask':str})
    row=attrs.loc[attrs.attribution_path==rec['data']].iloc[0]
    data_path=ROOT/rec['data'];before=sha(data_path)
    check(before==row.attribution_sha256,'Attribution data changed')
    cohort=pd.read_parquet(ROOT/'03_processed/test/cohort.parquet')
    ix=np.flatnonzero(cohort.sample_id_hash.to_numpy()==row.sample_id_hash)
    check(len(ix)==1 and int(cohort.iloc[ix[0]].hospital_expire_flag)==int(row.label),'Case alignment changed')
    raw=np.load(ROOT/'03_processed/test/cxr.npy',mmap_mode='r',allow_pickle=False)[ix[0]]
    labs=pd.read_csv(ROOT/'07_analysis/interpretability/labs_group_shap.csv',dtype={'mask':str})
    labs=labs.loc[(labs.sample_id_hash==row.sample_id_hash)&(labs.model==row.model)&(labs['mask']==row['mask'])].sort_values('feature_index')
    check(len(labs)==50,'Feature names missing')
    with np.load(data_path,allow_pickle=False) as saved:
        paths=plot_case('08_figures/u14/layout_v2/'+figure_id,raw,saved['cxr_gradcam'],
            saved['ecg_integrated_gradients'],saved['labs_group_shap'],labs.feature_name.tolist(),row['mask'],ecg_tick_bins=4)
    check(sha(data_path)==before,'Layout operation changed scientific data')
    rec['original_png']=rec['png'];rec['original_pdf']=rec['pdf']
    rec['png'],rec['pdf']=paths
    rec['layout_revision']='ECG horizontal tick density only; all saved attribution values, limits and panels unchanged'
    write_json('07_analysis/interpretability/figure_manifest_layout_v2.json',manifest)
    write_json('01_inventory/u14/case_layout_revision.json',{'status':'PASS','figure_id':figure_id,
        'problem':'ECG lead-bar horizontal tick text overlapped at report display size',
        'fix':'At most four locator intervals; redraw from existing attribution NPZ to new paths; retain original plots',
        'model_forward_calls':0,'attribution_sha256_unchanged':before,
        'new_files':{r:sha(ROOT/r) for r in paths}})
    print('CASE_LAYOUT_PASS',flush=True)

if __name__=='__main__':main()
