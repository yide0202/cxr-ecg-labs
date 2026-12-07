"""Step39: descriptive statistics only; no fitted transform parameters."""
import json
import numpy as np
import pandas as pd
from src.data.cxr_reader import ROOT,OUT,imagenet_constants

def main():
    assert json.loads((OUT/'step38_acceptance.json').read_text())['status']=='PASS'
    idx=pd.read_csv(OUT/'cxr_processed_index.csv');q=pd.read_csv(OUT/'cxr_quality_flags.csv')
    cohort=pd.read_parquet(ROOT/'02_cohort/cohort_index_v1.parquet')
    assert idx.sample_id.tolist()==cohort.sample_id.tolist()
    arr=np.load(OUT/'cxr_224.npy',mmap_mode='r',allow_pickle=False)
    mean,std=[np.asarray(a,dtype=np.float32)[None,:,None,None] for a in imagenet_constants()]
    stats={}
    for split in ['train','validation','test']:
        ids=np.flatnonzero(idx.split.to_numpy()==split)
        assert len(ids)==int((cohort.split==split).sum())
        mn,mx,pmn,pmx=np.inf,-np.inf,np.inf,-np.inf
        sums=np.zeros(3,dtype=np.float64);sumsq=np.zeros(3,dtype=np.float64);n=0
        for start in range(0,len(ids),32):
            x=np.array(arr[idx.iloc[ids[start:start+32]].processed_row.to_numpy()],copy=True)
            if not np.isfinite(x).all():raise RuntimeError('Nonfinite processed pixels')
            p=x*std+mean
            mn=min(mn,float(x.min()));mx=max(mx,float(x.max()))
            pmn=min(pmn,float(p.min()));pmx=max(pmx,float(p.max()))
            sums+=x.sum(axis=(0,2,3),dtype=np.float64)
            sumsq+=np.square(x.astype(np.float64)).sum(axis=(0,2,3))
            n+=len(x)*224*224
        z=idx.iloc[ids]; views=z.view_position.value_counts().to_dict()
        stats[split]=dict(count=len(ids),normalized_min=mn,normalized_max=mx,pixel_min=pmn,pixel_max=pmx,
            channel_mean=(sums/n).tolist(),channel_std=np.sqrt(np.maximum(0,sumsq/n-(sums/n)**2)).tolist(),
            views=views,view_proportions={k:v/len(ids) for k,v in views.items()},
            flagged_count=int((z['flags']!='NONE').sum()),flagged_rate=float((z['flags']!='NONE').mean()),
            quality_failure_count=int((~z.quality_pass).sum()),online_augmentation=(split=='train'))
        print(split,json.dumps(stats[split]),flush=True)
    assert (idx.loc[idx.split!='train','online_transform']=='cxr_val_transform_v1').all()
    assert (idx.stored_tensor_augmentation=='none_deterministic_base').all()
    out=dict(version='v1',count=len(idx),shape=[3,224,224],dtype='float32',splits=stats,
        overall_views=idx.view_position.value_counts().to_dict(),flagged_count=int((idx['flags']!='NONE').sum()),
        flagged_rate=float((idx['flags']!='NONE').mean()),fatal_quality_failure_count=int((~idx.quality_pass).sum()),
        orientation_unverified_count=len(idx),visual_reviewed_count=int((q.visual_review!='NOT_SAMPLED').sum()),
        normalization_parameters_source='official ImageNet constants; not fitted from any split',
        descriptive_statistics_only=True,validation_test_random_augmentation=False,
        limitation='Stored source train NPY contains historical random crop; validation/test source center cropped',
        status='PASS')
    (OUT/'cxr_statistics.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    (OUT/'step39_acceptance.json').write_text(json.dumps(dict(step=39,status='PASS',
        split_counts_match=True,no_validation_test_random_augmentation=True),indent=2),encoding='utf-8')
    print('STEP39 PASS',flush=True)

if __name__=='__main__':main()
