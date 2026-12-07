"""Step 34: metadata + deterministic pixel QC; no diagnostic interpretation."""
import json
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from src.data.cxr_reader import CXRReader, ROOT, OUT, SEED

def blank_band(g,axis,reverse=False):
    a=g if axis==0 else g.T
    if reverse: a=a[::-1]
    constant=(a.std(axis=1)<0.003)&((a.mean(axis=1)<0.03)|(a.mean(axis=1)>0.97))
    ix=np.flatnonzero(~constant)
    return int(ix[0] if len(ix) else len(a))

def main():
    r=CXRReader()
    meta=pd.read_csv(ROOT/'00_raw_readonly/mimic-cxr-2.0.0-metadata.csv.gz',low_memory=False)
    if meta.dicom_id.duplicated().any(): raise RuntimeError('Duplicate CXR metadata ID')
    meta=meta.set_index('dicom_id')
    records=[]
    for i,row in enumerate(r.rows):
        p=r.read(i,True); g=p.mean(axis=0)
        m=meta.loc[row['original_path'].rsplit('/',1)[-1].replace('.jpg','')]
        top,bottom,left,right=[blank_band(g,axis,rev) for axis,rev in [(0,False),(0,True),(1,False),(1,True)]]
        view_ok=m.ViewPosition==row['view_position'] and row['view_position'] in ['AP','PA']
        rows,cols=int(m.Rows),int(m.Columns)
        abnormal_size=rows<224 or cols<224 or max(rows,cols)/min(rows,cols)>3
        blank=float(g.std())<0.01
        border=max(top,bottom,left,right)>=32
        channel_error=float(np.max(np.abs(p-p[:1])))
        flags=[]
        if not view_ok: flags.append('VIEW_MISMATCH')
        if blank: flags.append('BLANK_OR_NEAR_CONSTANT')
        if abnormal_size: flags.append('UNUSUAL_ORIGINAL_DIMENSIONS')
        if border: flags.append('WIDE_BLANK_EDGE')
        if channel_error>2e-5: flags.append('RGB_CHANNEL_DISAGREEMENT')
        hard=not view_ok or blank or channel_error>2e-5
        records.append(dict(sample_id=row['sample_id'],hadm_id=row['hadm_id'],split=row['split'],
            view_position=row['view_position'],metadata_view=m.ViewPosition,view_match=view_ok,
            original_rows=rows,original_columns=cols,stored_shape='3x320x320',
            pixel_min=float(p.min()),pixel_max=float(p.max()),pixel_std=float(g.std()),
            grayscale_channel_max_error=channel_error,blank_top_px=top,blank_bottom_px=bottom,
            blank_left_px=left,blank_right_px=right,wide_blank_edge=border,
            orientation_status='NOT_VERIFIABLE_FROM_AP_PA_ALONE;no_auto_flip_or_rotation',
            original_uncropped_image_status='UNAVAILABLE_APPROVED_NPY_INPUT',
            visual_review='NOT_SAMPLED',flags=';'.join(flags) or 'NONE',
            quality_pass=not hard,decision='STOP_REVIEW' if hard else ('RETAIN_FLAG_NO_EXTRA_CROP' if flags else 'RETAIN')))
        if (i+1)%1000==0: print(f'QC {i+1}/{len(r)}',flush=True)
    df=pd.DataFrame(records)
    ids=list(np.random.default_rng(SEED).choice(len(r),48,replace=False))
    # Review most extreme edges/low-contrast cases in addition to fixed random sample.
    extreme=df.assign(edge=df[['blank_top_px','blank_bottom_px','blank_left_px','blank_right_px']].max(axis=1))
    ids+=list(extreme.sort_values(['edge','pixel_std'],ascending=[False,True]).head(24).index)
    ids=list(dict.fromkeys(map(int,ids)))
    for page in range((len(ids)+11)//12):
        canvas=Image.new('RGB',(4*320,3*350),'white'); draw=ImageDraw.Draw(canvas)
        for k,i in enumerate(ids[page*12:(page+1)*12]):
            p=r.read(i,True)
            im=Image.fromarray(np.rint(p.transpose(1,2,0)*255).astype('uint8'))
            x,y=(k%4)*320,(k//4)*350
            canvas.paste(im,(x,y)); draw.text((x+5,y+323),f"QC row {i} | {r.rows[i]['view_position']}",fill='black')
            df.loc[i,'visual_review']='PENDING'
        canvas.save(OUT/f'quality_review_{page+1}.png')
    df.to_csv(OUT/'cxr_quality_flags.csv',index=False)
    result=dict(step=34,status='PENDING_VISUAL_REVIEW',count=len(df),view_mismatch=int((~df.view_match).sum()),
        hard_failure_count=int((~df.quality_pass).sum()),flagged_count=int((df['flags']!='NONE').sum()),
        wide_blank_edge_count=int(df.wide_blank_edge.sum()),review_rows=ids,
        orientation_limit='AP/PA and 2D tensor do not establish absolute left/right orientation. No inferred flips.',
        rules={'near_constant_std':0.01,'blank_band_std':0.003,'blank_band_intensity':[0.03,0.97],'wide_edge_px':32})
    (OUT/'step34_acceptance.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)
    if result['hard_failure_count']: raise RuntimeError('Substantive QC failure; stop before step 35')

if __name__=='__main__': main()
