import json
import pandas as pd
from src.data.cxr_reader import OUT

def main():
    f=OUT/'cxr_quality_flags.csv'; df=pd.read_csv(f)
    p=OUT/'step34_acceptance.json'; a=json.loads(p.read_text())
    assert a['hard_failure_count']==0
    df.loc[a['review_rows'],'visual_review']='REVIEWED_NO_GROSS_90_180_DEG_ROTATION;not_left_right_certification'
    # Findings from actual visual review of the six 12-image contact sheets.
    coverage=[4598,504,2410,3115,2415,1960,2846,617]
    for i in coverage:
        df.loc[i,'flags']=str(df.loc[i,'flags'])+';LIMITED_FIELD_OF_VIEW_IN_SOURCE_NPY'
        df.loc[i,'decision']='RETAIN_WITH_SOURCE_CROP_LIMITATION;NO_EXTRA_EDGE_CROP'
    df.loc[5040,'flags']=str(df.loc[5040,'flags'])+';LOW_VISIBLE_CONTRAST_REVIEWED'
    df.loc[5040,'decision']='RETAIN_SOURCE_CONTRAST;NO_DIAGNOSTIC_QUALITY_CLAIM'
    df.to_csv(f,index=False)
    a.update(status='PASS_WITH_DOCUMENTED_LIMITATIONS',visual_review_count=len(a['review_rows']),
        visual_review_scope='48 seeded random + 24 widest-edge/lowest-contrast images',
        limited_field_rows=coverage,low_visible_contrast_rows=[5040],
        decision='Retain frozen cohort; flag source crop/borders; no unsupported rotation or additional border cropping',
        no_claim='No claim of original uncropped JPG quality or exhaustive left/right orientation validation')
    p.write_text(json.dumps(a,indent=2),encoding='utf-8')
    print(json.dumps(a),flush=True)

if __name__=='__main__': main()
