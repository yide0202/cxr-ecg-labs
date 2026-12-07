"""Step37: mild augmentation via official torchvision classes.
Parameter ranges implement Topic U05 'small crop, light rotation/contrast'.
This is not claimed to reproduce an unspecified paper's exact hyperparameters.
"""
import json
import numpy as np
import torch
from PIL import Image,ImageDraw
from torchvision import transforms as T
from src.data.cxr_reader import ROOT,OUT,SEED,CXRReader,imagenet_constants
from src.data.cxr_val_transform import CXRValTransform

CONFIG=dict(version='v1',size=224,crop_scale=[.95,1.0],crop_ratio=[.98,1.02],
    rotation_degrees=[-3.,3.],contrast=[.9,1.1],rotation_fill=0.,horizontal_flip=False,vertical_flip=False,
    interpolation='bilinear',antialias=True,fit_statistics=False,applies_to='train_only',
    parameter_basis='Concrete mild ranges for Topic steps37; not asserted as exact publication hyperparameters',
    source='https://github.com/pytorch/vision/blob/main/torchvision/transforms/transforms.py')

class CXRTrainTransform:
    def __init__(self):
        mean,std=imagenet_constants()
        self.pipeline=T.Compose([
            T.RandomResizedCrop((224,224),scale=tuple(CONFIG['crop_scale']),ratio=tuple(CONFIG['crop_ratio']),
                interpolation=T.InterpolationMode.BILINEAR,antialias=True),
            T.RandomRotation(degrees=tuple(CONFIG['rotation_degrees']),interpolation=T.InterpolationMode.BILINEAR,fill=0),
            T.ColorJitter(contrast=tuple(CONFIG['contrast'])),T.Normalize(mean,std)])
    def __call__(self,pixels):
        t=torch.as_tensor(pixels,dtype=torch.float32)
        if t.ndim==2:t=t.unsqueeze(0)
        if t.ndim!=3 or t.shape[0] not in (1,3):raise ValueError('Expected 1/3-channel CHW')
        if not torch.isfinite(t).all() or t.min()<0 or t.max()>1:raise ValueError('Expected [0,1] pixels')
        if t.shape[0]==1:t=t.repeat(3,1,1)
        return self.pipeline(t)

def main():
    assert json.loads((OUT/'step36_acceptance.json').read_text())['status']=='PASS'
    torch.set_num_threads(4); torch.manual_seed(SEED)
    r=CXRReader(); tf=CXRTrainTransform(); val=CXRValTransform()
    train=np.flatnonzero(r.cohort.split.to_numpy()=='train')
    selected=np.random.default_rng(SEED).choice(train,100,replace=False)
    mean,std=[torch.tensor(a)[:,None,None] for a in imagenet_constants()]
    low,high=10.,-10.
    for i in selected:
        p=r.read(i,True)
        for rep in range(4):
            out=tf(p); pix=out*std+mean
            assert out.shape==(3,224,224) and torch.isfinite(out).all()
            assert pix.min()>=-2e-6 and pix.max()<=1+2e-6
            low=min(low,float(out.min()));high=max(high,float(out.max()))
        torch.manual_seed(SEED+int(i));a=tf(p)
        torch.manual_seed(SEED+int(i));b=tf(p)
        assert torch.equal(a,b)
    for page in range(2):
        canvas=Image.new('RGB',(4*224,3*249),'white');d=ImageDraw.Draw(canvas)
        for j,i in enumerate(selected[page*6:(page+1)*6]):
            p=r.read(i,True);torch.manual_seed(SEED+int(i))
            for k,x in enumerate([val(p),tf(p)]):
                pix=(x*std+mean).clamp(0,1)
                im=Image.fromarray(np.rint(pix.numpy().transpose(1,2,0)*255).astype('uint8'))
                col=(j%2)*2+k;row=j//2
                canvas.paste(im,(col*224,row*249));d.text((col*224+3,row*249+226),f'row {i} '+('base' if k==0 else 'aug'),fill='black')
        canvas.save(OUT/f'augmentation_review_{page+1}.jpg',quality=75)
    (ROOT/'05_configs/cxr_train_transform.json').write_text(json.dumps(CONFIG,indent=2),encoding='utf-8')
    result=dict(step=37,status='PENDING_VISUAL_REVIEW',images=100,random_augmentations=400,
        seeded_repeatability=True,normalized_min=low,normalized_max=high,visual_review_rows=selected[:12].tolist())
    (OUT/'step37_acceptance.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)

if __name__=='__main__': main()
