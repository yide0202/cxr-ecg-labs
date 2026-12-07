"""Step36 deterministic transforms using official torchvision implementations.
Input contract: float32 CHW pixels in [0,1], NOT normalized source NPY.
"""
import json
import numpy as np
import torch
from torchvision import transforms as T
from src.data.cxr_reader import ROOT,OUT,CXRReader,SEED,imagenet_constants

class CXRValTransform:
    def __init__(self,size=224):
        self.size=size
        mean,std=imagenet_constants()
        self.pipeline=T.Compose([T.Resize(size,interpolation=T.InterpolationMode.BILINEAR,antialias=True),
            T.CenterCrop((size,size)),T.Normalize(mean=mean,std=std)])
    def __call__(self,pixels):
        t=torch.as_tensor(pixels,dtype=torch.float32)
        if t.ndim==2: t=t.unsqueeze(0)
        if t.ndim!=3 or t.shape[0] not in (1,3): raise ValueError('Expected 1/3-channel CHW pixels')
        if not torch.isfinite(t).all() or t.min()<0 or t.max()>1: raise ValueError('Expected finite [0,1] pixels')
        if t.shape[0]==1: t=t.repeat(3,1,1)
        out=self.pipeline(t)
        if out.shape!=(3,self.size,self.size) or not torch.isfinite(out).all(): raise ValueError('Invalid output')
        return out

def main():
    assert json.loads((OUT/'step35_acceptance.json').read_text())['status']=='PASS'
    torch.set_num_threads(4)
    reader=CXRReader(); tf=CXRValTransform()
    for i in np.random.default_rng(SEED).choice(len(reader),100,replace=False):
        p=reader.read(i,True); rng=torch.get_rng_state().clone()
        a=tf(p); b=tf(p)
        assert torch.equal(a,b) and torch.equal(rng,torch.get_rng_state())
    mono=reader.read(0,True)[0]
    assert tf(mono).shape==(3,224,224)
    cfg=dict(version='v1',input='inverse-ImageNet normalized official NPY, clipped only for float roundoff',
        resize_short_edge=224,center_crop=[224,224],channels=3,interpolation='bilinear',antialias=True,
        mean=imagenet_constants()[0],std=imagenet_constants()[1],random_operations=False,
        source='https://github.com/pytorch/vision/blob/main/torchvision/transforms/transforms.py')
    (ROOT/'05_configs/cxr_val_transform.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    result=dict(step=36,status='PASS',repeated_images=100,bitwise_equal=True,rng_unchanged=True,output_shape=[3,224,224])
    (OUT/'step36_acceptance.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))

if __name__=='__main__': main()
