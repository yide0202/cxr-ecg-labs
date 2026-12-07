"""Pinned official FastMoE reference executor for one device only.

The authors' BruteForceMoELinear is executed without editing its AST. This
replaces dispatch + two expert linear layers + final weighting, not gates/losses.
No CUDA-extension parity claim is made; the reference is the authors' oracle.
"""
from pathlib import Path
from types import SimpleNamespace
import ast,hashlib,math
import torch
from torch import nn
ROOT=Path(__file__).resolve().parent
FASTMOE_COMMIT='55af4f98eee087cf5b3aac34318abf80c3bcbafd'
PINS={
 'vendor/fastmoe/tests/moe.py':'5e5b0281991ae48b4f6d120616ff0ebd8b31cebbc22352b229272138669702d2',
 'vendor/fastmoe/fmoe/linear.py':'52ea32cab262c9b556e0e62a287479aa86ae89859c6037b0d694a0d344a58199',
 'vendor/fastmoe/fmoe/transformer.py':'48935ca5a1a1f32a8711c6fab146ba7e909b8e74828876f2f34f067ab841b6f6',
 'vendor/fastmoe/fmoe/layers.py':'63510960e5ea4f62e4011440f3a5de965a9d2c7d72a72c51b29962960bc86fa7',
 'vendor/fastmoe/fmoe/gates/base_gate.py':'03c480999f1907b49bc1de10ac22117f6caf72a8623a6636c5011a0875b13f8f',
 'vendor/fastmoe/fmoe/gates/noisy_gate.py':'3a175ebf7e137cb446a2240eef2228ef30e90d4abb39dde6865af8463d8673ad',
 'vendor/Flex-MoE/moe_module.py':'91356e2762b86959d744ae6027ab6954ff60e535b64bce88f43de0e9e716772a'}
def _check(ok,message):
 if not ok:raise RuntimeError(message)
def _tree(relative):
 path=ROOT/relative;raw=path.read_bytes();_check(hashlib.sha256(raw).hexdigest()==PINS[relative],'Official source changed: '+relative)
 return ast.parse(raw.decode('utf-8-sig'))
def _load_def(relative,name,scope):
 node=next(v for v in _tree(relative).body if isinstance(v,(ast.ClassDef,ast.FunctionDef)) and v.name==name)
 exec(compile(ast.Module(body=[node],type_ignores=[]),str(ROOT/relative),'exec'),scope)
 return scope[name]
_scope=dict(torch=torch,nn=nn,math=math)
BruteForceMoELinear=_load_def('vendor/fastmoe/tests/moe.py','BruteForceMoELinear',_scope)
mark_module_parallel_comm=_load_def('vendor/fastmoe/fmoe/layers.py','mark_module_parallel_comm',_scope)
_linear=next(v for v in _tree('vendor/fastmoe/fmoe/linear.py').body if isinstance(v,ast.ClassDef) and v.name=='FMoELinear')
_reset=next(v for v in _linear.body if isinstance(v,ast.FunctionDef) and v.name=='reset_parameters')
exec(compile(ast.Module(body=[_reset],type_ignores=[]),str(ROOT/'vendor/fastmoe/fmoe/linear.py'),'exec'),_scope)
_official_reset=_scope['reset_parameters']

def source_metadata():
 for relative in PINS:_tree(relative)
 return dict(backend='official BruteForceMoELinear single-device reference',official_repository='https://github.com/laekov/fastmoe',official_commit=FASTMOE_COMMIT,source_sha256=dict(PINS),world_size=1,slice_size=1,reference_class_AST_unmodified=True,gate_or_loss_reimplemented=False,cuda_extension_executed=False)

class ReferenceFMoETransformerMLP(nn.Module):
 def __init__(self,num_expert=32,d_model=1024,d_hidden=4096,activation=None,expert_dp_comm='none',expert_rank=0,n_router=1,gate=None,world_size=1,top_k=2,**kwargs):
  super().__init__()
  _check(world_size==1 and expert_rank==0,'Reference supports one local device/rank only')
  for key in ('slice_group','mp_group','moe_group','mask','mask_dict','expert'):_check(kwargs.pop(key,None) is None,'Unsupported reference backend argument: '+key)
  self.gate_hook=kwargs.pop('gate_hook',None);_check(not kwargs,'Unknown backend arguments: '+str(sorted(kwargs)))
  _check(isinstance(gate,type) and issubclass(gate,nn.Module),'Pass the original AST-extracted gate class, not a replacement or string')
  _check(num_expert>=top_k>=1 and n_router>=1,'Invalid expert/router counts')
  self.num_expert=num_expert;self.d_model=d_model;self.top_k=top_k;self.n_router=n_router;self.world_size=1;self.slice_size=1;self.slice_rank=0
  # Preserve the original FixedFMoE -> _Expert -> all_gates construction RNG order.
  self.gate=gate(d_model,num_expert,1,top_k)
  self.experts=BruteForceMoELinear(nn.GELU() if activation is None else activation,num_expert,d_model,d_hidden,1,top_k)
  with torch.no_grad():
   self.experts.bias_htoh4.zero_();_official_reset(SimpleNamespace(weight=self.experts.weight_htoh4))
   self.experts.bias_h4toh.zero_();_official_reset(SimpleNamespace(weight=self.experts.weight_h4toh))
  self.all_gates=nn.ModuleDict({str(i):gate(d_model,num_expert,1,top_k) for i in range(n_router)})
  self.gate=self.all_gates['0']
  mark_module_parallel_comm(self.experts,expert_dp_comm);mark_module_parallel_comm(self.gate,'gate')
 def forward(self,inp,expert_indices=None):
  _check(inp.shape[-1]==self.d_model,'MoE feature dimension mismatch')
  original_shape=inp.shape;x=inp.reshape(-1,self.d_model)
  indices,scores=self.gate(x,expert_indices)
  indices=indices.reshape(x.shape[0],self.top_k)
  if self.gate_hook is not None:self.gate_hook(indices,scores,None)
  self.gate.set_topk_indicates(indices)
  # Official reference performs the final gate-score weighted sum itself.
  return self.experts(x,indices,scores.reshape(x.shape[0],self.top_k)).reshape(original_shape)
 def set_full_modality(self,is_full_modality):
  for gate in self.all_gates.values():
   if hasattr(gate,'set_full_modality'):gate.set_full_modality(is_full_modality)
