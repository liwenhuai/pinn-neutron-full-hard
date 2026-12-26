"""Synchronous full-characteristic training, including Windows CPU Gloo.

Each rank differentiates a disjoint shard of ONE global batch. Cell counts
are global, so summed gradients equal the serial objective even when a cell
occurs on several ranks or a shard has no samples in a particular material.
"""
import os
from datetime import timedelta
import torch
import torch.distributed as dist
from torch.nn.utils import parameters_to_vector


class RecoveryParallel:
    def __init__(self, backend='auto', interleaved=False):
        self.interleaved=interleaved
        self.rank = int(os.environ.get('RANK', 0))
        self.size = int(os.environ.get('WORLD_SIZE', 1))
        self.local_rank = int(os.environ.get('LOCAL_RANK', 0))
        self.backend = ('gloo' if os.name == 'nt' else 'nccl') if backend == 'auto' else backend
        torch.cuda.set_device(self.local_rank)
        self.device = torch.device('cuda', self.local_rank)
        self.fast_gradient_sync=False
        self._gradient_buffers=None
        if self.size > 1:
            dist.init_process_group(self.backend, timeout=timedelta(minutes=60))

    def sum(self, tensor):
        if self.size == 1:
            return tensor
        wire = tensor.cpu() if self.backend == 'gloo' else tensor.clone()
        dist.all_reduce(wire, op=dist.ReduceOp.SUM)
        return wire.to(tensor.device)

    def shard(self, xyz):
        # Identical seeded global sampling on every rank preserves stratification.
        # Interleave grouped boundary/rod/bulk batches to avoid placing most
        # expensive rod-network points on only one GPU.
        if self.interleaved:
            return tuple(v[self.rank::self.size].contiguous() for v in xyz)
        return tuple(v.tensor_split(self.size)[self.rank].contiguous() for v in xyz)

    def broadcast(self, tensor):
        if self.size > 1:
            wire = tensor.cpu() if self.backend == 'gloo' else tensor
            dist.broadcast(wire, src=0)
            tensor.copy_(wire.to(tensor.device))
        return tensor

    @torch.no_grad()
    def evaluate_scalar_field(self, evaluate, xyz):
        if self.size==1:return evaluate(*xyz.unbind(1))
        ids,=self.shard((torch.arange(len(xyz),device=xyz.device),))
        values=evaluate(*xyz[ids].unbind(1))
        field=torch.zeros(len(xyz),device=values.device,dtype=values.dtype)
        field[ids]=values
        return self.sum(field)

    def sync_gradients(self, model):
        if self.fast_gradient_sync:
            return self._sync_cached_gradients(model)
        params = [p for p in model.parameters() if p.requires_grad]
        present = self.sum(torch.tensor([p.grad is not None for p in params], device=self.device, dtype=torch.int32))
        flat = parameters_to_vector([p.grad if p.grad is not None else torch.zeros_like(p) for p in params])
        flat = self.sum(flat)
        offset = 0
        for p, used in zip(params, present.cpu().tolist()):
            n = p.numel()
            p.grad = flat[offset:offset+n].view_as(p) if used else None
            offset += n

    @torch.no_grad()
    def _sync_cached_gradients(self,model):
        params=[p for p in model.parameters() if p.requires_grad]
        signature=tuple(id(p) for p in params)
        if self._gradient_buffers is None or self._gradient_buffers[0]!=signature:
            if len({(p.dtype,p.device) for p in params})!=1:raise ValueError('Cached sync requires one dtype/device')
            flat=torch.empty(sum(p.numel() for p in params),device=self.device,dtype=params[0].dtype)
            views=[];offset=0
            for p in params:
                views.append(flat[offset:offset+p.numel()].view_as(p));offset+=p.numel()
            wire=torch.empty(flat.shape,dtype=flat.dtype,pin_memory=True) if self.backend=='gloo' else flat
            self._gradient_buffers=(signature,flat,views,wire)
        _,flat,views,wire=self._gradient_buffers
        mask=[p.grad is not None for p in params]
        present=torch.tensor(mask,dtype=torch.int32,device='cpu' if self.backend=='gloo' else self.device)
        if self.size>1:dist.all_reduce(present)
        destinations=[v for v,used in zip(views,mask) if used]
        sources=[p.grad for p,used in zip(params,mask) if used]
        missing=[v for v,used in zip(views,mask) if not used]
        if missing:torch._foreach_zero_(missing)
        if sources:torch._foreach_copy_(destinations,sources)
        if self.backend=='gloo':wire.copy_(flat)
        if self.size>1:dist.all_reduce(wire)
        if self.backend=='gloo':flat.copy_(wire)
        for p,v,used in zip(params,views,present.cpu().tolist()):p.grad=v if used else None

    def close(self):
        if self.size > 1:
            dist.destroy_process_group()

    @torch.no_grad()
    def clip_cached_gradients(self,model,max_norm):
        """Equivalent global L2 clipping of the synchronized contiguous buffer."""
        params=[p for p in model.parameters() if p.requires_grad]
        if self._gradient_buffers is None:return torch.nn.utils.clip_grad_norm_(params,max_norm,foreach=True,error_if_nonfinite=True)
        signature,flat,views,_=self._gradient_buffers
        if signature!=tuple(id(p) for p in params) or any(p.grad is not None and p.grad is not v for p,v in zip(params,views)):
            raise RuntimeError('Gradient buffer ownership changed before clipping')
        norm=torch.linalg.vector_norm(flat)
        if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradient norm')
        flat.mul_(torch.clamp(max_norm/(norm+1e-6),max=1.))
        return norm
