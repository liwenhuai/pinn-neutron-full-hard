"""Regularize the latent incoming trace underlying the IE vacuum lifting.

The physical incoming flux remains hard zero. This auxiliary representation
penalty reduces the amplitude multiplied by the compact Hermite derivative;
it is not an additional measured boundary flux or a reference-solution target.
"""
import numpy as np
import torch


def compute_trace_guidance(t,xyz,normals,weights,loss_weight=1.,flux_floor=.05,
                          chunk_size=32,backward=True):
    model=t.model_raw
    if getattr(model,'vacuum_mode',None)!='ie':
        raise ValueError('Latent incoming trace guidance requires IE vacuum lifting')
    mu=torch.stack((t.mu_x,t.mu_y,t.mu_z),1);nang=len(t.w)
    total=xyz.new_zeros((),dtype=torch.float64)
    for q,n,pw in zip(xyz.split(chunk_size),normals.split(chunk_size),weights.split(chunk_size)):
        pp=q.repeat_interleave(nang,0);mm=mu.repeat(len(q),1)
        raw=model._forward_node_interp(*pp.unbind(1),*mm.unbind(1)).reshape(-1,nang)
        with torch.no_grad():
            cw=(-(n@mu.T)).clamp_min(0)*t.w
            aw=cw/cw.sum(1,keepdim=True)
            scale=t._interp_phi_old(*q.unbind(1)).abs().clamp_min(flux_floor)/(4*np.pi)
        term=(pw*(raw.square()*aw).sum(1)/scale.square()).sum()
        if backward:(loss_weight*term).backward()
        total+=term.detach().double()
    return total
