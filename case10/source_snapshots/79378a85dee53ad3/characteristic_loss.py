"""Fixed-source transport integral inside one material cell (six vacuum).

The network and its hard interface/boundary constraints are unchanged.
Only the form of the physics residual changes; no reference solution is used.
"""
import numpy as np
import torch


def upwind_segment(points, directions, edges):
    ids=[torch.searchsorted(e[1:-1],points[:,j].contiguous()) for j,e in enumerate(edges)]
    low=torch.stack([e[i] for e,i in zip(edges,ids)],1)
    high=torch.stack([e[i+1] for e,i in zip(edges,ids)],1)
    face=torch.where(directions>0,low,high)
    length=torch.where(directions.abs()>1e-12,(points-face)/directions,
                       torch.full_like(points,float('inf'))).amin(1).clamp_min(0)
    return points-length[:,None]*directions,length


def transported_source(sigma_t,length,q_values,quad_weights,quad_nodes):
    optical=sigma_t*length
    attenuation=torch.exp(-optical)
    mass=-torch.expm1(-optical)
    kernel=quad_weights[None,:]*torch.exp(-optical[:,None]*quad_nodes[None,:])
    # Exact constant-source moment, also stable as the segment length -> 0.
    mean_q=(kernel*q_values).sum(1)/kernel.sum(1)
    return attenuation,mass,mass*mean_q/sigma_t


def compute_characteristic_loss(t,x,y,z,chunk_size=512,order=4):
    dev=x.device
    mu=torch.stack((t.mu_x,t.mu_y,t.mu_z),1)
    nang=len(t.w)
    rid=t.region_idx(x,y,z)
    denom=(torch.bincount(rid,minlength=t.n_regions)*nang).clamp_min(1).float()
    edges=[torch.tensor([0.,*getattr(t,'interfaces_'+ax),getattr(t,ax+'_end')],device=dev) for ax in 'xyz']
    nodes,weights=np.polynomial.legendre.leggauss(order)
    nodes=torch.tensor((nodes+1)/2,device=dev,dtype=torch.float32)
    weights=torch.tensor(weights/2,device=dev,dtype=torch.float32)
    total=0.;phi_sum=0.
    xyz=torch.stack((x,y,z),1)
    for begin in range(0,len(x),chunk_size):
        pc=xyz[begin:begin+chunk_size]
        points=pc.repeat_interleave(nang,0);directions=mu.repeat(len(pc),1)
        ids=rid[begin:begin+chunk_size].repeat_interleave(nang)
        up,length=upwind_segment(points,directions,edges)
        with torch.no_grad():
            qp=points[:,None,:]-length[:,None,None]*nodes[None,:,None]*directions[:,None,:]
            qflat=qp.reshape(-1,3)
            old=t._interp_phi_old(*qflat.unbind(1)).reshape(len(points),order)
            q=(t.sigma_s[ids]+t.nu_sigma_f[ids]/t.k_eff)[:,None]*old/(4*np.pi)
            atten,mass,integral=transported_source(t.sigma_t[ids],length,q,weights,nodes)
        psi=t.model(*points.unbind(1),*directions.unbind(1))
        incoming=t.model(*up.unbind(1),*directions.unbind(1))
        res=(psi-atten*incoming-integral)/mass.clamp_min(1e-3)
        sq=torch.zeros(t.n_regions,device=dev)
        sq.scatter_add_(0,ids,res.square())
        loss=(sq/denom).sum()
        loss.backward()
        total+=loss.detach().item()
        phi_sum+=(psi.detach().reshape(len(pc),nang)*t.w).sum().item()
    return total,phi_sum/len(x)
