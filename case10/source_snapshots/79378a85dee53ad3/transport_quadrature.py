"""Material-wise tensor Gauss rules; never integrate across XS jumps."""
import numpy as np
import torch


def axis_rule(edges, order):
    if order < 1:
        raise ValueError('quadrature order must be positive')
    q, w = np.polynomial.legendre.leggauss(order)
    edges = np.asarray(edges, dtype=np.float64)
    lo, hi = edges[:-1], edges[1:]
    if np.any(hi <= lo):
        raise ValueError('material edges must be strictly increasing')
    return ((lo[:,None]+hi[:,None])/2 + (hi-lo)[:,None]*q/2).ravel(), ((hi-lo)[:,None]*w/2).ravel()


def tensor_rule(edges, order, device, face=None):
    rules = [axis_rule(e,order) for e in edges]
    if face is not None:
        axis,side=face
        rules[axis]=(np.array([edges[axis][0 if side==0 else -1]]),np.array([1.]))
    p=np.stack(np.meshgrid(*(r[0] for r in rules),indexing='ij'),-1).reshape(-1,3)
    w=np.prod(np.stack(np.meshgrid(*(r[1] for r in rules),indexing='ij'),-1),-1).ravel()
    return torch.tensor(p,device=device,dtype=torch.float32),torch.tensor(w,device=device,dtype=torch.float64)


def balance_integrals(model, edges, mu, w, sigma_a, nu_sigma_f, order=3, chunk=500, parallel=None):
    """Returns production, absorption and signed net leakage (including R faces)."""
    dev=mu.device
    def evaluate(p):
        pp=p.repeat_interleave(len(w),0)
        mm=mu.repeat(len(p),1)
        return model(*pp.unbind(1),*mm.unbind(1)).reshape(len(p),len(w))
    with torch.no_grad():
        pts,wt=tensor_rule(edges,order,dev)
        if parallel is not None:pts,wt=parallel.shard((pts,wt))
        P=torch.zeros((),device=dev,dtype=torch.float64); A=P.clone(); L=P.clone()
        for p,v in zip(pts.split(chunk),wt.split(chunk)):
            ids=[torch.searchsorted(torch.as_tensor(e[1:-1],device=dev,dtype=p.dtype),p[:,j].contiguous()) for j,e in enumerate(edges)]
            rid=ids[0]*(len(edges[1])-1)*(len(edges[2])-1)+ids[1]*(len(edges[2])-1)+ids[2]
            phi=(evaluate(p)*w).sum(1)
            P+=(nu_sigma_f[rid]*phi*v).sum(); A+=(sigma_a[rid]*phi*v).sum()
        for axis in range(3):
            for side in range(2):
                pts,wt=tensor_rule(edges,order,dev,(axis,side))
                if parallel is not None:pts,wt=parallel.shard((pts,wt))
                nw=w*mu[:,axis]*(2*side-1)
                for p,v in zip(pts.split(chunk),wt.split(chunk)):
                    L+=((evaluate(p)*nw).sum(1)*v).sum()
    if parallel is not None:return parallel.sum(torch.stack((P,A,L))).unbind()
    return P,A,L
