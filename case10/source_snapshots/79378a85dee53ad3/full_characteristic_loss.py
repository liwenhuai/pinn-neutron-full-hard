"""Six-vacuum fixed-source integral residual, evaluated on actual NN outputs.

Targets use only the previous scalar source. Split rays at both material and
source interpolation planes; no reference flux or reference k enters this loss.
"""
import numpy as np
import torch

# Rays per full_ray_target call. The target is a per-ray function, so this only
# controls how many tiny GPU launches are issued (512 costs ~14x more than 32768
# for a 6000-point/24-direction batch, with bitwise-identical output).
TARGET_SLICE = 16384


@torch.no_grad()
def full_ray_target(t, points, directions, order=4):
    dev, dtype = points.device, points.dtype
    ends = points.new_tensor([t.x_end, t.y_end, t.z_end])
    safe = torch.where(directions.abs() > 1e-12, directions, torch.ones_like(directions))
    face = torch.where(directions > 0, torch.zeros_like(points), ends)
    distance = torch.where(directions.abs() > 1e-12, (points-face)/safe,
                           torch.full_like(points, float('inf'))).amin(1).clamp_min(0)
    events = [torch.zeros_like(distance)[:, None], distance[:, None]]
    for j, ax in enumerate('xyz'):
        planes = torch.as_tensor(getattr(t, 'interfaces_'+ax), device=dev, dtype=dtype)
        grid = getattr(t, ax+'_grid', None)
        if grid is not None:
            planes = torch.unique(torch.cat((planes, grid.to(device=dev, dtype=dtype))))
        if planes.numel():
            s = (points[:, j, None]-planes[None, :])/safe[:, j, None]
            s = torch.where(directions[:, j, None].abs() > 1e-12, s, torch.zeros_like(s))
            events.append(s.clamp_min(0).minimum(distance[:, None]))
    events = torch.cat(events, 1).sort(1).values
    start, length = events[:, :-1], events[:, 1:]-events[:, :-1]
    mid = points[:, None, :]-(start+.5*length)[:, :, None]*directions[:, None, :]
    ids = t.region_idx(*mid.reshape(-1, 3).unbind(1)).reshape_as(start)
    st = t.sigma_t[ids]
    optical = st*length
    tau0 = optical.cumsum(1)-optical
    n, w = np.polynomial.legendre.leggauss(order)
    n = torch.as_tensor((n+1)/2, device=dev, dtype=dtype)
    w = torch.as_tensor(w/2, device=dev, dtype=dtype)
    # Kernel normalization makes the constant-source moment exact.
    qmean = torch.zeros_like(start)
    kernel_sum = torch.zeros_like(start)
    for node, weight in zip(n, w):
        qpoint = points[:, None, :]-(start+length*node)[:, :, None]*directions[:, None, :]
        old = t._interp_phi_old(*qpoint.reshape(-1, 3).unbind(1)).reshape_as(start)
        kernel = weight*torch.exp(-optical*node)
        qmean += kernel*old
        kernel_sum += kernel
    qmean = qmean/kernel_sum
    # The zero-total-cross-section limit is also supported for manufactured tests.
    moment = torch.where(st.abs() > 1e-12, -torch.expm1(-optical)/st.clamp_min(1e-30), length)
    source = (t.sigma_s[ids]+t.nu_sigma_f[ids]/t.k_eff)*qmean/(4*np.pi)
    return (torch.exp(-tau0)*moment*source).sum(1)


def compute_full_characteristic_loss(t, x, y, z, chunk_size=512, order=4, targets=None, region_counts=None, backward=True):
    xyz = torch.stack((x, y, z), 1)
    mu = torch.stack((t.mu_x, t.mu_y, t.mu_z), 1)
    nang = len(t.w)
    if targets is not None and (targets.numel()!=len(x)*nang or targets.requires_grad):
        raise ValueError('Cached targets must be detached, point-major angular values for this batch')
    rid = t.region_idx(x, y, z)
    counts = torch.bincount(rid, minlength=t.n_regions) if region_counts is None else region_counts
    denom = (counts*nang).clamp_min(1)
    total, phi_sum = 0., 0.
    for begin in range(0, len(x), chunk_size):
        pc = xyz[begin:begin+chunk_size]
        points = pc.repeat_interleave(nang, 0)
        directions = mu.repeat(len(pc), 1)
        if targets is None:
            target = torch.cat([full_ray_target(t, points[i:i+TARGET_SLICE], directions[i:i+TARGET_SLICE], order)
                                for i in range(0, len(points), TARGET_SLICE)])
        else:
            target=targets[begin*nang:(begin+len(pc))*nang]
        psi = t.model(*points.unbind(1), *directions.unbind(1))
        ids = rid[begin:begin+chunk_size].repeat_interleave(nang)
        sq = torch.zeros(t.n_regions, device=x.device, dtype=x.dtype)
        sq.scatter_add_(0, ids, (psi-target).square())
        loss = (sq/denom*getattr(t, 'loss_region_weights', 1.)).sum()
        if backward:loss.backward()
        total += loss.detach().item()
        phi_sum += (psi.detach().reshape(len(pc), nang)*t.w).sum().item()
    return total, phi_sum/len(x)
