"""All-cell coverage with additional rod interior points, without freezing nodes."""
import numpy as np
import torch


def interface_distance(edges, mat_map_flat, ncell, xyz):
    """到最近**材料界面**的距离（域边界不计入）。

    只对"相邻单元材料不同"的那些面取距离 —— 这与残差实际折角的位置一致。
    `edges` 为 [x_edges, y_edges, z_edges]，`mat_map_flat` 与 `region_idx`
    同序（ix*(ny*nz)+iy*nz+iz）。
    """
    nx, ny, nz = ncell
    ix = torch.searchsorted(edges[0][1:-1].contiguous(), xyz[:, 0].contiguous())
    iy = torch.searchsorted(edges[1][1:-1].contiguous(), xyz[:, 1].contiguous())
    iz = torch.searchsorted(edges[2][1:-1].contiguous(), xyz[:, 2].contiguous())
    idx = ix * (ny * nz) + iy * nz + iz
    m = mat_map_flat[idx]
    d = torch.full_like(xyz[:, 0], float('inf'))
    cell = [ix, iy, iz]
    for j in range(3):
        e = edges[j]
        cj = cell[j]
        for sgn in (-1, 1):
            nb = cj + sgn
            ok = (nb >= 0) & (nb < ncell[j])
            cc = [cell[0], cell[1], cell[2]]
            cc[j] = nb.clamp(0, ncell[j] - 1)
            nidx = cc[0] * (ny * nz) + cc[1] * nz + cc[2]
            differ = ok & (mat_map_flat[nidx] != m)
            dist = (xyz[:, j] - e[cj]) if sgn < 0 else (e[cj + 1] - xyz[:, j])
            d = torch.where(differ & (dist < d), dist, d)
    return d


def interface_shell_points(edges, mat_map_flat, ncell, cells, count, width,
                           device, oversample=14):
    """在 `cells` 内取点，只保留到材料界面距离 ≤ width 的（拒绝采样）。

    目的：损失在区域内是按**实际采样点取均值**的（`sq/denom`），
    所以加密薄层等价于给薄层加权，而不只是降方差。
    """
    nx, ny, nz = ncell
    out, tries, got = [], 0, 0
    while got < count and tries < 80:
        need = max(int((count - got) * oversample), 256)
        ids = cells[torch.randint(len(cells), (need,), device=device)]
        ind = [ids // (ny * nz), (ids // nz) % ny, ids % nz]
        lo = torch.stack([edges[j][ind[j]] for j in range(3)], 1)
        hi = torch.stack([edges[j][ind[j] + 1] for j in range(3)], 1)
        u = torch.rand(need, 3, device=device, dtype=lo.dtype)
        p = lo + (hi - lo) * u
        p = p.maximum(torch.nextafter(lo, hi)).minimum(torch.nextafter(hi, lo))
        keep = p[interface_distance(edges, mat_map_flat, ncell, p) <= width]
        out.append(keep)
        got += int(keep.shape[0])
        tries += 1
    if not out:
        return torch.empty(0, 3, device=device)
    return torch.cat(out)[:count]


def stratified_rod_points(edges,rod_cells,count,per_cell=1):
    nx,ny,nz=[len(e)-1 for e in edges]
    if per_cell<1:raise ValueError('Positive samples per cell required')
    n=nx*ny*nz*per_cell
    if count<n:raise ValueError('Requested batch is smaller than the stratified cell samples')
    if not rod_cells.numel() and count>n:raise ValueError('Extra rod sampling needs rod cells')
    ids=torch.arange(nx*ny*nz,device=edges[0].device).repeat_interleave(per_cell)
    if count>n:
        ids=torch.cat((ids,rod_cells[torch.randint(len(rod_cells),(count-n,),device=ids.device)]))
    ind=[ids//(ny*nz),(ids//nz)%ny,ids%nz]
    lo=torch.stack([e[i] for e,i in zip(edges,ind)],1)
    hi=torch.stack([e[i+1] for e,i in zip(edges,ind)],1)
    u=torch.rand(count,3,device=lo.device,dtype=lo.dtype)
    # Keep rounded coordinates strictly inside their assigned material cells.
    return (lo+(hi-lo)*u).maximum(torch.nextafter(lo,hi)).minimum(torch.nextafter(hi,lo))


def residual_scores(t, xyz, parallel, chunk=16, floor=.05):
    """Current-source differential transport RMS, all training angles; no reference."""
    import math
    from physics_guidance import angular_streaming
    mu=torch.stack((t.mu_x,t.mu_y,t.mu_z),1); aw=t.w/t.w.sum()
    indexes,=parallel.shard((torch.arange(len(xyz),device=xyz.device),))
    scores=xyz.new_zeros(len(xyz))
    for ix in indexes.split(chunk):
        q=xyz[ix]; pp=q.repeat_interleave(len(aw),0).detach().requires_grad_(True)
        mm=mu.repeat(len(q),1)
        psi=t.model(*pp.unbind(1),*mm.unbind(1)).reshape(len(q),len(aw))
        stream=angular_streaming(psi,pp,mm,False)
        with torch.no_grad():
            ids=t.region_idx(*q.unbind(1)); phi=(psi*t.w).sum(1)
            coeff=t.sigma_s[ids]+t.nu_sigma_f[ids]/t.k_eff
            residual=stream+t.sigma_t[ids,None]*psi-coeff[:,None]*phi[:,None]/(4*math.pi)
            scale=(t.sigma_t[ids]+coeff)*t._interp_phi_old(*q.unbind(1)).abs().clamp_min(floor)/(4*math.pi)
            scores[ix]=((residual/scale.clamp_min(1e-8)[:,None]).square()*aw).sum(1).sqrt()
    scores=parallel.sum(scores)
    if not torch.isfinite(scores).all():raise ValueError('Nonfinite adaptive residual score')
    return scores


def rod_halo_cells(rods_cpu_np, ncell):
    """棒单元的面相邻单元（在域内，且不含棒单元本身）。"""
    nx, ny, nz = ncell
    ix = rods_cpu_np // (ny * nz)
    iy = (rods_cpu_np // nz) % ny
    iz = rods_cpu_np % nz
    out = set()
    for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        jx, jy, jz = ix + dx, iy + dy, iz + dz
        ok = (jx >= 0) & (jx < nx) & (jy >= 0) & (jy < ny) & (jz >= 0) & (jz < nz)
        if ok.any():
            out.update((jx[ok] * (ny * nz) + jy[ok] * nz + jz[ok]).tolist())
    return np.array(sorted(out - set(rods_cpu_np.tolist())), dtype=np.int64)


def adaptive_rod_points(t, edges, rods, original, parallel, seed, chunk=16, floor=.05, per_cell=1,
                        shell_cm=0.0, shell_frac=0.5, mat_map_flat=None, shell_cells=None):
    """Keep cell coverage and half uniform extras; replace half by residual draws.

    Deliberately changes the within-cell training measure (no importance correction).
    Dedicated RNG leaves the control's future random stream unchanged.

    `shell_cm>0` 时，候选池的一部分改为**材料界面薄层**内的点（见
    `interface_shell_points`）：残差实际集中在那里，加密薄层即加权。
    """
    ncell=(len(edges[0])-1)*(len(edges[1])-1)*(len(edges[2])-1)
    base=ncell*per_cell
    extra=len(original)-base; selected=extra//2
    if selected<1:raise ValueError('Adaptive sampling needs extra rod points')
    with torch.random.fork_rng(devices=[original.device.index]):
        torch.manual_seed(seed)
        candidates=stratified_rod_points(edges,rods,base+4*extra,per_cell)[base:]
        n_shell=0
        if shell_cm>0 and mat_map_flat is not None:
            nc=[len(e)-1 for e in edges]
            want=min(len(candidates),int(len(candidates)*shell_frac))
            cell_src=rods if shell_cells is None else shell_cells
            sh=interface_shell_points(edges,mat_map_flat,nc,cell_src,want,shell_cm,candidates.device)
            n_shell=int(sh.shape[0])
            if n_shell:
                candidates=torch.cat([sh,candidates[n_shell:]])
        scores=residual_scores(t,candidates,parallel,chunk,floor)
        # Mixture bounds concentration and retains exploration, even for zero residual.
        probability=.5/len(scores)+.5*scores/scores.sum().clamp_min(1e-20)
        ids=torch.multinomial(probability,selected,replacement=False)
        parallel.broadcast(ids)
    result=original.clone();result[-selected:]=candidates[ids]
    stats={'candidate_count':len(scores),'adaptive_points':selected,
        'uniform_extra_points':extra-selected,'candidate_score_mean':scores.mean().item(),
        'selected_score_mean':scores[ids].mean().item(),'candidate_score_max':scores.max().item()}
    if n_shell:
        stats.update(shell_cm=shell_cm,shell_candidates=n_shell,
                     shell_share_of_candidates=n_shell/len(candidates),
                     shell_selected=int((ids<n_shell).sum().item()),
                     shell_share_of_selected=float((ids<n_shell).sum().item())/selected,
                     shell_cells=('rods' if shell_cells is None else 'rods+halo'))
    return result,stats
