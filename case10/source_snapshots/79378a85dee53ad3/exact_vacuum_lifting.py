"""Nearest-upwind-face homogeneous transport lifting for six vacuum faces.

Unlike a compact Hermite buffer, the correction g satisfies
Omega.grad(g) + sigma_t*g = 0 inside each material. Optical depth is integrated
piecewise along the complete boundary ray; there is no soft face selection,
artificial cutoff or adjustable boundary-layer width.

Numerical form
--------------
The result is  psi = N(x) - exp(-tau) * N(x_b).  Evaluated literally this is a
difference of two O(N) numbers whose exact value is O(depth * |grad N|), so
close to a vacuum face the leading digits cancel.  `exact_vacuum_parts` instead
returns the two pieces

    psi = ( N(x) - N(x_b) )  +  (1 - exp(-tau)) * N(x_b)

    N(x) - N(x_b)      -> O(depth), because |x - x_b| = depth
    (1 - exp(-tau))    -> O(depth), computed with expm1 so it keeps full
                          relative accuracy for small tau

Both terms therefore vanish as the depth goes to zero, and no cancellation of
two large values remains.  The two forms are algebraically identical; the split
form is only used to avoid losing precision in float32.
"""
import torch


def exact_vacuum_parts(model, x, y, z, mx, my, mz):
    """Return (N(x_b, Omega), 1 - exp(-tau)) for the exact characteristic lifting.

    psi = N(x) - exp(-tau) * N(x_b) = (N(x) - N(x_b)) + (1 - exp(-tau)) * N(x_b)
    """
    points = torch.stack((x, y, z), 1); mu = torch.stack((mx, my, mz), 1)
    ends = points.new_tensor([model.x_end, model.y_end, model.z_end])
    moving = mu.abs() > 1e-12; safe = torch.where(moving, mu, torch.ones_like(mu))
    face = torch.where(mu > 0, torch.zeros_like(points), ends)
    distance = torch.where(moving, (points - face) / safe, torch.full_like(points, float('inf'))).amin(1).clamp_min(0)
    events = [torch.zeros_like(distance)[:, None], distance[:, None]]
    for axis, key in enumerate('xyz'):
        planes = points.new_tensor(getattr(model, 'interfaces_' + key))
        if planes.numel():
            crossing = (points[:, axis, None] - planes[None, :]) / safe[:, axis, None]
            crossing = torch.where(moving[:, axis, None], crossing, torch.zeros_like(crossing))
            events.append(crossing.clamp_min(0).minimum(distance[:, None]))
    ev = torch.cat(events, 1).sort(1).values
    length = ev[:, 1:] - ev[:, :-1]
    mid = points[:, None, :] - .5 * (ev[:, 1:] + ev[:, :-1])[:, :, None] * mu[:, None, :]
    ix, iy, iz = model._get_grid_idx(*mid.reshape(-1, 3).unbind(1))
    rid = (ix * (model.n_nodes_y - 1) + iy) * (model.n_nodes_z - 1) + iz
    tau = (model.sigma_t[rid].reshape_as(length) * length).sum(1)
    boundary = (points - distance[:, None] * mu).clamp_min(0).minimum(ends)
    incoming = model._forward_node_interp(*boundary.unbind(1), mx, my, mz)
    # expm1 keeps full relative accuracy of (1 - exp(-tau)) for small tau.
    return incoming, -torch.expm1(-tau)


def exact_vacuum_correction(model, x, y, z, mx, my, mz):
    """Legacy g = -exp(-tau) * N(x_b); the caller adds it to the free output."""
    incoming, one_minus_decay = exact_vacuum_parts(model, x, y, z, mx, my, mz)
    return -(1. - one_minus_decay) * incoming


def product_boundary_factor(model, x, y, z, mx, my, mz):
    """Simple product hard-boundary factor b(x,Omega) = 1 - exp(-tau).

    The product ansatz psi = b * N(x,Omega) enforces psi=0 on vacuum faces
    (tau=0 => b=0) but does not preserve the streaming-collision operator
    inside the domain.  It serves as a structural ablation: exact lifting is
    needed only if this cheaper product form is measurably worse.
    """
    points = torch.stack((x, y, z), 1); mu = torch.stack((mx, my, mz), 1)
    ends = points.new_tensor([model.x_end, model.y_end, model.z_end])
    moving = mu.abs() > 1e-12; safe = torch.where(moving, mu, torch.ones_like(mu))
    face = torch.where(mu > 0, torch.zeros_like(points), ends)
    distance = torch.where(moving, (points - face) / safe,
                           torch.full_like(points, float('inf'))).amin(1).clamp_min(0)
    events = [torch.zeros_like(distance)[:, None], distance[:, None]]
    for axis, key in enumerate('xyz'):
        planes = points.new_tensor(getattr(model, 'interfaces_' + key))
        if planes.numel():
            crossing = (points[:, axis, None] - planes[None, :]) / safe[:, axis, None]
            crossing = torch.where(moving[:, axis, None], crossing, torch.zeros_like(crossing))
            events.append(crossing.clamp_min(0).minimum(distance[:, None]))
    ev = torch.cat(events, 1).sort(1).values
    length = ev[:, 1:] - ev[:, :-1]
    mid = points[:, None, :] - .5 * (ev[:, 1:] + ev[:, :-1])[:, :, None] * mu[:, None, :]
    ix, iy, iz = model._get_grid_idx(*mid.reshape(-1, 3).unbind(1))
    rid = (ix * (model.n_nodes_y - 1) + iy) * (model.n_nodes_z - 1) + iz
    tau = (model.sigma_t[rid].reshape_as(length) * length).sum(1)
    # b(0)=0, b->1 far from the boundary.
    return -torch.expm1(-tau)
