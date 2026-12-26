#!/usr/bin/env python3
"""CPU smoke tests for the isolated CASE7 source/structure-ablation code."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'case7_ablation'))
from net3d_8region import HardInterfaceNet3D


def make_model(**kwargs):
    opts = dict(
        x_end=1., y_end=1., z_end=1., interfaces_x=[.5], interfaces_y=[.5], interfaces_z=[.5],
        bc_left='R', bc_right='V', bc_bottom='R', bc_top='V', bc_front='R', bc_back='V',
        sigma_t=[1., .8, .8, 1., .8, 1., 1., .8],
        sigma_s=[.7, .75, .75, .7, .75, .7, .7, .75],
        nu_sigma_f=[.8, 0., 0., .8, 0., .8, .8, 0.],
        fourier_dim=8, n_hidden=16, n_layers=2, vacuum_mode='ie', use_checkpoint=False,
    )
    opts.update(kwargs)
    return HardInterfaceNet3D(**opts).eval()


def inputs(n=12):
    gen = torch.Generator().manual_seed(9182)
    p = torch.rand((n, 3), generator=gen)
    d = torch.randn((n, 3), generator=gen)
    d = d / d.norm(dim=1, keepdim=True)
    return p[:, 0], p[:, 1], p[:, 2], d[:, 0], d[:, 1], d[:, 2]


def test_zero_flux_guards():
    """An exactly zero field must remain finite through saving and analysis."""
    import train_3d_8region as train
    sys.path.insert(0, str(ROOT / 'scripts'))
    from analyze_existing_case7 import transport_metrics

    train.device = torch.device('cpu')
    trainer = object.__new__(train.SourceIterationTrainer3D)
    trainer.rank = 0
    trainer.x_end = trainer.y_end = trainer.z_end = 1.
    trainer.n_eval_angles = 2
    trainer.w_eval = torch.tensor([2 * np.pi, 2 * np.pi])
    trainer.mu_eval_x = torch.tensor([1., -1.])
    trainer.mu_eval_y = torch.zeros(2)
    trainer.mu_eval_z = torch.zeros(2)
    trainer.k_eff = torch.tensor(1.)
    trainer.args = SimpleNamespace(
        interfaces_x=[.5], interfaces_y=[.5], interfaces_z=[.5],
        sigma_t=[1.] * 8, sigma_s=[.7] * 8, nu_sigma_f=[.8, 0., 0., .8, 0., .8, .8, 0.])
    trainer.evaluate_angular_flux = lambda x, y, z: torch.zeros((x.numel(), 2))
    path = ROOT / 'results' / 'smoke' / 'zero_save_guard.npz'
    path.parent.mkdir(parents=True, exist_ok=True)
    trainer.save_reference(str(path))
    with np.load(path) as saved:
        assert np.isfinite(saved['scalar_flux']).all()
        assert np.all(saved['scalar_flux'] == 0)
        assert not bool(saved['normalization_applied'])
        data = {key: saved[key] for key in saved.files}
    # The saved grid has 50 points per axis; three points suffice for the
    # independent zero-flux analyzer branch and keep this unit test cheap.
    axes = np.linspace(0., 1., 3)
    data.update(x=axes, y=axes, z=axes,
                angular_flux=np.zeros((3, 3, 3, 2)))
    reference = dict(x=axes, y=axes, z=axes, phi=np.ones((3, 3, 3)), k_eff=1.)
    metrics = transport_metrics(data, reference, surface_samples=8, surface_replicates=2)
    assert metrics['zero_flux']
    assert np.isfinite(metrics['normalized_flux_relative_l2'])
    assert np.isclose(metrics['normalized_flux_relative_l2'], 1.)


def main():
    xyz_mu = inputs()
    baseline = make_model(vacuum_indicator='discrete')
    out = baseline(*xyz_mu)
    assert out.shape == xyz_mu[0].shape and torch.isfinite(out).all()
    assert sum(p.numel() for p in baseline.parameters()) > 0

    regional = make_model(vacuum_indicator='discrete', nodal_interpolation=False)
    regional_out = regional(*xyz_mu)
    assert regional_out.shape == out.shape and torch.isfinite(regional_out).all()
    assert len(regional.region_nets) == 8 and regional.node_nets is None

    no_reflection = make_model(vacuum_indicator='discrete', reflection_form='none')
    free = no_reflection._forward_node_interp(*xyz_mu)
    expected = no_reflection._apply_vacuum(free, *xyz_mu)
    torch.testing.assert_close(no_reflection(*xyz_mu), expected)

    no_boundaries = make_model(vacuum_form='none', reflection_form='none')
    free = no_boundaries._forward_node_interp(*xyz_mu)
    torch.testing.assert_close(no_boundaries(*xyz_mu), free)

    multiplicative = make_model(vacuum_indicator='discrete', vacuum_form='multiplicative')
    assert torch.all(multiplicative(*xyz_mu) >= 0)
    for model in (regional, no_reflection, no_boundaries, multiplicative):
        model.train()
        values = model(*xyz_mu)
        values.square().mean().backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    test_zero_flux_guards()
    print('All isolated CASE7 ablation and zero-flux guard tests passed.')


if __name__ == '__main__':
    main()
