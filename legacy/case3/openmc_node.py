#!/usr/bin/env python3
"""
openmc_case9.py — Multi-Region 1-D Eigenvalue Transport Reference Solver
========================================================================
Generates reference solutions for 9-Region PINN Training.
Materials: Fission, Cladding, Coolant, Void, Shield, Fission, Cladding, Coolant, Shield
"""

import numpy as np
import os
import sys
import argparse


def solve_openmc_multi_region(config):
    import openmc
    import openmc.mgxs

    Lz = config['Lz']
    interfaces = sorted(config['interfaces'])
    n_regions = len(interfaces) + 1
    Sigma_t = config['Sigma_t']
    Sigma_s = config['Sigma_s']
    nu_sigma_f = config['nu_sigma_f']
    bc_left = config['bc_left']
    bc_right = config['bc_right']
    nz = config['nz']
    N_angles = config['N_angles']
    particles = config['particles']
    batches = config['batches']
    inactive = config['inactive']

    assert len(Sigma_t) == n_regions
    assert len(Sigma_s) == n_regions
    assert len(nu_sigma_f) == n_regions

    print(f"\n[OpenMC] 9-Region eigenvalue solver")
    print(f" Regions: {n_regions} | Interfaces: {interfaces}")
    print(f" BC: left={bc_left}, right={bc_right}")
    print(f" Sigma_t: {Sigma_t}")
    print(f" Sigma_s: {Sigma_s}")
    print(f" nu*Sigma_f: {nu_sigma_f}")

    # ── Cleanup old files ──
    for f in ['geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml', 'mgxs_multi.h5', 'summary.h5']:
        if os.path.exists(f):
            os.remove(f)
    for f in os.listdir('.'):
        if f.startswith('statepoint.'):
            os.remove(f)

    # ── Energy groups (single-group) ──
    groups = openmc.mgxs.EnergyGroups([0.0, 20.0e6])

    # ── Create XSdata and Material for each region ──
    mg_lib = openmc.MGXSLibrary(groups)
    materials_list = []
    for i in range(n_regions):
        name = f'mat_{i}'
        xsdata = openmc.XSdata(name, groups)
        xsdata.order = 0
        Sigma_a = Sigma_t[i] - Sigma_s[i]
        xsdata.set_total([Sigma_t[i]])
        xsdata.set_absorption([Sigma_a])
        xsdata.set_scatter_matrix([[[Sigma_s[i]]]])
        xsdata.set_nu_fission([nu_sigma_f[i]])
        xsdata.set_fission([nu_sigma_f[i]])
        xsdata.set_chi([1.0])
        mg_lib.add_xsdata(xsdata)

        mat = openmc.Material(name=name)
        mat.set_density('macro', 1.0)
        mat.add_macroscopic(name)
        materials_list.append(mat)

    mg_lib.export_to_hdf5('mgxs_multi.h5')

    materials = openmc.Materials(materials_list)
    materials.cross_sections = 'mgxs_multi.h5'
    materials.export_to_xml()

    # ── Geometry: x/y reflective, z segmented ──
    x_min = openmc.XPlane(0.0, boundary_type='reflective')
    x_max = openmc.XPlane(1.0, boundary_type='reflective')
    y_min = openmc.YPlane(0.0, boundary_type='reflective')
    y_max = openmc.YPlane(1.0, boundary_type='reflective')

    z_vals = [0.0] + interfaces + [Lz]
    left_type = 'reflective' if bc_left == 'R' else 'vacuum'
    right_type = 'reflective' if bc_right == 'R' else 'vacuum'

    z_planes = []
    for idx, z in enumerate(z_vals):
        if idx == 0:
            z_planes.append(openmc.ZPlane(z, boundary_type=left_type))
        elif idx == len(z_vals) - 1:
            z_planes.append(openmc.ZPlane(z, boundary_type=right_type))
        else:
            z_planes.append(openmc.ZPlane(z, boundary_type='transmission'))

    cells = []
    for i in range(n_regions):
        region = (+x_min & -x_max & +y_min & -y_max & +z_planes[i] & -z_planes[i + 1])
        cell = openmc.Cell(fill=materials_list[i], region=region)
        cells.append(cell)

    geometry = openmc.Geometry(cells)
    geometry.export_to_xml()

    # ── Settings: Eigenvalue ──
    settings = openmc.Settings()
    settings.run_mode = 'eigenvalue'
    settings.batches = batches
    settings.inactive = inactive
    settings.particles = particles
    settings.energy_mode = 'multi-group'
    settings.cross_sections = 'mgxs_multi.h5'

    src = openmc.IndependentSource()
    src.space = openmc.stats.Box([0.0, 0.0, 0.0], [1.0, 1.0, Lz])
    src.angle = openmc.stats.Isotropic()
    src.energy = openmc.stats.Discrete([1.0e6], [1.0])
    settings.source = src
    settings.export_to_xml()

    # ── Tallies ──
    tallies = openmc.Tallies()
    mesh = openmc.RegularMesh()
    mesh.dimension = [1, 1, nz]
    mesh.lower_left = [0.0, 0.0, 0.0]
    mesh.upper_right = [1.0, 1.0, Lz]
    mesh_filter = openmc.MeshFilter(mesh)

    tally_sf = openmc.Tally(name='scalar_flux')
    tally_sf.filters = [mesh_filter]
    tally_sf.scores = ['flux']
    tallies.append(tally_sf)

    surf_filter_L = openmc.SurfaceFilter(z_planes[0])
    tally_J_L = openmc.Tally(name='current_left')
    tally_J_L.filters = [surf_filter_L]
    tally_J_L.scores = ['current']
    tallies.append(tally_J_L)

    surf_filter_R = openmc.SurfaceFilter(z_planes[-1])
    tally_J_R = openmc.Tally(name='current_right')
    tally_J_R.filters = [surf_filter_R]
    tally_J_R.scores = ['current']
    tallies.append(tally_J_R)

    mu_edges = np.linspace(1.0, -1.0, N_angles + 1)
    theta_edges = np.sort(np.arccos(mu_edges))
    polar_filter = openmc.PolarFilter(theta_edges)
    azimuthal_filter = openmc.AzimuthalFilter([-np.pi, np.pi])
    tally_af = openmc.Tally(name='angular_flux')
    tally_af.filters = [mesh_filter, polar_filter, azimuthal_filter]
    tally_af.scores = ['flux']
    tallies.append(tally_af)
    tallies.export_to_xml()

    # ── Run ──
    print(f" Running {particles} particles x {batches} batches ({inactive} inactive)...")
    openmc.run(output=False)

    # ── Extract results ──
    sp_file = f'statepoint.{batches}.h5'
    with openmc.StatePoint(sp_file) as sp:
        keff = sp.k_combined.nominal_value
        keff_std = sp.k_combined.std_dev
        print(f" [RESULT] k_eff = {keff:.6f} +/- {keff_std:.6f}")

        t_sf = sp.get_tally(name='scalar_flux')
        sf_raw = t_sf.get_values().squeeze()
        sf_avg = sf_raw.reshape(nz) if sf_raw.ndim == 1 else sf_raw
        if sf_avg.ndim > 1:
            for i, s in enumerate(sf_avg.shape):
                if s == nz:
                    sf_avg = np.moveaxis(sf_avg, i, 0)
                    break
            sf_avg = sf_avg.reshape(nz)

        t_J_L = sp.get_tally(name='current_left')
        J_L_raw = t_J_L.get_values().squeeze()
        t_J_R = sp.get_tally(name='current_right')
        J_R_raw = t_J_R.get_values().squeeze()
        print(f" [DEBUG] Current left: {J_L_raw:.6f}")
        print(f" [DEBUG] Current right: {J_R_raw:.6f}")

        t_af = sp.get_tally(name='angular_flux')
        af_raw = t_af.get_values().squeeze()
        af = af_raw
        if af.ndim == 1:
            af = af.reshape(nz, N_angles)
        elif af.ndim == 2:
            if af.shape == (nz, N_angles):
                pass
            elif af.shape == (N_angles, nz):
                af = af.T
            else:
                raise ValueError(f"Unexpected angular flux shape {af.shape}")
        elif af.ndim >= 3:
            shape = af.shape
            idx_nz = shape.index(nz)
            idx_na = shape.index(N_angles)
            af = np.moveaxis(af, [idx_nz, idx_na], [0, 1])
            af = af.reshape(nz, N_angles, -1)
            if af.shape[2] == 1:
                af = af.reshape(nz, N_angles)
            else:
                raise ValueError(f"Extra angular flux dims: {af.shape}")

    scalar_flux_phys = sf_avg * nz
    delta_mu = np.abs(np.diff(mu_edges))
    delta_omega = 2.0 * np.pi * delta_mu
    angular_flux_phys = af / delta_omega[np.newaxis, :] * nz

    ang_int = np.sum(af, axis=1)
    rel_diff = np.max(np.abs(ang_int - sf_avg) / (sf_avg + 1e-15))
    print(f" [CHECK] Angular∫ vs Scalar max diff: {rel_diff:.4e}")

    z_edges = np.linspace(0.0, Lz, nz + 1)
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
    mu_centers = 0.5 * (mu_edges[:-1] + mu_edges[1:])

    return {
        'x': z_centers,
        'scalar_flux': scalar_flux_phys,
        'mu_z': mu_centers,
        'angular_flux': angular_flux_phys,
        'delta_omega': delta_omega,
        'keff': keff,
        'keff_std': keff_std,
        'interfaces': np.array(interfaces),
        'sigma_t': np.array(Sigma_t),
        'sigma_s': np.array(Sigma_s),
        'nu_sigma_f': np.array(nu_sigma_f),
        'Lz': Lz,
        'bc_left': bc_left,
        'bc_right': bc_right,
    }


def save_results(res, filename):
    omc_save = {
        'x': res['x'],
        'scalar_flux': res['scalar_flux'],
        'mu_z': res['mu_z'][::-1],
        'angular_flux': res['angular_flux'][:, ::-1],
        'delta_omega': res['delta_omega'][::-1],
        'keff': res['keff'],
        'keff_std': res['keff_std'],
        'interfaces': res['interfaces'],
        'sigma_t': res['sigma_t'],
        'sigma_s': res['sigma_s'],
        'nu_sigma_f': res['nu_sigma_f'],
        'Lz': res['Lz'],
        'bc_left': res['bc_left'],
        'bc_right': res['bc_right'],
    }
    np.savez(filename, **omc_save)
    print(f"\n[SAVE] Results written to '{filename}'")
    print(f" k_eff = {res['keff']:.6f} +/- {res['keff_std']:.6f}")


def main():
    parser = argparse.ArgumentParser(description='OpenMC 9-Region 1D Eigenvalue Solver Reference')
    # 9 区域参数设置
    parser.add_argument('--interfaces', type=float, nargs='+', 
                        default=[0.12, 0.20, 0.25, 0.30, 0.50, 0.65, 0.75, 0.80])
    parser.add_argument('--Lz', type=float, default=1.0)
    
    # 物理截面设置: [裂变, 包壳, 冷却剂, 真空, 屏蔽, 裂变, 包壳, 冷却剂, 屏蔽]
    parser.add_argument('--sigma_t', type=float, nargs='+', 
                        default=[1.0, 0.8, 0.5, 0.1, 5.0, 1.0, 0.8, 0.5, 5.0])
    parser.add_argument('--sigma_s', type=float, nargs='+', 
                        default=[0.7, 0.75, 0.4, 0.05, 0.5, 0.7, 0.75, 0.4, 0.5])
    parser.add_argument('--nu_sigma_f', type=float, nargs='+', 
                        default=[0.8, 0.0, 0.0, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0])
    
    parser.add_argument('--bc_left', type=str, default='R', choices=['R', 'V'])
    parser.add_argument('--bc_right', type=str, default='V', choices=['R', 'V'])
    
    parser.add_argument('--nz', type=int, default=1000)
    parser.add_argument('--N_angles', type=int, default=1000)
    parser.add_argument('--particles', type=int, default=2000000)
    parser.add_argument('--batches', type=int, default=150)
    parser.add_argument('--inactive', type=int, default=30)
    parser.add_argument('--output', type=str, default="openmc_case9_9region.npz")
    args = parser.parse_args()

    n_regions = len(args.interfaces) + 1
    assert n_regions == 9, "This script is designed for 9 regions."

    def check(arr, name):
        if len(arr) != n_regions:
            raise ValueError(f"{name} must have {n_regions} entries (got {len(arr)})")
    check(args.sigma_t, 'sigma_t')
    check(args.sigma_s, 'sigma_s')
    check(args.nu_sigma_f, 'nu_sigma_f')

    config = {
        'Lz': args.Lz,
        'interfaces': args.interfaces,
        'Sigma_t': args.sigma_t,
        'Sigma_s': args.sigma_s,
        'nu_sigma_f': args.nu_sigma_f,
        'bc_left': args.bc_left,
        'bc_right': args.bc_right,
        'nz': args.nz,
        'N_angles': args.N_angles,
        'particles': args.particles,
        'batches': args.batches,
        'inactive': args.inactive,
    }

    try:
        res = solve_openmc_multi_region(config)
        save_results(res, args.output)
    except ImportError:
        print("\n[WARNING] OpenMC not available.")
        sys.exit(1)
    except Exception as e:
        import traceback
        traceback.print_exc()
        sys.exit(1)

    print("\n" + "=" * 60 + "\n DONE \n" + "=" * 60)

if __name__ == '__main__':
    main()
