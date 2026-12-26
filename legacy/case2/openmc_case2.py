#!/usr/bin/env python3
"""
Unified 1-D Eigenvalue Transport: SN + OpenMC (USER-DEFINED BOUNDARIES)
=========================================================================
Eigenvalue (k-eff) version with nu-fission cross section.
"""

import numpy as np
from numpy.polynomial.legendre import leggauss
import os
import sys

# ============================================================
# USER CONFIGURATION
# ============================================================
bc_left = 'R'
bc_right = 'V'

Sigma_t = 1.0
Sigma_s = 0.7
Sigma_a = Sigma_t - Sigma_s
mu_sigma_f = 0.8          # νΣ_f  for eigenvalue problem
Lz = 1.0
nz = 1000
N_angles = 1000

dz = Lz / nz
V_cell = 1.0 * 1.0 * dz
V_total = 1.0 * 1.0 * Lz

particles = 1000000
batches = 100
inactive = 20             # inactive batches for eigenvalue convergence

# ============================================================
# OPENMC SOLVER (EIGENVALUE)
# ============================================================
def solve_openmc(bc_left, bc_right):
    import openmc
    import openmc.mgxs

    print(f"\n[OpenMC] Solving EIGENVALUE with bc_left='{bc_left}', bc_right='{bc_right}'...")
    for f in ['geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml',
              'mgxs_1d_A.h5', 'summary.h5']:
        if os.path.exists(f): os.remove(f)
    for f in os.listdir('.'):
        if f.startswith('statepoint.'): os.remove(f)

    groups = openmc.mgxs.EnergyGroups([0.0, 20.0e6])
    xsdata = openmc.XSdata('mat_xs', groups)
    xsdata.order = 0
    xsdata.set_total([Sigma_t])
    xsdata.set_absorption([Sigma_a])
    xsdata.set_scatter_matrix([[[Sigma_s]]])
    # --- Eigenvalue: set nu-fission and fission data ---
    xsdata.set_nu_fission([mu_sigma_f])
    xsdata.set_fission([mu_sigma_f])   # Σ_f (assume ν≈1 or use same value for tally consistency)
    xsdata.set_chi([1.0])

    mg_lib = openmc.MGXSLibrary(groups)
    mg_lib.add_xsdata(xsdata)
    mg_lib.export_to_hdf5('mgxs_1d_A.h5')

    mat = openmc.Material(name='slab')
    mat.set_density('macro', 1.0)
    mat.add_macroscopic('mat_xs')
    materials = openmc.Materials([mat])
    materials.cross_sections = 'mgxs_1d_A.h5'
    materials.export_to_xml()

    # --- Geometry (same as before) ---
    x_min = openmc.XPlane(0.0, boundary_type='reflective')
    x_max = openmc.XPlane(1.0, boundary_type='reflective')
    y_min = openmc.YPlane(0.0, boundary_type='reflective')
    y_max = openmc.YPlane(1.0, boundary_type='reflective')

    left_type = 'reflective' if bc_left == 'R' else 'vacuum'
    right_type = 'reflective' if bc_right == 'R' else 'vacuum'

    z_min = openmc.ZPlane(0.0, boundary_type=left_type)
    z_max = openmc.ZPlane(Lz, boundary_type=right_type)

    cell = openmc.Cell(fill=mat, region=+x_min & -x_max & +y_min & -y_max & +z_min & -z_max)
    geometry = openmc.Geometry([cell])
    geometry.export_to_xml()

    # --- Settings: Eigenvalue mode ---
    settings = openmc.Settings()
    settings.run_mode = 'eigenvalue'
    settings.batches = batches
    settings.inactive = inactive
    settings.particles = particles
    settings.energy_mode = 'multi-group'
    settings.cross_sections = 'mgxs_1d_A.h5'

    # Uniform initial source over the slab for eigenvalue
    src = openmc.IndependentSource()
    src.space = openmc.stats.Box([0.0, 0.0, 0.0], [1.0, 1.0, Lz])
    src.angle = openmc.stats.Isotropic()
    src.energy = openmc.stats.Discrete([1.0e6], [1.0])
    settings.source = src

    settings.export_to_xml()

    # --- Tallies (same structure) ---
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

    surf_filter_L = openmc.SurfaceFilter(z_min)
    tally_J_L = openmc.Tally(name='current_left')
    tally_J_L.filters = [surf_filter_L]
    tally_J_L.scores = ['current']
    tallies.append(tally_J_L)

    surf_filter_R = openmc.SurfaceFilter(z_max)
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

    print(f"  Running {particles} particles x {batches} batches ({inactive} inactive)...")
    openmc.run(output=False)

    sp_file = f'statepoint.{batches}.h5'
    with openmc.StatePoint(sp_file) as sp:
        # --- Extract k_eff ---
        keff = sp.k_combined.nominal_value
        keff_std = sp.k_combined.std_dev
        print(f"  [RESULT] k_eff = {keff:.6f} +/- {keff_std:.6f}")

        # --- Scalar flux ---
        t_sf = sp.get_tally(name='scalar_flux')
        sf_raw = t_sf.get_values().squeeze()
        sf_avg = sf_raw.reshape(nz) if sf_raw.ndim == 1 else sf_raw
        if sf_avg.ndim > 1:
            for i, s in enumerate(sf_avg.shape):
                if s == nz: sf_avg = np.moveaxis(sf_avg, i, 0); break
        sf_avg = sf_avg.reshape(nz)

        # --- Surface currents (optional) ---
        t_J_L = sp.get_tally(name='current_left')
        J_L_raw = t_J_L.get_values().squeeze()
        t_J_R = sp.get_tally(name='current_right')
        J_R_raw = t_J_R.get_values().squeeze()
        print(f"  [DEBUG] Current left:  {J_L_raw:.6f}")
        print(f"  [DEBUG] Current right: {J_R_raw:.6f}")

        # --- Angular flux ---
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
                raise ValueError(f"Unexpected shape {af.shape}")
        elif af.ndim >= 3:
            shape = af.shape
            idx_nz = shape.index(nz)
            idx_na = shape.index(N_angles)
            af = np.moveaxis(af, [idx_nz, idx_na], [0, 1])
            af = af.reshape(nz, N_angles, -1)
            if af.shape[2] == 1: af = af.reshape(nz, N_angles)
            else: raise ValueError(f"Extra dims: {af.shape}")

        # Physical normalization (per unit lethargy/angle, same as original)
        scalar_flux_phys = sf_avg * nz

        delta_mu = np.abs(np.diff(mu_edges))
        delta_omega = 2.0 * np.pi * delta_mu
        angular_flux_phys = af / delta_omega[np.newaxis, :] * nz

        ang_int = np.sum(af, axis=1)
        rel_diff = np.max(np.abs(ang_int - sf_avg) / (sf_avg + 1e-15))
        print(f"  [CHECK] Angular∫ vs Scalar: {rel_diff:.4e}")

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
    }

# ============================================================
# SAVE RESULTS
# ============================================================
def save_results(omc_res):
    omc_save = {
        'x': omc_res['x'],
        'scalar_flux': omc_res['scalar_flux'],
        'mu_z': omc_res['mu_z'][::-1],
        'angular_flux': omc_res['angular_flux'][:, ::-1],
        'delta_omega': omc_res['delta_omega'][::-1],
        'keff': omc_res['keff'],
        'keff_std': omc_res['keff_std'],
    }
    np.savez('openmc_CASE2A_eigenvalue.npz', **omc_save)
    print(f"\n[SAVE] Results written to 'openmc_CASE2A_eigenvalue.npz'")
    print(f"       k_eff = {omc_res['keff']:.6f} +/- {omc_res['keff_std']:.6f}")


if __name__ == '__main__':

    try:
        omc_result = solve_openmc(bc_left, bc_right)
        save_results(omc_result)
    except ImportError:
        print("\n[WARNING] OpenMC not available.")
        sys.exit(1)
    except Exception as e:
        import traceback; traceback.print_exc(); sys.exit(1)

    print("\n" + "=" * 60 + "\n DONE \n" + "=" * 60)

