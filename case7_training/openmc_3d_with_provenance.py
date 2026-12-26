#!/usr/bin/env python3
""" openmc_3d_8region.py — 3D Eight-Region Eigenvalue Transport Reference Solver
============================================================================
3D 2×2×2 checkerboard with ONLY 2 physical materials:
  - Fuel (νΣf > 0) at even parity regions
  - Reflector (νΣf = 0) at odd parity regions
  x-, y-, z- : Reflective | x+, y+, z+ : Vacuum
"""

import numpy as np
import os
import sys
import argparse
import hashlib
import json
import platform
from pathlib import Path


def plot_3d_geometry(x_end, y_end, z_end, interfaces_x, interfaces_y, interfaces_z,
                     material_names, bc_labels, output_file='geometry_3d.png'):
    """Plot 3D geometry as a single figure with translucent boxes."""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')

    x_vals = [0.0] + list(interfaces_x) + [x_end]
    y_vals = [0.0] + list(interfaces_y) + [y_end]
    z_vals = [0.0] + list(interfaces_z) + [z_end]

    # Color mapping: Fuel = Crimson, Reflector = DodgerBlue
    for i in range(len(x_vals) - 1):
        for j in range(len(y_vals) - 1):
            for k in range(len(z_vals) - 1):
                idx = i * (len(y_vals) - 1) * (len(z_vals) - 1) + \
                      j * (len(z_vals) - 1) + k
                x_min, x_max = x_vals[i], x_vals[i + 1]
                y_min, y_max = y_vals[j], y_vals[j + 1]
                z_min, z_max = z_vals[k], z_vals[k + 1]

                verts = [
                    [x_min, y_min, z_min], [x_max, y_min, z_min],
                    [x_max, y_max, z_min], [x_min, y_max, z_min],
                    [x_min, y_min, z_max], [x_max, y_min, z_max],
                    [x_max, y_max, z_max], [x_min, y_max, z_max]
                ]
                faces = [
                    [verts[0], verts[1], verts[2], verts[3]],
                    [verts[4], verts[5], verts[6], verts[7]],
                    [verts[0], verts[1], verts[5], verts[4]],
                    [verts[2], verts[3], verts[7], verts[6]],
                    [verts[0], verts[3], verts[7], verts[4]],
                    [verts[1], verts[2], verts[6], verts[5]],
                ]

                # === FIX: Color strictly by material type ===
                if 'Fuel' in material_names[idx]:
                    color = (220 / 255, 20 / 255, 60 / 255)      # Crimson
                else:
                    color = (30 / 255, 144 / 255, 255 / 255)    # DodgerBlue

                poly3d = Poly3DCollection(faces, facecolors=color, alpha=0.40,
                                          linewidths=1.5, edgecolors='black')
                ax.add_collection3d(poly3d)

                cx, cy, cz = (x_min + x_max) / 2, (y_min + y_max) / 2, (z_min + z_max) / 2
                ax.text(cx, cy, cz, f'R{idx}\n{material_names[idx]}',
                        ha='center', va='center', fontsize=8, fontweight='bold')

    # Boundary labels
    ax.text(0, y_end / 2, z_end / 2, 'REF', color='blue', fontsize=11, fontweight='bold',
            ha='right', va='center')
    ax.text(x_end / 2, 0, z_end / 2, 'REF', color='blue', fontsize=11, fontweight='bold',
            ha='center', va='bottom')
    ax.text(x_end / 2, y_end / 2, 0, 'REF', color='blue', fontsize=11, fontweight='bold',
            ha='center', va='bottom')
    ax.text(x_end, y_end / 2, z_end / 2, 'VAC', color='red', fontsize=11, fontweight='bold',
            ha='left', va='center')
    ax.text(x_end / 2, y_end, z_end / 2, 'VAC', color='red', fontsize=11, fontweight='bold',
            ha='center', va='top')
    ax.text(x_end / 2, y_end / 2, z_end, 'VAC', color='red', fontsize=11, fontweight='bold',
            ha='center', va='top')

    # Interface lines
    for xv in interfaces_x:
        ax.plot([xv, xv], [0, y_end], [0, 0], 'k--', lw=1.0, alpha=0.5)
        ax.plot([xv, xv], [0, y_end], [z_end, z_end], 'k--', lw=1.0, alpha=0.5)
    for yv in interfaces_y:
        ax.plot([0, x_end], [yv, yv], [0, 0], 'k--', lw=1.0, alpha=0.5)
        ax.plot([0, x_end], [yv, yv], [z_end, z_end], 'k--', lw=1.0, alpha=0.5)
    for zv in interfaces_z:
        ax.plot([0, x_end], [0, 0], [zv, zv], 'k--', lw=1.0, alpha=0.5)
        ax.plot([0, x_end], [y_end, y_end], [zv, zv], 'k--', lw=1.0, alpha=0.5)

    ax.set_xlabel('X', fontsize=12)
    ax.set_ylabel('Y', fontsize=12)
    ax.set_zlabel('Z', fontsize=12)
    ax.set_xlim(0, x_end)
    ax.set_ylim(0, y_end)
    ax.set_zlim(0, z_end)
    ax.set_title('3D 2×2×2 Checkerboard: Fuel (Red) vs Reflector (Blue)', fontsize=14, fontweight='bold')
    ax.view_init(elev=25, azim=-60)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"[PLOT] 3D geometry saved to '{output_file}'")
    plt.close()


def solve_openmc_3d_8region(config):
    import openmc
    import openmc.mgxs

    x_end = config['x_end']
    y_end = config['y_end']
    z_end = config['z_end']
    interfaces_x = sorted(config['interfaces_x'])
    interfaces_y = sorted(config['interfaces_y'])
    interfaces_z = sorted(config['interfaces_z'])
    Sigma_t_fuel = config['Sigma_t_fuel']
    Sigma_s_fuel = config['Sigma_s_fuel']
    nu_sigma_f_fuel = config['nu_sigma_f_fuel']
    Sigma_t_ref = config['Sigma_t_ref']
    Sigma_s_ref = config['Sigma_s_ref']
    nu = config['nu']
    nx = config['nx']
    ny = config['ny']
    nz = config['nz']
    particles = config['particles']
    batches = config['batches']
    inactive = config['inactive']
    seed = config['seed']

    n_x = len(interfaces_x) + 1
    n_y = len(interfaces_y) + 1
    n_z = len(interfaces_z) + 1
    n_regions = n_x * n_y * n_z

    print(f"\n[OpenMC] 3D Eight-region (2×2×2) eigenvalue solver")
    print(f" Domain: [{x_end} × {y_end} × {z_end}]")
    print(f" Interfaces: x={interfaces_x}, y={interfaces_y}, z={interfaces_z}")
    print(f" BC: x-,y-,z- = Reflective | x+,y+,z+ = Vacuum")
    print(f" Fuel:   Σt={Sigma_t_fuel}, Σs={Sigma_s_fuel}, νΣf={nu_sigma_f_fuel}")
    print(f" Reflector: Σt={Sigma_t_ref}, Σs={Sigma_s_ref}, νΣf=0")
    print(f" nu: {nu}")

    # Cleanup
    for f in ['geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml',
              'mgxs_multi.h5', 'summary.h5', 'plots.xml']:
        if os.path.exists(f):
            os.remove(f)
    for f in os.listdir('.'):
        if f.startswith('statepoint.'):
            os.remove(f)
        if f.endswith('.png') and 'geometry' in f:
            os.remove(f)

    groups = openmc.mgxs.EnergyGroups([0.0, 20.0e6])

    # Only 2 XSdata
    mg_lib = openmc.MGXSLibrary(groups)

    xsdata_fuel = openmc.XSdata('fuel', groups)
    xsdata_fuel.order = 0
    Sigma_a_fuel = Sigma_t_fuel - Sigma_s_fuel
    Sigma_f_fuel = nu_sigma_f_fuel / nu if nu > 0 else 0.0
    xsdata_fuel.set_total([Sigma_t_fuel])
    xsdata_fuel.set_absorption([Sigma_a_fuel])
    xsdata_fuel.set_scatter_matrix([[[Sigma_s_fuel]]])
    xsdata_fuel.set_nu_fission([nu_sigma_f_fuel])
    xsdata_fuel.set_fission([Sigma_f_fuel])
    xsdata_fuel.set_chi([1.0])
    mg_lib.add_xsdata(xsdata_fuel)

    mat_fuel = openmc.Material(name='fuel')
    mat_fuel.set_density('macro', 1.0)
    mat_fuel.add_macroscopic('fuel')

    xsdata_ref = openmc.XSdata('reflector', groups)
    xsdata_ref.order = 0
    Sigma_a_ref = Sigma_t_ref - Sigma_s_ref
    xsdata_ref.set_total([Sigma_t_ref])
    xsdata_ref.set_absorption([Sigma_a_ref])
    xsdata_ref.set_scatter_matrix([[[Sigma_s_ref]]])
    xsdata_ref.set_nu_fission([0.0])
    xsdata_ref.set_fission([0.0])
    xsdata_ref.set_chi([1.0])
    mg_lib.add_xsdata(xsdata_ref)

    mat_ref = openmc.Material(name='reflector')
    mat_ref.set_density('macro', 1.0)
    mat_ref.add_macroscopic('reflector')

    mg_lib.export_to_hdf5('mgxs_multi.h5')
    materials = openmc.Materials([mat_fuel, mat_ref])
    materials.cross_sections = 'mgxs_multi.h5'
    materials.export_to_xml()

    # Geometry
    x_vals = [0.0] + interfaces_x + [x_end]
    x_planes = []
    for idx, xv in enumerate(x_vals):
        if idx == 0:
            x_planes.append(openmc.XPlane(xv, boundary_type='reflective'))
        elif idx == len(x_vals) - 1:
            x_planes.append(openmc.XPlane(xv, boundary_type='vacuum'))
        else:
            x_planes.append(openmc.XPlane(xv, boundary_type='transmission'))

    y_vals = [0.0] + interfaces_y + [y_end]
    y_planes = []
    for idx, yv in enumerate(y_vals):
        if idx == 0:
            y_planes.append(openmc.YPlane(yv, boundary_type='reflective'))
        elif idx == len(y_vals) - 1:
            y_planes.append(openmc.YPlane(yv, boundary_type='vacuum'))
        else:
            y_planes.append(openmc.YPlane(yv, boundary_type='transmission'))

    z_vals = [0.0] + interfaces_z + [z_end]
    z_planes = []
    for idx, zv in enumerate(z_vals):
        if idx == 0:
            z_planes.append(openmc.ZPlane(zv, boundary_type='reflective'))
        elif idx == len(z_vals) - 1:
            z_planes.append(openmc.ZPlane(zv, boundary_type='vacuum'))
        else:
            z_planes.append(openmc.ZPlane(zv, boundary_type='transmission'))

    # Checkerboard: Fuel at even parity, Reflector at odd parity
    cells = []
    material_labels = []
    for i in range(n_x):
        for j in range(n_y):
            for k in range(n_z):
                idx = i * n_y * n_z + j * n_z + k
                parity = (i + j + k) % 2
                region = (+x_planes[i] & -x_planes[i + 1] &
                          +y_planes[j] & -y_planes[j + 1] &
                          +z_planes[k] & -z_planes[k + 1])

                if parity == 0:
                    cell = openmc.Cell(fill=mat_fuel, region=region)
                    material_labels.append(f'Fuel\nνΣf={nu_sigma_f_fuel:.2f}')
                else:
                    cell = openmc.Cell(fill=mat_ref, region=region)
                    material_labels.append('Reflector\nνΣf=0')
                cells.append(cell)

    geometry = openmc.Geometry(cells)
    geometry.export_to_xml()

    # 3D Plot
    print("\n[PLOT] Generating 3D geometry visualization...")
    bc_labels = {
        'x_minus': 'REF', 'x_plus': 'VAC',
        'y_minus': 'REF', 'y_plus': 'VAC',
        'z_minus': 'REF', 'z_plus': 'VAC',
    }
    plot_3d_geometry(x_end, y_end, z_end,
                     interfaces_x, interfaces_y, interfaces_z,
                     material_labels, bc_labels,
                     output_file='geometry_3d.png')

    # Settings
    settings = openmc.Settings()
    settings.run_mode = 'eigenvalue'
    settings.batches = batches
    settings.inactive = inactive
    settings.particles = particles
    settings.seed = seed
    settings.energy_mode = 'multi-group'
    settings.cross_sections = 'mgxs_multi.h5'

    src = openmc.IndependentSource()
    src.space = openmc.stats.Box([0.0, 0.0, 0.0], [x_end, y_end, z_end])
    src.angle = openmc.stats.Isotropic()
    src.energy = openmc.stats.Discrete([1.0e6], [1.0])
    settings.source = src
    settings.export_to_xml()

    # Tallies
    tallies = openmc.Tallies()

    mesh = openmc.RegularMesh()
    mesh.dimension = [nx, ny, nz]
    mesh.lower_left = [0.0, 0.0, 0.0]
    mesh.upper_right = [x_end, y_end, z_end]
    mesh_filter = openmc.MeshFilter(mesh)
    tally_sf = openmc.Tally(name='scalar_flux')
    tally_sf.filters = [mesh_filter]
    tally_sf.scores = ['flux']
    tallies.append(tally_sf)

    surf_filter_xp = openmc.SurfaceFilter(x_planes[-1])
    tally_J_xp = openmc.Tally(name='current_xplus')
    tally_J_xp.filters = [surf_filter_xp]
    tally_J_xp.scores = ['current']
    tallies.append(tally_J_xp)

    surf_filter_yp = openmc.SurfaceFilter(y_planes[-1])
    tally_J_yp = openmc.Tally(name='current_yplus')
    tally_J_yp.filters = [surf_filter_yp]
    tally_J_yp.scores = ['current']
    tallies.append(tally_J_yp)

    surf_filter_zp = openmc.SurfaceFilter(z_planes[-1])
    tally_J_zp = openmc.Tally(name='current_zplus')
    tally_J_zp.filters = [surf_filter_zp]
    tally_J_zp.scores = ['current']
    tallies.append(tally_J_zp)

    tallies.export_to_xml()

    # Run
    print(f"\n Running {particles} particles × {batches} batches ({inactive} inactive), seed={seed}...")
    openmc.run(output=True)

    # Extract
    sp_file = f'statepoint.{batches}.h5'
    with openmc.StatePoint(sp_file) as sp:
        keff = sp.k_combined.nominal_value
        keff_std = sp.k_combined.std_dev
        print(f" [RESULT] k_eff = {keff:.6f} ± {keff_std:.6f}")

        t_sf = sp.get_tally(name='scalar_flux')
        sf_raw = t_sf.get_values(value='mean').squeeze()
        sf_std = t_sf.get_values(value='std_dev').squeeze()
        scalar_flux_norm = sf_raw / sf_raw.mean()
        scalar_flux_std_norm = sf_std / sf_raw.mean()

        x_edges = np.linspace(0.0, x_end, nx + 1)
        y_edges = np.linspace(0.0, y_end, ny + 1)
        z_edges = np.linspace(0.0, z_end, nz + 1)
        x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
        y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
        z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])

        leakage = {}
        for name in ['current_xplus', 'current_yplus', 'current_zplus']:
            try:
                t = sp.get_tally(name=name)
                leakage[name] = t.get_values().squeeze().sum()
            except Exception:
                leakage[name] = 0.0

        return {
            'x': x_centers,
            'y': y_centers,
            'z': z_centers,
            'scalar_flux': scalar_flux_norm,
            'scalar_flux_std': scalar_flux_std_norm,
            'scalar_flux_raw': sf_raw,
            'scalar_flux_raw_std': sf_std,
            'keff': keff,
            'keff_std': keff_std,
            'openmc_version': openmc.__version__,
            'statepoint_file': sp_file,
            'interfaces_x': np.array(interfaces_x),
            'interfaces_y': np.array(interfaces_y),
            'interfaces_z': np.array(interfaces_z),
            'sigma_t_fuel': Sigma_t_fuel,
            'sigma_s_fuel': Sigma_s_fuel,
            'nu_sigma_f_fuel': nu_sigma_f_fuel,
            'sigma_t_ref': Sigma_t_ref,
            'sigma_s_ref': Sigma_s_ref,
            'x_end': x_end,
            'y_end': y_end,
            'z_end': z_end,
            'leakage': leakage,
        }


def save_results(res, filename):
    np.savez(
        filename,
        x=res['x'],
        y=res['y'],
        z=res['z'],
        scalar_flux=res['scalar_flux'],
        scalar_flux_std=res['scalar_flux_std'],
        scalar_flux_raw=res['scalar_flux_raw'],
        scalar_flux_raw_std=res['scalar_flux_raw_std'],
        keff=res['keff'],
        keff_std=res['keff_std'],
        interfaces_x=res['interfaces_x'],
        interfaces_y=res['interfaces_y'],
        interfaces_z=res['interfaces_z'],
        sigma_t_fuel=res['sigma_t_fuel'],
        sigma_s_fuel=res['sigma_s_fuel'],
        nu_sigma_f_fuel=res['nu_sigma_f_fuel'],
        sigma_t_ref=res['sigma_t_ref'],
        sigma_s_ref=res['sigma_s_ref'],
        x_end=res['x_end'],
        y_end=res['y_end'],
        z_end=res['z_end'],
        leakage_xplus=res['leakage'].get('current_xplus', 0.0),
        leakage_yplus=res['leakage'].get('current_yplus', 0.0),
        leakage_zplus=res['leakage'].get('current_zplus', 0.0),
    )
    print(f"\n[SAVE] Results written to '{filename}'")
    print(f" k_eff = {res['keff']:.6f} ± {res['keff_std']:.6f}")


def write_provenance(res, config, output_filename):
    """Write run metadata and retain the statepoint for independent inspection."""
    output = Path(output_filename).resolve()
    statepoint = Path(res['statepoint_file']).resolve()
    payload = {
        'historical_result_used_in_manuscript': False,
        'purpose': 'Future reproducible OpenMC runs; not a reconstruction of the archived historical run.',
        'openmc_version': res['openmc_version'],
        'python_version': platform.python_version(),
        'settings': {
            'particles': config['particles'],
            'batches': config['batches'],
            'inactive': config['inactive'],
            'seed': config['seed'],
            'run_mode': 'eigenvalue',
            'energy_mode': 'multi-group',
        },
        'mesh': [config['nx'], config['ny'], config['nz']],
        'config': config,
        'keff': res['keff'],
        'keff_std': res['keff_std'],
        'output_npz': output.name,
        'output_npz_sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
        'statepoint_file': statepoint.name,
        'statepoint_sha256': hashlib.sha256(statepoint.read_bytes()).hexdigest(),
        'uncertainty_note': ('scalar_flux_raw_std is the OpenMC tally standard deviation; '
                             'scalar_flux_std uses the same mean-flux normalization as scalar_flux. '
                             'No normalization-uncertainty propagation is applied.'),
        'retained_files': ['settings.xml', 'geometry.xml', 'materials.xml', 'tallies.xml',
                           'mgxs_multi.h5', statepoint.name],
    }
    target = output.with_suffix('.provenance.json')
    target.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f"[SAVE] Run provenance written to '{target}'")


def main():
    parser = argparse.ArgumentParser(
        description='OpenMC 3D 2×2×2 Checkerboard (2 Materials) with 3D Plot'
    )
    parser.add_argument('--x_end', type=float, default=1.0)
    parser.add_argument('--y_end', type=float, default=1.0)
    parser.add_argument('--z_end', type=float, default=1.0)
    parser.add_argument('--interfaces_x', type=float, nargs='+', default=[0.5])
    parser.add_argument('--interfaces_y', type=float, nargs='+', default=[0.5])
    parser.add_argument('--interfaces_z', type=float, nargs='+', default=[0.5])

    parser.add_argument('--sigma_t_fuel', type=float, default=1.0)
    parser.add_argument('--sigma_s_fuel', type=float, default=0.7)
    parser.add_argument('--nu_sigma_f_fuel', type=float, default=0.8)
    parser.add_argument('--sigma_t_ref', type=float, default=0.8)
    parser.add_argument('--sigma_s_ref', type=float, default=0.75)
    parser.add_argument('--nu', type=float, default=1.0)

    parser.add_argument('--nx', type=int, default=20)
    parser.add_argument('--ny', type=int, default=20)
    parser.add_argument('--nz', type=int, default=20)
    parser.add_argument('--particles', type=int, default=100000)
    parser.add_argument('--batches', type=int, default=100)
    parser.add_argument('--inactive', type=int, default=20)
    parser.add_argument('--seed', type=int, default=1,
                        help='Explicit OpenMC random seed; record a distinct value for every independent run.')
    parser.add_argument('--output', type=str, default="openmc_3d_8region_with_provenance.npz")

    args = parser.parse_args()

    config = {
        'x_end': args.x_end,
        'y_end': args.y_end,
        'z_end': args.z_end,
        'interfaces_x': args.interfaces_x,
        'interfaces_y': args.interfaces_y,
        'interfaces_z': args.interfaces_z,
        'Sigma_t_fuel': args.sigma_t_fuel,
        'Sigma_s_fuel': args.sigma_s_fuel,
        'nu_sigma_f_fuel': args.nu_sigma_f_fuel,
        'Sigma_t_ref': args.sigma_t_ref,
        'Sigma_s_ref': args.sigma_s_ref,
        'nu': args.nu,
        'nx': args.nx,
        'ny': args.ny,
        'nz': args.nz,
        'particles': args.particles,
        'batches': args.batches,
        'inactive': args.inactive,
        'seed': args.seed,
    }

    try:
        res = solve_openmc_3d_8region(config)
        save_results(res, args.output)
        write_provenance(res, config, args.output)
    except ImportError:
        print("\n[WARNING] OpenMC not available. Please install: pip install openmc")
        sys.exit(1)
    except Exception as e:
        import traceback
        traceback.print_exc()
        sys.exit(1)

    print("\n" + "=" * 60 + "\n DONE \n" + "=" * 60)


if __name__ == '__main__':
    main()
