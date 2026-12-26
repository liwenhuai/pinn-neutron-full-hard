#!/usr/bin/env python3
"""
1-D single-group fixed source transport in a slab (沿 Z 轴放置)
Reflective boundary at z=0, Vacuum boundary at z=1
Q_ext = 1.0 n/(cm^3 s)
Outputs: scalar flux + angular flux (SN32, mu_z = cos(theta_z)) -> openmc_case1A.npz
"""
import numpy as np
import openmc
import openmc.mgxs

# ---------------- 用户参数 ----------------
Sigma_t = 1.0
Sigma_s = 0.7
nuSigma_f = 0
nu = 2.5
Sigma_f = nuSigma_f / nu

Lz = 1.0           # 板厚度 [cm] (沿 Z 轴)
nx = 100           # 1D空间网格数
Q_ext = 1.0        # 外源强度 [n/(cm^3 s)]

particles = 1000000
batches = 100
# -----------------------------------------

# 1. 单群能量结构
groups = openmc.mgxs.EnergyGroups([0.0, 20.0e6])

# 2. 截面数据
xsdata = openmc.XSdata('mat_xs', groups)
xsdata.order = 0
xsdata.set_total([Sigma_t])
xsdata.set_absorption([Sigma_t - Sigma_s])
xsdata.set_scatter_matrix([[[Sigma_s]]])
xsdata.set_nu_fission([nuSigma_f])
xsdata.set_fission([Sigma_f])
xsdata.set_chi([1.0])

mg_lib = openmc.MGXSLibrary(groups)
mg_lib.add_xsdata(xsdata)
mg_lib.export_to_hdf5('mgxs_1d_A.h5')

# 3. 材料
mat = openmc.Material(name='slab')
mat.set_density('macro', 1.0)
mat.add_macroscopic('mat_xs')
materials = openmc.Materials([mat])
materials.cross_sections = 'mgxs_1d_A.h5'
materials.export_to_xml()

# 4. 几何 —— 1D平板沿 Z 轴放置
#    X、Y 方向反射边界（厚度 1cm，模拟无限大）
#    Z 方向：0 处反射，Lz 处真空
x_min = openmc.XPlane(0.0, boundary_type='reflective')
x_max = openmc.XPlane(1.0, boundary_type='reflective')
y_min = openmc.YPlane(0.0, boundary_type='reflective')
y_max = openmc.YPlane(1.0, boundary_type='reflective')
z_min = openmc.ZPlane(0.0, boundary_type='reflective')
z_max = openmc.ZPlane(Lz, boundary_type='vacuum')

cell = openmc.Cell(fill=mat, region=+x_min & -x_max & +y_min & -y_max & +z_min & -z_max)
geometry = openmc.Geometry([cell])
geometry.export_to_xml()

# 5. 运行设置 - 固定源模式
settings = openmc.Settings()
settings.run_mode = 'fixed source'
settings.batches = batches
settings.particles = particles
settings.energy_mode = 'multi-group'
settings.cross_sections = 'mgxs_1d_A.h5'

source = openmc.IndependentSource()
# 源均匀分布在 1x1xLz 体积内
source.space = openmc.stats.Box([0.0, 0.0, 0.0], [1.0, 1.0, Lz])
source.angle = openmc.stats.Isotropic()
source.energy = openmc.stats.Discrete([1.0e6], [1.0])
source.strength = Q_ext
settings.source = source
settings.export_to_xml()

# 6. 计数器：1D标通量 + 角通量 (SN32)
tallies = openmc.Tallies()

# 空间网格过滤器 —— 沿 Z 轴
mesh = openmc.RegularMesh()
mesh.dimension = [1, 1, nx]
mesh.lower_left = [0.0, 0.0, 0.0]
mesh.upper_right = [1.0, 1.0, Lz]
mesh_filter = openmc.MeshFilter(mesh)

# 6.1 标通量 tally
tally = openmc.Tally(name='scalar_flux')
tally.filters = [mesh_filter]
tally.scores = ['flux']
tallies.append(tally)

# 6.2 角通量 tally —— SN32
# PolarFilter 极角相对于 Z 轴，mu_z = cos(theta_z)
# 构造 32 个等 mu_z 区间
mu_z_edges = np.linspace(1.0, -1.0, 33)          # 32 个区间边界
theta_edges = np.arccos(mu_z_edges)              # [0, pi]，升序，符合 PolarFilter 要求

polar_filter = openmc.PolarFilter(theta_edges)
azimuthal_filter = openmc.AzimuthalFilter([-np.pi, np.pi])  # 1 个方位角分箱

angular_tally = openmc.Tally(name='angular_flux')
angular_tally.filters = [mesh_filter, polar_filter, azimuthal_filter]
angular_tally.scores = ['flux']
tallies.append(angular_tally)

tallies.export_to_xml()

# 7. 运行模拟
print("开始1D固定源 OpenMC计算...")
openmc.run()

# 8. 后处理
with openmc.StatePoint(f'statepoint.{batches}.h5') as sp:
    # 标通量: shape (1, 1, nx) -> squeeze to (nx,)
    scalar_tally = sp.get_tally(name='scalar_flux')
    scalar_flux_avg = scalar_tally.get_values().squeeze()  # (nx,)

    # 角通量: shape (1, 1, nx, 32, 1, 1) -> reshape to (nx, 32)
    angular_tally = sp.get_tally(name='angular_flux')
    angular_flux_avg = angular_tally.get_values().squeeze()  # (nx, 32, 1) 或 (nx, 32)
    if angular_flux_avg.ndim == 2:
        angular_flux_avg = angular_flux_avg.reshape(nx, 32)
    else:
        angular_flux_avg = angular_flux_avg.reshape(nx, 32)

# 9. 标通量插值转化为坐标点值
z_centers = np.linspace(0.5*Lz/nx, Lz - 0.5*Lz/nx, nx)
z_points = np.linspace(0, Lz, nx)

flux_points = np.interp(z_points, z_centers, scalar_flux_avg)
flux_points[0] = scalar_flux_avg[0]
flux_points[-1] = scalar_flux_avg[-1]

# 10. 角通量后处理
delta_mu_z = np.abs(np.diff(mu_z_edges))        # (32,), = 2/32 = 0.0625
delta_omega = 2.0 * np.pi * delta_mu_z          # (32,), 立体角 [sr]

# 角通量密度 = 积分通量 / 立体角
# 注意：OpenMC 固定源 tally 输出是 per source particle，需乘以源强 Q_ext 得到物理单位
angular_flux = angular_flux_avg / delta_omega[np.newaxis, :] * Q_ext  # (nx, 32)

# mu_z 区间中心作为离散角度坐标
mu_z_centers = 0.5 * (mu_z_edges[:-1] + mu_z_edges[1:])  # (32,)

# 验证：角通量按角度积分应恢复标通量
angular_integral = np.sum(angular_flux * delta_omega, axis=1)
rel_diff = np.max(np.abs(angular_integral - scalar_flux_avg * Q_ext) / (scalar_flux_avg * Q_ext + 1e-15))
print(f"验证：角通量积分与标通量最大相对偏差 = {rel_diff:.4e}")

# 11. 保存结果
np.savez('openmc_case1A.npz',
         x=z_points,                       # 统一用 x 命名，与 PINN 一致
         scalar_flux=flux_points * Q_ext,  # 乘以源强得物理单位
         x_centers=z_centers,
         mu_z=mu_z_centers,                # 现在 mu_z 就是 1D 输运方程的 mu
         angular_flux=angular_flux,          # (nx, 32)，单位 n/(cm^2 s sr)
         delta_omega=delta_omega)
print('计算完成! 数据已保存至 openmc_case1A.npz')
