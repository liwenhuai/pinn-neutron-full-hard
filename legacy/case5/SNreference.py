"""
2D 平面运动模型 SN 有限差分求解器 (Diamond Difference + Power Iteration)
与 PINN 代码完全相同的物理参数，用于排除 2D vs 3D 差异
新增：标准SN离散角度方法（高斯-勒让德）
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import roots_legendre


def generate_standard_sn_angles_2d(sn_order):
    """
    生成标准2D SN离散角度和权重（高斯-勒让德求积）
    
    sn_order: 每个象限的角度数（如S16对应sn_order=4，S24对应sn_order=6）
    
    返回:
        mu_x, mu_y: 方向余弦
        w: 权重（和为 2π）
        phi_a: 方位角 [0, 2π)
    """
    # 在 [-1, 1] 上获取高斯-勒让德点和权重
    xi, wi = roots_legendre(sn_order)
    
    # 映射到第一象限 [0, π/2]
    # xi ∈ [-1, 1]  ->  φ ∈ [0, π/2]
    angles_q1 = (xi + 1) * np.pi / 4
    # 权重变换: dφ = (π/4) dξ, 故 w = wi * (π/4)
    weights_q1 = wi * np.pi / 4
    
    # 四个象限
    all_angles = []
    all_weights = []
    
    # 象限1: [0, π/2]
    all_angles.append(angles_q1)
    all_weights.append(weights_q1)
    
    # 象限2: [π/2, π]   (x方向反射: φ -> π - φ)
    all_angles.append(np.pi - angles_q1)
    all_weights.append(weights_q1)
    
    # 象限3: [π, 3π/2]  (中心对称: φ -> π + φ)
    all_angles.append(np.pi + angles_q1)
    all_weights.append(weights_q1)
    
    # 象限4: [3π/2, 2π] (y方向反射: φ -> 2π - φ)
    all_angles.append(2 * np.pi - angles_q1)
    all_weights.append(weights_q1)
    
    # 合并
    phi_a = np.concatenate(all_angles)
    w = np.concatenate(all_weights)
    
    mu_x = np.cos(phi_a)
    mu_y = np.sin(phi_a)
    
    # 验证：权重和必须等于 2π
    w_sum = w.sum()
    assert abs(w_sum - 2 * np.pi) < 1e-10, f"Weight sum {w_sum} != 2π"
    
    return mu_x, mu_y, w, phi_a


def solve_2d_sn(nx=100, ny=100, n_angles=24, sn_order=4,
                angle_method='uniform', n_outer=500, n_inner=50,
                tol_ke=1e-9, tol_phi=1e-10, verbose=True):
    """
    angle_method: 'uniform'  -> 原有均匀采样（n_angles参数有效）
                  'standard_sn' -> 标准SN离散（sn_order参数有效，总角度=4*sn_order）
    """
    # === 几何 ===
    x_end, y_end = 1.0, 1.0
    dx, dy = x_end/nx, y_end/ny
    xc = (np.arange(nx)+0.5)*dx
    yc = (np.arange(ny)+0.5)*dy

    # === 材料（与 PINN 完全一致）===
    sigma_t   = np.array([1.0, 0.8, 0.9, 0.7])
    sigma_s   = np.array([0.7, 0.75, 0.65, 0.7])
    nu_sigma_f= np.array([0.8, 0.0, 0.7, 0.0])
    sigma_a   = sigma_t - sigma_s

    # === 区域索引 (与代码一致: idx_x * n_regions_y + idx_y) ===
    rid = np.zeros((nx, ny), dtype=int)
    for ix in range(nx):
        for iy in range(ny):
            ixr = 1 if xc[ix] > 0.5 else 0
            iyr = 1 if yc[iy] > 0.5 else 0
            rid[ix, iy] = ixr * 2 + iyr

    st_g  = sigma_t[rid]
    ss_g  = sigma_s[rid]
    nsf_g = nu_sigma_f[rid]
    sa_g  = sigma_a[rid]

    # === 角度离散（两种方法可选）===
    if angle_method == 'uniform':
        # 原有均匀采样
        phi_a = np.linspace(0, 2*np.pi, n_angles+1)[:-1] + np.pi/n_angles
        mu_x = np.cos(phi_a)
        mu_y = np.sin(phi_a)
        w = np.full(n_angles, 2*np.pi/n_angles)
        if verbose:
            print(f"Angle method: Uniform, n_angles={n_angles}")
    elif angle_method == 'standard_sn':
        # 新增标准SN离散
        mu_x, mu_y, w, phi_a = generate_standard_sn_angles_2d(sn_order)
        n_angles = len(mu_x)
        if verbose:
            print(f"Angle method: Standard SN (S{4*sn_order}), n_angles={n_angles}")
    else:
        raise ValueError(f"Unknown angle_method: {angle_method}")

    # === 反射方向映射 ===
    mx_map = np.zeros(n_angles, dtype=int)
    my_map = np.zeros(n_angles, dtype=int)
    for i in range(n_angles):
        for j in range(n_angles):
            if abs(mu_x[j]+mu_x[i])<1e-10 and abs(mu_y[j]-mu_y[i])<1e-10:
                mx_map[i]=j
            if abs(mu_y[j]+mu_y[i])<1e-10 and abs(mu_x[j]-mu_x[i])<1e-10:
                my_map[i]=j

    # === 边界条件（与 PINN 一致）===
    bc_left, bc_right   = 'R', 'V'
    bc_bottom, bc_top   = 'R', 'V'

    # === 初始化 ===
    phi  = np.ones((nx, ny))
    keff = 1.0
    psi_L = np.zeros((ny, n_angles))  # 左边界出射
    psi_R = np.zeros((ny, n_angles))  # 右边界出射
    psi_B = np.zeros((nx, n_angles))  # 下边界出射
    psi_T = np.zeros((nx, n_angles))  # 上边界出射

    history = []

    for outer in range(n_outer):
        keff_old = keff
        phi_old  = phi.copy()

        # 源项: q = (Σ_s * φ + νΣ_f * φ / k) / (2π)
        source = (ss_g * phi + nsf_g * phi / keff) / (2.0 * np.pi)

        # === 内迭代 ===
        for inner in range(n_inner):
            psi_store = np.zeros((nx, ny, n_angles))

            for m in range(n_angles):
                mx, my = mu_x[m], mu_y[m]
                amx, amy = abs(mx), abs(my)

                # 扫描方向
                sx = range(nx) if mx >= 0 else range(nx-1, -1, -1)
                sy = range(ny) if my >= 0 else range(ny-1, -1, -1)

                # 入射边界通量
                if mx > 0:
                    in_x = psi_L[:, mx_map[m]].copy() if bc_left=='R' else np.zeros(ny)
                elif mx < 0:
                    in_x = psi_R[:, mx_map[m]].copy() if bc_right=='R' else np.zeros(ny)
                else:
                    in_x = np.zeros(ny)

                if my > 0:
                    in_y = psi_B[:, my_map[m]].copy() if bc_bottom=='R' else np.zeros(nx)
                elif my < 0:
                    in_y = psi_T[:, my_map[m]].copy() if bc_top=='R' else np.zeros(nx)
                else:
                    in_y = np.zeros(nx)

                # Diamond difference sweep
                for ix in sx:
                    for iy in sy:
                        px = in_x[iy]
                        py = in_y[ix]
                        st = st_g[ix, iy]
                        q  = source[ix, iy]

                        denom = 2*amx/dx + 2*amy/dy + st
                        if denom < 1e-15: denom = 1e-15
                        pa = (q + 2*amx/dx*px + 2*amy/dy*py) / denom
                        pa = max(pa, 0.0)

                        psi_store[ix, iy, m] = pa
                        in_x[iy] = max(2*pa - px, 0.0)
                        in_y[ix] = max(2*pa - py, 0.0)

                # 存储出射边界通量
                if mx > 0:   psi_R[:, m] = in_x
                elif mx < 0: psi_L[:, m] = in_x
                if my > 0:   psi_T[:, m] = in_y
                elif my < 0: psi_B[:, m] = in_y

            # 标通量
            phi_new = np.sum(psi_store * w[np.newaxis, np.newaxis, :], axis=2)
            diff = np.max(np.abs(phi_new - phi)) / (np.max(np.abs(phi_new)) + 1e-15)
            phi = phi_new.copy()
            if diff < tol_phi and inner > 0:
                break

        # 归一化
        pm = phi.mean()
        if pm > 1e-15: phi = phi / pm

        # === k_eff 更新 ===
        prod   = np.sum(nsf_g * phi) * dx * dy
        absorp = np.sum(sa_g  * phi) * dx * dy

        leak = 0.0
        for m in range(n_angles):
            mx, my, wm = mu_x[m], mu_y[m], w[m]
            if bc_right=='V' and mx > 0:  leak += mx*wm*np.sum(psi_R[:,m])*dy
            if bc_left=='V'  and mx < 0:  leak += (-mx)*wm*np.sum(psi_L[:,m])*dy
            if bc_top=='V'   and my > 0:  leak += my*wm*np.sum(psi_T[:,m])*dx
            if bc_bottom=='V'and my < 0:  leak += (-my)*wm*np.sum(psi_B[:,m])*dx

        total = absorp + leak
        k_new = prod / total if total > 1e-15 else keff
        keff  = 0.5*keff_old + 0.5*k_new

        dk    = abs(keff - keff_old)
        dphi  = np.mean((phi - phi_old)**2)

        history.append({'outer':outer+1,'keff':keff,'k_new':k_new,
                        'prod':prod,'absorp':absorp,'leak':leak})

        if verbose and (outer < 5 or outer % 20 == 0 or dk < tol_ke):
            print(f"Out {outer+1:3d}: k={keff:.6f} kn={k_new:.6f} "
                  f"P={prod:.4e} A={absorp:.4e} L={leak:.4e} dk={dk:.1e}")

        if dk < tol_ke and dphi < tol_phi and outer > 5:
            print(f"Converged at outer {outer+1}")
            break

    return keff, phi, xc, yc, rid, history


if __name__ == '__main__':
    print("="*60)
    print("2D Plane SN Solver (Diamond Difference)")
    print("="*60)

    # --- 示例1：原有均匀采样（48个角度）---
    # keff, phi, xc, yc, rid, hist = solve_2d_sn(
    #     nx=200, ny=200, n_angles=48,
    #     angle_method='uniform',
    #     n_outer=500, n_inner=50,
    #     tol_ke=1e-9, tol_phi=1e-10
    # )

    # --- 示例2：新增标准SN离散（S16 = 每个象限4个，共16个）---
    keff, phi, xc, yc, rid, hist = solve_2d_sn(
        nx=200, ny=200, n_angles=200,
        angle_method='uniform',
        n_outer=500, n_inner=50,
        tol_ke=1e-9, tol_phi=1e-10
    )

    print(f"\n{'='*60}")
    print(f"  2D SN k_eff      = {keff:.6f}")
    print(f"  OpenMC (3D) k_eff = 0.727181")
    print(f"  PINN k_eff        ≈ 0.539")
    print(f"  SN vs OpenMC diff = {abs(keff-0.727181)/0.727181*100:.2f}%")
    print(f"  SN vs PINN  diff  = {abs(keff-0.539)/0.539*100:.2f}%")
    print(f"{'='*60}")

    # 保存结果
    np.savez('sn_2d_reference.npz',
             x=xc, y=yc, phi=phi, keff=keff, rid=rid)

    # 绘图
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    im0 = axes[0].imshow(phi.T, extent=[0,1,0,1], origin='lower', cmap='viridis')
    axes[0].set_title(f'2D SN Scalar Flux (k_eff={keff:.6f})')
    axes[0].set_xlabel('x'); axes[0].set_ylabel('y')
    fig.colorbar(im0, ax=axes[0])

    # 区域图
    im1 = axes[1].imshow(rid.T, extent=[0,1,0,1], origin='lower', cmap='tab10')
    axes[1].set_title('Region Map')
    axes[1].set_xlabel('x'); axes[1].set_ylabel('y')
    fig.colorbar(im1, ax=axes[1])

    plt.tight_layout()
    plt.savefig('sn_2d_flux.png', dpi=150)
    plt.close()
    print(f"Plot saved: sn_2d_flux.png")
    print(f"Data saved: sn_2d_reference.npz")