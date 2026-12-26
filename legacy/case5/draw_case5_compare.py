#!/usr/bin/env python3
# draw_case5_compare.py
# 2D 正问题三方法对比绘图：Hard-IE / Hard-CHAR / Soft（3x4 子图布局）
#
# 布局设计（服务于论文 CASE5 消融叙事）：
#   第一行：(a) keff 收敛  (b) keff 误差  (c) 通量 RMSE 收敛  (d) 参考通量
#   第二行：(e) IE 通量    (f) CHAR 通量  (g) Soft 通量       (h) 空间对角线剖面
#   第三行：(i) IE 误差    (j) CHAR 误差  (k) Soft 误差       (l) 对角线误差对比
# 关键图：(h)(l) 直接展示真空角（t->1）段 IE 与 CHAR 的差异
#
# 用法：
#   python draw_case5_compare.py --ref sn_2d_reference.npz \
#       --hard-ie-dirs  case2d_xxx_ie_s10 case2d_xxx_ie_s20 ... \
#       --hard-char-dirs case2d_xxx_char_s10 case2d_xxx_char_s20 ... \
#       --soft-dirs case2d_xxx_soft_s10 case2d_xxx_soft_s20 ... \
#       --output case5_compare_3x4.pdf
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.interpolate import RegularGridInterpolator

# ----------------------------------------------------------------------
# 数据加载（与 draw_case6.py 相同的约定）
# ----------------------------------------------------------------------
def load_reference(ref_path):
    ref_npz = np.load(ref_path)
    phi_ref = ref_npz['scalar_flux'] if 'scalar_flux' in ref_npz else ref_npz['phi']
    phi_ref_norm = phi_ref / np.mean(phi_ref)
    keff_ref = float(ref_npz['keff']) if 'keff' in ref_npz else 0.0
    return ref_npz['x'], ref_npz['y'], phi_ref_norm, keff_ref

def interpolate_to_ref(phi, x_p, y_p, ref_x, ref_y):
    if phi.shape != (len(ref_x), len(ref_y)):
        interpolator = RegularGridInterpolator((x_p, y_p), phi,
                                               bounds_error=False, fill_value=0.0)
        X_ref, Y_ref = np.meshgrid(ref_x, ref_y, indexing='ij')
        points = np.stack([X_ref.ravel(), Y_ref.ravel()], axis=-1)
        phi = interpolator(points).reshape(len(ref_x), len(ref_y))
    return phi

def load_case_results(case_dir, ref_x, ref_y, phi_ref_norm):
    case_dir = os.path.join("case2d_results", case_dir)
    data = {}

    output_files = [f for f in os.listdir(case_dir)
                    if f.endswith('.npz') and 'output' in f.lower()]
    output_path = (os.path.join(case_dir, output_files[0]) if output_files
                   else os.path.join(case_dir, 'output.npz'))
    if not os.path.exists(output_path):
        print(f"Warning: {output_path} not found.")
        return None
    out_npz = np.load(output_path)
    phi = out_npz['scalar_flux']
    phi_norm = phi / np.mean(phi)
    phi_norm = interpolate_to_ref(phi_norm, out_npz['x'], out_npz['y'], ref_x, ref_y)
    data['x'] = ref_x
    data['y'] = ref_y
    data['phi_norm'] = phi_norm
    data['keff'] = float(out_npz['keff'])

    outer_files = [f for f in os.listdir(case_dir) if 'outer_history' in f]
    data['outer'] = ({k: np.load(os.path.join(case_dir, outer_files[0]))[k]
                      for k in np.load(os.path.join(case_dir, outer_files[0])).files}
                     if outer_files else None)

    # 扫描 checkpoint 计算每次外迭代的 RMSE
    ckpt_files = [f for f in os.listdir(case_dir)
                  if f.endswith('.pt') and 'outer' in f]
    def get_outer_iter(fn):
        try:
            return int(fn.split('outer_')[-1].split('.')[0])
        except Exception:
            return 0
    ckpt_files.sort(key=get_outer_iter)

    history_rmse = []
    for ckpt_file in ckpt_files:
        try:
            ckpt = torch.load(os.path.join(case_dir, ckpt_file), map_location='cpu')
            phi_old = ckpt['phi_old']
            ckpt_args = ckpt.get('args', {})
            x_end = ckpt_args.get('x_end', 1.0) if isinstance(ckpt_args, dict) else 1.0
            y_end = ckpt_args.get('y_end', 1.0) if isinstance(ckpt_args, dict) else 1.0
            nx_g, ny_g = phi_old.shape
            phi_old_interp = interpolate_to_ref(phi_old,
                                                np.linspace(0, x_end, nx_g),
                                                np.linspace(0, y_end, ny_g),
                                                ref_x, ref_y)
            history_rmse.append(np.sqrt(np.mean((phi_old_interp - phi_ref_norm) ** 2)))
        except Exception as e:
            print(f"Warning: Failed to process {ckpt_file}: {e}")
    data['history_rmse'] = np.array(history_rmse)
    return data

def load_group(dirs, ref_x, ref_y, phi_ref_norm):
    group = [load_case_results(d, ref_x, ref_y, phi_ref_norm) for d in dirs]
    return [d for d in group if d is not None]

def avg_phi(data_list):
    return np.mean([d['phi_norm'] for d in data_list], axis=0)

def avg_history_rmse(data_list):
    ls = [d['history_rmse'] for d in data_list if len(d['history_rmse']) > 0]
    if not ls:
        return None
    m = min(len(x) for x in ls)
    return np.mean([x[:m] for x in ls], axis=0)

def compute_relative_error(phi_pinn, phi_ref):
    return np.abs(phi_pinn - phi_ref) / (np.abs(phi_ref) + 1e-12)

def diag_profile(phi, x, y, n=200):
    """空间对角线剖面：(0,0)->(Lx,Ly)，返回 t 与插值"""
    interp = RegularGridInterpolator((x, y), phi, bounds_error=False, fill_value=np.nan)
    t = np.linspace(0.0, 1.0, n)
    pts = np.stack([t * x.max(), t * y.max()], axis=-1)
    return t, interp(pts)

# 三方法统一的绘图样式（兼顾灰度打印：颜色+线型+标记三重区分）
STYLE = {
    'ie':   dict(color='tab:blue',   ls='-',  marker='o', ms=4, label='Hard-IE'),
    'char': dict(color='tab:green',  ls='--', marker='^', ms=4, label='Hard-CHAR'),
    'soft': dict(color='tab:red',    ls=':',  marker='s', ms=4, label='Soft'),
}

def main():
    parser = argparse.ArgumentParser(
        description="3x4 comparison for Hard-IE vs Hard-CHAR vs Soft (2D forward)")
    parser.add_argument('--ref', type=str, default="sn_2d_reference.npz")
    parser.add_argument('--hard-ie-dirs',   type=str, nargs='+', required=True)
    parser.add_argument('--hard-char-dirs', type=str, nargs='+', required=True)
    parser.add_argument('--soft-dirs',      type=str, nargs='+', required=True)
    parser.add_argument('--output', type=str, default='case5_compare_3x4.pdf')
    args = parser.parse_args()

    x_ref, y_ref, phi_ref_norm, keff_ref = load_reference(args.ref)
    ie_data   = load_group(args.hard_ie_dirs,   x_ref, y_ref, phi_ref_norm)
    char_data = load_group(args.hard_char_dirs, x_ref, y_ref, phi_ref_norm)
    soft_data = load_group(args.soft_dirs,      x_ref, y_ref, phi_ref_norm)
    groups = {'ie': ie_data, 'char': char_data, 'soft': soft_data}
    print(f"Loaded IE={len(ie_data)}, CHAR={len(char_data)}, Soft={len(soft_data)}")
    print(f"Reference k_eff: {keff_ref:.6f}")

    fig = plt.figure(figsize=(20, 14))
    gs = GridSpec(3, 4, figure=fig, hspace=0.32, wspace=0.32)
    extent = [x_ref.min(), x_ref.max(), y_ref.min(), y_ref.max()]
    vmax_phi = np.max(phi_ref_norm) * 1.1
    vmax_err = 0.5

    # ================= 第一行：收敛曲线 + 参考通量 =================
    # (a) keff 收敛
    ax = fig.add_subplot(gs[0, 0])
    for key, dl in groups.items():
        if dl and dl[0]['outer'] is not None and 'k_eff' in dl[0]['outer']:
            st = STYLE[key]
            ax.plot(dl[0]['outer']['outer_iter'], dl[0]['outer']['k_eff'],
                    color=st['color'], ls=st['ls'], marker=st['marker'],
                    ms=st['ms'], label=st['label'])
    ax.axhline(keff_ref, color='k', ls='-.', label='Ref.')
    ax.set_xlabel("Outer Iteration"); ax.set_ylabel(r"$k_{\mathrm{eff}}$")
    ax.set_title(r"(a)")
    ax.legend(); ax.grid(True, alpha=0.3)

    # (b) keff 误差
    ax = fig.add_subplot(gs[0, 1])
    for key, dl in groups.items():
        if dl and dl[0]['outer'] is not None and 'k_eff' in dl[0]['outer']:
            st = STYLE[key]
            ax.semilogy(dl[0]['outer']['outer_iter'],
                        np.abs(dl[0]['outer']['k_eff'] - keff_ref),
                        color=st['color'], ls=st['ls'], marker=st['marker'],
                        ms=st['ms'], label=st['label'])
    ax.set_xlabel("Outer Iteration"); ax.set_ylabel(r"$|k_{\mathrm{eff}}-k_{\mathrm{ref}}|$")
    ax.set_title(r"(b)  ")
    ax.legend(); ax.grid(True, alpha=0.3)

    # (c) 通量 RMSE 收敛
    ax = fig.add_subplot(gs[0, 2])
    for key, dl in groups.items():
        rm = avg_history_rmse(dl)
        if rm is not None:
            st = STYLE[key]
            ax.semilogy(range(1, len(rm) + 1), rm,
                        color=st['color'], ls=st['ls'], marker=st['marker'],
                        ms=st['ms'], label=st['label'])
    ax.set_xlabel("Outer Iteration"); ax.set_ylabel("Flux RMSE")
    ax.set_title("(c) ")
    ax.legend(); ax.grid(True, alpha=0.3)

    # (d) 参考通量
    ax = fig.add_subplot(gs[0, 3])
    im = ax.imshow(phi_ref_norm.T, extent=extent, origin='lower',
                   cmap='viridis', vmin=0, vmax=vmax_phi)
    ax.set_title("(d)")
    ax.set_xlabel("x (cm)"); ax.set_ylabel("y (cm)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # ================= 第二行：三方法通量 + 对角线剖面 =================
    phi_avg = {k: avg_phi(dl) for k, dl in groups.items() if dl}
    for col, (key, name) in enumerate([('ie', 'Hard-IE'), ('char', 'Hard-CHAR'),
                                       ('soft', 'Soft')]):
        ax = fig.add_subplot(gs[1, col])
        im = ax.imshow(phi_avg[key].T, extent=extent, origin='lower',
                       cmap='viridis', vmin=0, vmax=vmax_phi)
        ax.set_title(f"({chr(101 + col)}) {name} ")
        ax.set_xlabel("x (cm)"); ax.set_ylabel("y (cm)")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # (h) 空间对角线剖面（关键图：真空角段 IE vs CHAR）
    ax = fig.add_subplot(gs[1, 3])
    t_d, phi_d_ref = diag_profile(phi_ref_norm, x_ref, y_ref)
    ax.plot(t_d, phi_d_ref, color='k', ls='-.', lw=2, label='Ref.')
    for key in ['ie', 'char', 'soft']:
        if key in phi_avg:
            st = STYLE[key]
            _, phi_d = diag_profile(phi_avg[key], x_ref, y_ref)
            ax.plot(t_d, phi_d, color=st['color'], ls=st['ls'], lw=1.5,
                    label=st['label'])
    ax.set_xlabel("t (diagonal)"); ax.set_ylabel(r"$\phi$ (norm.)")
    ax.set_title("(h) ")
    ax.legend(); ax.grid(True, alpha=0.3)

    # ================= 第三行：三方法误差 + 对角线误差 =================
    for col, (key, name) in enumerate([('ie', 'Hard-IE'), ('char', 'Hard-CHAR'),
                                       ('soft', 'Soft')]):
        ax = fig.add_subplot(gs[2, col])
        err = compute_relative_error(phi_avg[key], phi_ref_norm)
        im = ax.imshow(err.T, extent=extent, origin='lower',
                       cmap='hot_r', vmin=0, vmax=vmax_err)
        ax.set_title(f"({chr(105 + col)}) {name} ")
        ax.set_xlabel("x (cm)"); ax.set_ylabel("y (cm)")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # (l) 对角线误差对比（关键图）
    ax = fig.add_subplot(gs[2, 3])
    for key in ['ie', 'char', 'soft']:
        if key in phi_avg:
            st = STYLE[key]
            _, phi_d = diag_profile(phi_avg[key], x_ref, y_ref)
            err_d = np.abs(phi_d - phi_d_ref) / (np.abs(phi_d_ref) + 1e-12)
            ax.plot(t_d, err_d, color=st['color'], ls=st['ls'], lw=1.5,
                    label=st['label'])
    ax.set_xlabel("t (diagonal)"); ax.set_ylabel("Relative error")
    ax.set_title("(l) ")
    ax.legend(); ax.grid(True, alpha=0.3)

    plt.savefig(args.output, dpi=150, bbox_inches='tight')

    # ================= 统计汇总 =================
    print("\n" + "=" * 78)
    print("SUMMARY: 通量RMSE(%) | 通量最大误差(%) | keff误差(pcm)  (多种子 mean±std)")
    print("=" * 78)
    print(f"{'Method':<12} {'通量RMSE(%)':<22} {'通量最大误差(%)':<22} {'keff误差(pcm)':<22}")
    print("-" * 78)
    phi_ref_mean = np.mean(np.abs(phi_ref_norm))
    for key, name in [('ie', 'Hard-IE'), ('char', 'Hard-CHAR'), ('soft', 'Soft')]:
        dl = groups[key]
        if not dl:
            print(f"{name:<12} {'N/A':<22} {'N/A':<22} {'N/A':<22}")
            continue
        rmse_l, maxerr_l, kefferr_l = [], [], []
        for d in dl:
            diff = d['phi_norm'] - phi_ref_norm
            rmse_l.append(np.sqrt(np.mean(diff ** 2)) / phi_ref_mean * 100)
            maxerr_l.append(np.max(np.abs(diff)) / phi_ref_mean * 100)
            kefferr_l.append(abs(d['keff'] - keff_ref) * 1e5)
        print(f"{name:<12} {np.mean(rmse_l):.2f}±{np.std(rmse_l):.2f}"
              f"{'':<8}{np.mean(maxerr_l):.2f}±{np.std(maxerr_l):.2f}"
              f"{'':<8}{np.mean(kefferr_l):.2f}±{np.std(kefferr_l):.2f}")
    print("=" * 78)
    print(f"Saved to: {args.output}")

if __name__ == '__main__':
    main()
