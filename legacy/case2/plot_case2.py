#!/usr/bin/env python3
"""
plot_case2.py
1D 本征值问题：四种训练策略对比 + SN32 有限差分参考解验证
PDF 学术发表版 — 美观整洁优化 (刻度朝内，半透明序号，紧凑布局)
参考解: sn32_CASE2_eigenvalue.npz (由 sn32_eigenvalue_CASE2.py 生成, k_eff = 1.386017)
"""

import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# ============================================================
# 0. 用户配置区
# ============================================================
BASE_DIR = "."
REF_FILE = "sn32_CASE2_eigenvalue.npz"     # SN32 基准 (原: openmc_CASE2_eigenvalue.npz)
OUTPUT_NAME = "eigenvalue_1d_comparison_2x4_with_ref.pdf"

SEEDS = [10, 20, 30, 40, 50, 60, 70, 80, 90]

MODES = {
    "Iterative+Hard": {
        "pattern": "EIG_all_hard_buffer_SN16_NIN4000_HID256_BSR10_LR5_Dta2_Kite100_SEED{seed}",
        "color": "#d62728",
        "linestyle": "-",
    },
    "Iterative+Soft": {
        "pattern": "EIG_all_soft_buffer_SN16_NIN4000_HID256_BSR10_LR5_Dta2_Kite100_SEED{seed}",
        "color": "#2ca02c",
        "linestyle": "-.",
    },
    "Trainable+Hard": {
        "pattern": "EIG_all_hard_buffer_SN16_NIN4000_HID256_BSR10_LR5_Dta2_Ktra100_SEED{seed}",
        "color": "#1f77b4",
        "linestyle": "--",
    },
    "Trainable+Soft": {
        "pattern": "EIG_all_soft_buffer_SN16_NIN4000_HID256_BSR10_LR5_Dta2_Ktra100_SEED{seed}",
        "color": "#ff7f0e",
        "linestyle": ":",
    },
}

# ============================================================
# 1. 绘图风格设置（学术发表优化版）
# ============================================================
rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
rcParams['font.size'] = 10
rcParams['axes.unicode_minus'] = False
rcParams['mathtext.fontset'] = 'stix'
rcParams['figure.dpi'] = 150
rcParams['savefig.dpi'] = 300

# 线条和边框
rcParams['axes.linewidth'] = 0.8
rcParams['xtick.major.width'] = 0.8
rcParams['ytick.major.width'] = 0.8

# 刻度线朝内，四周均显示
rcParams['xtick.direction'] = 'in'
rcParams['ytick.direction'] = 'in'
rcParams['xtick.top'] = True
rcParams['ytick.right'] = True

# 网格线虚线
rcParams['axes.grid'] = True
rcParams['grid.alpha'] = 0.3
rcParams['grid.linestyle'] = '--'

# ============================================================
# 2. 加载参考解
# ============================================================
def load_reference(ref_path):
    if not os.path.exists(ref_path):
        alt_path = os.path.join(BASE_DIR, ref_path)
        if os.path.exists(alt_path):
            ref_path = alt_path
        else:
            print(f"[WARN] 参考文件未找到: {ref_path}")
            return None
    data = np.load(ref_path)
    ref = {
        'x': data['x'],
        'scalar_flux': data['scalar_flux'],
        'keff': float(data['keff']) if 'keff' in data.files else None,
        'keff_std': float(data['keff_std']) if 'keff_std' in data.files else None,
    }
    phi = ref['scalar_flux']
    ref['scalar_flux_norm'] = phi / np.mean(phi)
    if ref['keff_std'] is not None:
        print(f"[INFO] 参考解加载成功: k_eff = {ref['keff']:.6f} +/- {ref['keff_std']:.6f}")
    else:
        print(f"[INFO] 参考解加载成功: k_eff = {ref['keff']:.6f} (SN32 确定性解, 无统计误差)")
    return ref

# ============================================================
# 3. 加载 PINN 历史数据
# ============================================================
def load_histories(mode_cfg, seeds, base_dir):
    histories = []
    for seed in seeds:
        folder = os.path.join(base_dir, mode_cfg["pattern"].format(seed=seed))
        npz_path = os.path.join(folder, "rls.npz")
        if not os.path.exists(npz_path):
            alt = glob.glob(os.path.join(base_dir, f"*{mode_cfg['pattern'].format(seed=seed)}*"))
            if alt:
                npz_path = os.path.join(alt[0], "rls.npz")
            else:
                print(f"  [WARN] 缺失: {mode_cfg['pattern'].format(seed=seed)}")
                continue
        data = np.load(npz_path)
        histories.append({k: data[k] for k in data.files})
    return histories

def align_and_stats(histories, key):
    if not histories:
        return None, None, None
    min_len = min(len(h['epoch']) for h in histories)
    epochs = histories[0]['epoch'][:min_len]
    vals = np.stack([h[key][:min_len] for h in histories])
    return epochs, vals.mean(axis=0), vals.std(axis=0)

def get_final_values(histories, key):
    if not histories:
        return np.array([])
    return np.array([h[key][-1] for h in histories])

# ============================================================
# 4. 通用函数：子图内部左上角标注序号
# ============================================================
def add_panel_label(ax, label, x=-0.25, y=1.05):
    """在 axes 内部左上角放置 标签，带半透明白底防遮挡"""
    ax.text(x, y, label,
            transform=ax.transAxes,
            fontsize=15, fontweight='bold',
            verticalalignment='top',
            horizontalalignment='left',
            bbox=dict(boxstyle='square,pad=0.2', facecolor='white', edgecolor='none', alpha=0.7))

# ============================================================
# 5. 主程序
# ============================================================
print("=" * 70)
print("Loading reference solution...")
ref_data = load_reference(REF_FILE)
KEFF_REF = ref_data['keff'] if ref_data else 1.048

print("\nLoading PINN data...")
all_data = {}
for mode_name, cfg in MODES.items():
    hist = load_histories(cfg, SEEDS, BASE_DIR)
    all_data[mode_name] = hist
    print(f"  {mode_name}: {len(hist)}/{len(SEEDS)} runs loaded")

# ============================================================
# 6. 创建参考解插值函数
# ============================================================
phi_ref_interp = None
if ref_data is not None:
    x_ref = ref_data['x']
    phi_ref_norm = ref_data['scalar_flux_norm']
    def phi_ref_interp(x_new):
        return np.interp(np.asarray(x_new).flatten(), x_ref, phi_ref_norm)
    print("[INFO] 参考解插值函数已创建")
else:
    print("[WARN] 无参考解，图(f)将跳过")

# ============================================================
# 7. 绘图：2 x 4 组图 (PDF 美观整洁版)
# ============================================================
fig, axes = plt.subplots(2, 4, figsize=(12, 6), sharex=False)

# 精确控制边距与间距，不使用 tight 以保证 PDF 尺寸稳定
fig.subplots_adjust(top=0.88, bottom=0.11, left=0.06, right=0.97,
                    hspace=0.45, wspace=0.32)

labels = list(MODES.keys())
legend_handles = []
legend_labels = []

def plot_with_shade(ax, epochs, mean, std, color, ls, label, logy=False):
    if epochs is None:
        return None
    if logy:
        line, = ax.semilogy(epochs, mean, color=color, linestyle=ls, label=label, lw=1.6)
    else:
        line, = ax.plot(epochs, mean, color=color, linestyle=ls, label=label, lw=1.6)
    return line

# ---------- (a) k_eff 收敛 ----------
ax = axes[0, 0]
for mode_name in labels:
    cfg = MODES[mode_name]
    ep, mean, std = align_and_stats(all_data[mode_name], 'k_eff')
    line = plot_with_shade(ax, ep, mean, std, cfg['color'], cfg['linestyle'], mode_name)
    if line is not None and len(legend_handles) < len(labels):
        legend_handles.append(line)
        legend_labels.append(mode_name)
ax.axhline(KEFF_REF, color='black', linestyle='--', lw=1.2)
ax.set_ylabel(r"$k_{\mathrm{eff}}$", fontsize=11)
ax.set_xlabel("Epoch", fontsize=10)
add_panel_label(ax, "(a)")

# ---------- (b) k_eff 相对误差 ----------
ax = axes[0, 1]
for mode_name in labels:
    cfg = MODES[mode_name]
    ep, mean, std = align_and_stats(all_data[mode_name], 'keff_err')
    plot_with_shade(ax, ep, mean, std, cfg['color'], cfg['linestyle'], mode_name, logy=True)
ax.set_ylabel(r"$k_{\mathrm{eff}}$ Relative Error", fontsize=11)
ax.set_xlabel("Epoch", fontsize=10)
add_panel_label(ax, "(b)")

# ---------- (c) PDE 残差损失 ----------
ax = axes[0, 2]
for mode_name in labels:
    cfg = MODES[mode_name]
    ep, mean, std = align_and_stats(all_data[mode_name], 'loss_pde')
    plot_with_shade(ax, ep, mean, std, cfg['color'], cfg['linestyle'], mode_name, logy=True)
ax.set_ylabel("PDE Residual Loss", fontsize=11)
ax.set_xlabel("Epoch", fontsize=10)
add_panel_label(ax, "(c)")

# ---------- (d) BC 损失 ----------
ax = axes[0, 3]
for mode_name in labels:
    cfg = MODES[mode_name]
    ep, mean, std = align_and_stats(all_data[mode_name], 'loss_bc')
    plot_with_shade(ax, ep, mean, std, cfg['color'], cfg['linestyle'], mode_name, logy=True)
ax.set_ylabel("Boundary Condition Loss", fontsize=11)
ax.set_xlabel("Epoch", fontsize=10)
add_panel_label(ax, "(d)")

# ---------- (e) 标量通量 RMSE ----------
ax = axes[1, 0]
for mode_name in labels:
    cfg = MODES[mode_name]
    ep, mean, std = align_and_stats(all_data[mode_name], 'flux_rmse')
    plot_with_shade(ax, ep, mean, std, cfg['color'], cfg['linestyle'], mode_name, logy=True)
ax.set_ylabel("Scalar Flux RMSE", fontsize=11)
ax.set_xlabel("Epoch", fontsize=10)
add_panel_label(ax, "(e)")

# ---------- (f) 标量通量相对误差空间分布 ----------
ax = axes[1, 1]
for mode_name in labels:
    cfg = MODES[mode_name]
    hist = all_data[mode_name]
    if not hist or phi_ref_interp is None:
        continue
    mid_idx = len(hist) // 2
    x = hist[mid_idx]['flux_x_coord']
    phi = hist[mid_idx]['flux_x']
    phi_ref = phi_ref_interp(x)
    rel_err = np.abs(phi - phi_ref) / (np.abs(phi_ref) + 1e-12)
    ax.semilogy(x, rel_err, color=cfg['color'], linestyle=cfg['linestyle'], label=mode_name, lw=1.6)
ax.set_ylabel(r"$|\phi_{\mathrm{PINN}}-\phi_{\mathrm{ref}}|/|\phi_{\mathrm{ref}}|$", fontsize=10)
ax.set_xlabel(r"$x$", fontsize=10)
add_panel_label(ax, "(f)")

# ---------- (g) keff 最终值柱状图 ----------
ax = axes[1, 2]
keff_means, keff_stds = [], []
rmse_means, rmse_stds = [], []
for mode_name in labels:
    hist = all_data[mode_name]
    if not hist:
        keff_means.append(0); keff_stds.append(0)
        rmse_means.append(0); rmse_stds.append(0)
        continue
    k = get_final_values(hist, 'k_eff')
    r = get_final_values(hist, 'flux_rmse')
    keff_means.append(k.mean()); keff_stds.append(k.std())
    rmse_means.append(r.mean()); rmse_stds.append(r.std())

x_pos = np.arange(len(labels))
width = 0.6
ax.bar(x_pos, keff_means, width, yerr=keff_stds,
       color=[MODES[l]['color'] for l in labels],
       edgecolor='black', linewidth=0.6, capsize=3, alpha=0.85)
ax.axhline(KEFF_REF, color='black', linestyle='--', lw=1.2)
ax.set_ylabel(r"$k_{\mathrm{eff}}$", fontsize=11)
ax.set_xticks(x_pos)
ax.set_xticklabels([l.replace('+', '\n+') for l in labels], fontsize=8)
add_panel_label(ax, "(g)")
ax.set_ylim(1.35, 1.40)

# ---------- (h) RMSE 最终值柱状图 ----------
ax = axes[1, 3]
ax.bar(x_pos, np.array(rmse_means)*100., width,
       yerr=np.array(rmse_stds)*100,
       color=[MODES[l]['color'] for l in labels],
       edgecolor='black', linewidth=0.6, capsize=3, alpha=0.85)
ax.set_ylabel("Flux RMSE (%)", fontsize=11)
ax.set_xticks(x_pos)
ax.set_xticklabels([l.replace('+', '\n+') for l in labels], fontsize=8)
add_panel_label(ax, "(h)")

# ============================================================
# 7.1 统一图例置于图片最上部
# ============================================================
ref_line = plt.Line2D([0.25], [0.25], color='black', linestyle='--', lw=1.2,
                      label=rf"Reference (SN32)")
legend_handles.append(ref_line)
legend_labels.append(rf"Reference (SN32)")

fig.legend(handles=legend_handles, labels=legend_labels,
           loc='lower center',
           bbox_to_anchor=(0.5, 0.92),    # 精确对齐顶部区域
           ncol=5,
           fontsize=9.5,
           frameon=True,
           edgecolor='black',
           fancybox=False,
           borderpad=0.6,
           handlelength=2.5,
           columnspacing=2.5)

# 使用标准保存方式，避免裁剪或拉伸
plt.savefig(OUTPUT_NAME, format='pdf')
print(f"\n[SAVED] {os.path.abspath(OUTPUT_NAME)}")

# ============================================================
# 8. 终端输出详细对比
# ============================================================
print("\n" + "=" * 70)
print("DETAILED COMPARISON WITH SN32 REFERENCE")
print("=" * 70)
print(f"Reference: k_eff = {KEFF_REF:.6f}")
print("-" * 70)
print(f"{'Strategy':<20} {'k_eff (mean+/-std)':<20} {'Rel.Err (mean+/-std)':<22} {'Flux RMSE (mean+/-std)':<22}")
print("-" * 70)
for mode_name in labels:
    hist = all_data[mode_name]
    if not hist:
        print(f"{mode_name:<20} {'N/A':<20} {'N/A':<22} {'N/A':<22}")
        continue
    k = get_final_values(hist, 'k_eff')
    e = get_final_values(hist, 'keff_err')
    f = get_final_values(hist, 'flux_rmse')
    print(f"{mode_name:<20} {k.mean():.5f}+/-{k.std():.5f} "
          f"{e.mean():.2e}+/-{e.std():.2e} {f.mean():.2e}+/-{f.std():.2e}")
print("=" * 70)

# ============================================================
# 8.1 新增：三种核心误差指标汇总 (keff误差pcm, RMSE%, 最大误差%)
# ============================================================
print("\n" + "=" * 70)
print("SUMMARY: keff误差(pcm) | 通量RMSE(%) | 通量最大误差(%)")
print("=" * 70)
print(f"{'Strategy':<20} {'keff误差(pcm)':<18} {'通量RMSE(%)':<16} {'通量最大误差(%)':<18}")
print("-" * 70)

for mode_name in labels:
    hist = all_data[mode_name]
    if not hist:
        print(f"{mode_name:<20} {'N/A':<18} {'N/A':<16} {'N/A':<18}")
        continue

    # --- 1. keff 误差 (pcm) ---
    k_final = get_final_values(hist, 'k_eff')
    keff_err_pcm = np.abs(k_final - KEFF_REF) * 1e5  # 转换为 pcm
    keff_err_mean = keff_err_pcm.mean()
    keff_err_std = keff_err_pcm.std()

    # --- 2. 通量 RMSE (%) ---
    rmse_final = get_final_values(hist, 'flux_rmse')
    rmse_pct_mean = rmse_final.mean() * 100
    rmse_pct_std = rmse_final.std() * 100

    # --- 3. 通量最大误差 (%) ---
    max_errs = []
    for h in hist:
        if 'flux_x' in h and 'flux_x_coord' in h and phi_ref_interp is not None:
            x = h['flux_x_coord']
            phi_pinn = h['flux_x']
            phi_ref = phi_ref_interp(x)
            # 相对误差，避免除零
            rel_err = np.abs(phi_pinn - phi_ref) / (np.abs(phi_ref) + 1e-12)
            max_errs.append(np.max(rel_err) * 100)
    if max_errs:
        max_err_mean = np.mean(max_errs)
        max_err_std = np.std(max_errs)
    else:
        max_err_mean = None
        max_err_std = None

    # 格式化输出
    keff_str = f"{keff_err_mean:.2f}±{keff_err_std:.2f}"
    rmse_str = f"{rmse_pct_mean:.2f}±{rmse_pct_std:.2f}"
    max_str = f"{max_err_mean:.2f}±{max_err_std:.2f}" if max_err_mean is not None else "N/A"

    print(f"{mode_name:<20} {keff_str:<18} {rmse_str:<16} {max_str:<18}")

print("-" * 70)
print("注: keff误差 = |k_eff_PINN - k_eff_ref| × 10⁵ (pcm)")
print("    通量RMSE   = 相对均方根误差 (flux_rmse × 100%)")
print("    最大误差   = max_x |φ_PINN(x) - φ_ref(x)| / |φ_ref(x)| × 100%")
print("=" * 70)