#!/usr/bin/env python3
"""
compare_analys.py — 灵敏度分析 (2×3 子组图)
PDF 学术发表优化版：统一顶部图例，刻度朝内，内部左上角序号
参考解: SN32 有限差分基准 (sn32_case_RV.npz)
说明: 原脚本读取训练时按 OpenMC 基准算好的 flux_rmse；现改为从 rls.npz 中存储的
      最终通量 flux_x / flux_x_coord 出发，用 SN32 基准重新计算最终 RMSE。
      RMSE 定义与 train_unified_1d_v2.py 严格一致 (绝对RMSE: sqrt(mean((phi_PINN-phi_ref)^2))),
      参考解线性插值到 PINN 评估点。绘图等其他逻辑保持严格不变。
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import pandas as pd

# ==================== 全局学术风格配置 ====================
rcParams['font.family'] = 'serif'
rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
rcParams['font.size'] = 10
rcParams['axes.unicode_minus'] = False
rcParams['mathtext.fontset'] = 'stix'
rcParams['figure.dpi'] = 150
rcParams['savefig.dpi'] = 300
rcParams['axes.linewidth'] = 0.8
rcParams['xtick.major.width'] = 0.8
rcParams['ytick.major.width'] = 0.8
rcParams['xtick.direction'] = 'in'
rcParams['ytick.direction'] = 'in'
rcParams['xtick.top'] = True
rcParams['ytick.right'] = True
rcParams['axes.grid'] = True
rcParams['grid.alpha'] = 0.3
rcParams['grid.linestyle'] = '--'

# ==================== SN32 参考解 ====================
REF_PATH = "sn32_reference.npz"
_ref = dict(np.load(REF_PATH)) if os.path.exists(REF_PATH) else None

def load_npz(tag, base_dir=".", fname='rls.npz'):
    path = os.path.join(base_dir, tag, fname)
    if os.path.exists(path):
        return dict(np.load(path))
    return None

def final_flux_rmse_sn32(tag, base_dir="."):
    """等价于原 load_npz(tag)['flux_rmse'][-1]，但基准改为 SN32。
    RMSE 定义与训练脚本 _compute_flux_rmse 一致 (绝对 RMSE)。"""
    d = load_npz(tag, base_dir)
    assert d is not None, f"未找到数据文件: {os.path.join(base_dir, tag, 'rls.npz')}"
    assert _ref is not None, f"未找到 SN32 参考文件: {REF_PATH}"
    coord = d['flux_x_coord'] if 'flux_x_coord' in d else np.linspace(0, 1, len(d['flux_x']))
    phi_ref = np.interp(coord, _ref['x'], _ref['scalar_flux'])
    return float(np.sqrt(np.mean((d['flux_x'] - phi_ref) ** 2)))

def add_panel_label(ax, label, x=-0.15, y=1.05):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=15, fontweight='bold',
            verticalalignment='top', horizontalalignment='left',
            bbox=dict(boxstyle='square,pad=0.2', facecolor='white', edgecolor='none', alpha=0.7))

def main():
    # (此处省略数据加载代码，假设数据已加载为 data_xxx 变量)
    data_SN4_hard_buf = final_flux_rmse_sn32("11_all_hard_buffer_SN4_NIN4000_HID256_BSR10_LR5_Dta2_SEED10")
    data_SN8_hard_buf = final_flux_rmse_sn32("11_all_hard_buffer_SN8_NIN4000_HID256_BSR10_LR5_Dta2_SEED10")
    data_SN16_hard_buf = final_flux_rmse_sn32("11_all_hard_buffer_SN16_NIN4000_HID256_BSR10_LR5_Dta2_SEED10")
    data_SN32_hard_buf = final_flux_rmse_sn32("11_all_hard_buffer_SN32_NIN4000_HID256_BSR10_LR5_Dta2_SEED10")

    data_SN4_hard_mask = final_flux_rmse_sn32("11_all_hard_mask_SN4_NIN4000_HID256_BSR10_LR5_Dta2_SEED10")
    data_SN8_hard_mask = final_flux_rmse_sn32("11_all_hard_mask_SN8_NIN4000_HID256_BSR10_LR5_Dta2_SEED10")
    data_SN16_hard_mask = final_flux_rmse_sn32("11_all_hard_mask_SN16_NIN4000_HID256_BSR10_LR5_Dta2_SEED10")
    data_SN32_hard_mask = final_flux_rmse_sn32("11_all_hard_mask_SN32_NIN4000_HID256_BSR10_LR5_Dta2_SEED10")

    data_SN4_soft = final_flux_rmse_sn32("11_all_soft_mask_SN4_NIN4000_HID256_BSR10_LR5_Dta2_SEED10")
    data_SN8_soft = final_flux_rmse_sn32("11_all_soft_mask_SN8_NIN4000_HID256_BSR10_LR5_Dta2_SEED10")
    data_SN16_soft = final_flux_rmse_sn32("11_all_soft_mask_SN16_NIN4000_HID256_BSR10_LR5_Dta2_SEED10")
    data_SN32_soft = final_flux_rmse_sn32("11_all_soft_mask_SN32_NIN4000_HID256_BSR10_LR5_Dta2_SEED10")

    data_1000_hard_buf = final_flux_rmse_sn32("11_all_hard_buffer_SN16_NIN1000_HID256_BSR10_LR5_Dta2_SEED10")
    data_4000_hard_buf = final_flux_rmse_sn32("11_all_hard_buffer_SN16_NIN4000_HID256_BSR10_LR5_Dta2_SEED10")
    data_8000_hard_buf = final_flux_rmse_sn32("11_all_hard_buffer_SN16_NIN8000_HID256_BSR10_LR5_Dta2_SEED10")

    data_1000_hard_mask = final_flux_rmse_sn32("11_all_hard_mask_SN16_NIN1000_HID256_BSR10_LR5_Dta2_SEED10")
    data_4000_hard_mask = final_flux_rmse_sn32("11_all_hard_mask_SN16_NIN4000_HID256_BSR10_LR5_Dta2_SEED10")
    data_8000_hard_mask = final_flux_rmse_sn32("11_all_hard_mask_SN16_NIN8000_HID256_BSR10_LR5_Dta2_SEED10")

    data_1000_soft = final_flux_rmse_sn32("11_all_soft_mask_SN16_NIN1000_HID256_BSR10_LR5_Dta2_SEED10")
    data_4000_soft = final_flux_rmse_sn32("11_all_soft_mask_SN16_NIN4000_HID256_BSR10_LR5_Dta2_SEED10")
    data_8000_soft = final_flux_rmse_sn32("11_all_soft_mask_SN16_NIN8000_HID256_BSR10_LR5_Dta2_SEED10")

    data_64_soft = final_flux_rmse_sn32("11_all_soft_mask_SN16_NIN4000_HID64_BSR10_LR5_Dta2_SEED10")
    data_256_soft = final_flux_rmse_sn32("11_all_soft_mask_SN16_NIN4000_HID256_BSR0_LR5_Dta2_SEED10")
    data_512_soft = final_flux_rmse_sn32("11_all_soft_mask_SN16_NIN4000_HID512_BSR10_LR5_Dta2_SEED10")

    data_64_hard_buf = final_flux_rmse_sn32("11_all_hard_buffer_SN16_NIN4000_HID64_BSR10_LR5_Dta2_SEED10")
    data_256_hard_buf = final_flux_rmse_sn32("11_all_hard_buffer_SN16_NIN4000_HID256_BSR10_LR5_Dta2_SEED10")
    data_512_hard_buf = final_flux_rmse_sn32("11_all_hard_buffer_SN16_NIN4000_HID512_BSR10_LR5_Dta2_SEED10")

    data_64_hard_mask = final_flux_rmse_sn32("11_all_hard_mask_SN16_NIN4000_HID64_BSR10_LR5_Dta2_SEED10")
    data_256_hard_mask = final_flux_rmse_sn32("11_all_hard_mask_SN16_NIN4000_HID256_BSR10_LR5_Dta2_SEED10")
    data_512_hard_mask = final_flux_rmse_sn32("11_all_hard_mask_SN16_NIN4000_HID512_BSR10_LR5_Dta2_SEED10")

    data_d0_hard_buf = final_flux_rmse_sn32("11_all_hard_buffer_SN16_NIN4000_HID256_BSR10_LR5_Dta0_SEED10")
    data_d2_hard_buf = final_flux_rmse_sn32("11_all_hard_buffer_SN16_NIN4000_HID256_BSR10_LR5_Dta2_SEED10")
    data_d5_hard_buf = final_flux_rmse_sn32("11_all_hard_buffer_SN16_NIN4000_HID256_BSR10_LR5_Dta5_SEED10")

    data_d0_hard_mask = final_flux_rmse_sn32("11_all_hard_mask_SN16_NIN4000_HID256_BSR10_LR5_Dta0_SEED10")
    data_d2_hard_mask = final_flux_rmse_sn32("11_all_hard_mask_SN16_NIN4000_HID256_BSR10_LR5_Dta2_SEED10")
    data_d5_hard_mask = final_flux_rmse_sn32("11_all_hard_mask_SN16_NIN4000_HID256_BSR10_LR5_Dta5_SEED10")

    data_d0_soft = final_flux_rmse_sn32("11_all_soft_mask_SN16_NIN4000_HID256_BSR10_LR5_Dta0_SEED10")
    data_d2_soft = final_flux_rmse_sn32("11_all_soft_mask_SN16_NIN4000_HID256_BSR10_LR5_Dta2_SEED10")
    data_d5_soft = final_flux_rmse_sn32("11_all_soft_mask_SN16_NIN4000_HID256_BSR10_LR5_Dta5_SEED10")

    data_b0_hard_buf = final_flux_rmse_sn32("11_all_hard_buffer_SN16_NIN4000_HID256_BSR0_LR5_Dta2_SEED10")
    data_b10_hard_buf = final_flux_rmse_sn32("11_all_hard_buffer_SN16_NIN4000_HID256_BSR10_LR5_Dta2_SEED10")
    data_b0_hard_mask = final_flux_rmse_sn32("11_all_hard_mask_SN16_NIN4000_HID256_BSR0_LR5_Dta2_SEED10")
    data_b10_hard_mask = final_flux_rmse_sn32("11_all_hard_mask_SN16_NIN4000_HID256_BSR10_LR5_Dta2_SEED10")
    data_b0_soft = final_flux_rmse_sn32("11_all_soft_mask_SN16_NIN4000_HID256_BSR0_LR5_Dta2_SEED10")
    data_b10_soft = final_flux_rmse_sn32("11_all_soft_mask_SN16_NIN4000_HID256_BSR10_LR5_Dta2_SEED10")

    # ============================================
    # 绘图：2×3 组图 (学术优化版)
    # ============================================
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), dpi=150)
    axes = axes.flatten()

    fig.subplots_adjust(top=0.90, bottom=0.10, left=0.06, right=0.97, hspace=0.4, wspace=0.3)

    colors = ['#4472C4', '#ED7D31', '#70AD47']  # 蓝、橙、绿
    labels = ['Hard Buffer', 'Hard Mask', 'Soft']
    width = 0.25
    legend_handles = []

    def plot_group(ax, x_vals, d1, d2, d3, xlabel, panel_label):
        x = np.arange(len(x_vals))
        b1 = ax.bar(x - width, d1, width, color=colors[0], edgecolor='black', linewidth=0.6)
        b2 = ax.bar(x, d2, width, color=colors[1], edgecolor='black', linewidth=0.6)
        b3 = ax.bar(x + width, d3, width, color=colors[2], edgecolor='black', linewidth=0.6)

        if len(legend_handles) == 0:
            legend_handles.extend([b1, b2, b3])

        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel('Flux RMSE', fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(x_vals, fontsize=10)
        add_panel_label(ax, panel_label)
        ax.grid(axis='y', linestyle='--', alpha=0.3)

    plot_group(axes[0], [4,8,16,32],
               [data_SN4_hard_buf,data_SN8_hard_buf,data_SN16_hard_buf,data_SN32_hard_buf],
               [data_SN4_hard_mask,data_SN8_hard_mask,data_SN16_hard_mask,data_SN32_hard_mask],
               [data_SN4_soft,data_SN8_soft,data_SN16_soft,data_SN32_soft], 'SN order', '(a)')

    plot_group(axes[1], [1000,4000,8000],
               [data_1000_hard_buf,data_4000_hard_buf,data_8000_hard_buf],
               [data_1000_hard_mask,data_4000_hard_mask,data_8000_hard_mask],
               [data_1000_soft,data_4000_soft,data_8000_soft], 'Interior samples', '(b)')

    plot_group(axes[2], [64,256,512],
               [data_64_hard_buf,data_256_hard_buf,data_512_hard_buf],
               [data_64_hard_mask,data_256_hard_mask,data_512_hard_mask],
               [data_64_soft,data_256_soft,data_512_soft], 'Number of hidden nodes', '(c)')

    plot_group(axes[3], [0.005,0.02,0.05],
               [data_d0_hard_buf,data_d2_hard_buf,data_d5_hard_buf],
               [data_d0_hard_mask,data_d2_hard_mask,data_d5_hard_mask],
               [data_d0_soft,data_d2_soft,data_d5_soft], 'Boundary thinkness(cm)', '(d)')

    plot_group(axes[4], [0.0,10],
               [data_b0_hard_buf,data_b10_hard_buf],
               [data_b0_hard_mask,data_b10_hard_mask],
               [data_b0_soft,data_b10_soft], 'Boundary sample ratio(%)', '(e)')

    axes[5].axis('off')

    # 统一图例置于最上部
    fig.legend(handles=legend_handles, labels=labels,
               loc='lower center', bbox_to_anchor=(0.5, 0.945),
               ncol=3, fontsize=10, frameon=True, edgecolor='black', fancybox=False)

    plt.savefig("sensitivity_2x4.pdf", format='pdf')
    print("[SAVED] sensitivity_2x4.pdf")

if __name__ == '__main__':
    main()