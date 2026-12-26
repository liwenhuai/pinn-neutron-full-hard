from pathlib import Path
import csv
import shutil

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "supplementary"
OUT = ROOT / "paper_assets" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 160,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
})
BLUE = "#276FBF"
ORANGE = "#E07A2F"
GREEN = "#2E8B72"
RED = "#B54444"
GREY = "#6C7280"


def read_csv(name):
    with (DATA / name).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def indexed(rows, family):
    return {r["configuration"]: r for r in rows if r["experiment_family"] == family}


def pct(row, key):
    return 100.0 * float(row[key])


def label_bars(ax, bars, fmt="{:.1f}", dy=3):
    for bar in bars:
        value = bar.get_height()
        ax.annotate(fmt.format(value),
                    xy=(bar.get_x() + bar.get_width() / 2, value),
                    xytext=(0, dy), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7, rotation=90)


# CASE7: current fairness rows only (never mix with the older three-seed figure).
s3 = read_csv("S3_case7_controlled_and_fair_comparison.csv")
fair = indexed(s3, "fairness")
keys = [
    "hard_ie_original", "hard_ie_narrow_matched", "soft_original",
    "soft_wide_matched", "soft_w20", "soft_norm", "soft_adaptive",
    "hard_char_original",
]
labels = ["Hard-IE", "Narrow hard", "Soft", "Wide soft", "Soft w=20",
          "Soft norm.", "Soft adaptive", "Hard-CHAR"]
colors = [BLUE, BLUE, ORANGE, ORANGE, GREEN, GREEN, GREEN, RED]
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5))
x = np.arange(len(keys))
for ax, metric, title in zip(
        axes, ["k_rel_mean", "flux_l2_mean"],
        ["(a) Absolute relative $k$ error", "(b) Unit-mean normalized flux relative $L_2$ error"]):
    values = [pct(fair[k], metric) for k in keys]
    bars = ax.bar(x, values, color=colors, width=0.72, edgecolor="white", linewidth=0.5)
    ax.set_yscale("log")
    ax.set_ylabel("Error (%)")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lab}\n(n={fair[k]['runs']})" for lab, k in zip(labels, keys)],
                       rotation=35, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.25, which="both")
    ax.set_ylim(min(values) * 0.65, max(values) * 2.7)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, value*1.12, f"{value:.1f}",
                ha="center", va="bottom", fontsize=7, rotation=90)
fig.suptitle("CASE7 controlled comparison: means over independently seeded runs", fontsize=11, y=1.02)
fig.text(0.5, -0.04, "Common protocol: 20 outer iterations and 200 inner updates; run counts are shown below each bar.",
         ha="center", fontsize=8, color=GREY)
fig.tight_layout()
fig.savefig(OUT / "response_case7_fairness.png")
plt.close(fig)


# CASE7: controlled source-iteration sensitivity, with cohort sizes explicit.
controlled = indexed(s3, "controlled")
fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.4))

def two_metric_lines(ax, xvals, configs, title, xlabel):
    kvals = [pct(controlled[c], "k_rel_mean") for c in configs]
    fvals = [pct(controlled[c], "flux_l2_mean") for c in configs]
    ax.plot(xvals, kvals, "o-", color=BLUE, label="$k$ error")
    ax.plot(xvals, fvals, "s--", color=ORANGE, label="Flux $L_2$ error")
    for xx, yy in zip(xvals, kvals):
        ax.annotate(f"{yy:.1f}", (xx, yy), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7)
    for xx, yy in zip(xvals, fvals):
        ax.annotate(f"{yy:.1f}", (xx, yy), xytext=(0, -11), textcoords="offset points", ha="center", fontsize=7)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Mean error (%)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)

# Use numeric x coordinates so unevenly spaced settings are not implied to be evenly spaced.
two_metric_lines(axes[0, 0], [0.1, 0.3, 0.6, 1.0],
                 ["damping_0.1", "damping_0.3", "damping_0.6", "damping_1.0"],
                 "(a) Damping coefficient (2 seeds per point)", "Damping coefficient")
two_metric_lines(axes[0, 1], [20, 50, 200],
                 ["underconverged_inner_20", "underconverged_inner_50", "hard_ie_original"],
                 "(b) Inner-solve budget", "Inner updates (20/50: n=2; 200: n=3)")
axes[0, 1].set_xscale("log")
axes[0, 1].set_xticks([20, 50, 200])
axes[0, 1].set_xticklabels(["20", "50", "200"])
two_metric_lines(axes[1, 0], [500, 2000, 10000],
                 ["leakage_samples_500", "leakage_samples_2000", "hard_ie_original"],
                 "(c) Surface-estimator sampling", "Samples per vacuum face (500/2000: n=2; 10000: n=3)")
axes[1, 0].set_xscale("log")
axes[1, 0].set_xticks([500, 2000, 10000])
axes[1, 0].set_xticklabels(["500", "2000", "10000"])

source_configs = ["hard_ie_original", "previous_network_source", "single_fixed_source"]
source_labels = ["Hard-IE\nreference\n(n=3)", "Previous-network\nsource\n(n=2)", "Single fixed\nsource\n(n=2)"]
xx = np.arange(3)
width = 0.34
b1 = axes[1, 1].bar(xx-width/2, [pct(controlled[c], "k_rel_mean") for c in source_configs],
                    width, color=BLUE, label="$k$ error")
b2 = axes[1, 1].bar(xx+width/2, [pct(controlled[c], "flux_l2_mean") for c in source_configs],
                    width, color=ORANGE, label="Flux $L_2$ error")
axes[1, 1].set_title("(d) Source construction")
axes[1, 1].set_ylabel("Mean error (%)")
axes[1, 1].set_xticks(xx)
axes[1, 1].set_xticklabels(source_labels, fontsize=8)
axes[1, 1].grid(axis="y", alpha=0.25)
axes[1, 1].legend(frameon=False, fontsize=8)
label_bars(axes[1, 1], b1)
label_bars(axes[1, 1], b2)
axes[1, 1].set_ylim(0, 92)
fig.suptitle("CASE7 source-iteration controls (descriptive small-seed cohorts)", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "response_case7_source_iteration.png")
plt.close(fig)


# CASE6 inverse robustness: all panels use the configuration-level three-seed means.
s4 = read_csv("S4_case6_inverse_robustness.csv")

def match(group, noise, sensors, layout, bias=0.0):
    selected = [r for r in s4
                if r["group"] == group
                and abs(float(r["noise"]) - noise) < 1e-12
                and int(r["sensors"]) == sensors
                and r["layout"] == layout
                and abs(float(r["keff_bias"]) - bias) < 1e-12]
    by_parameter = {}
    for row in selected:
        p = int(row["parameter_index"])
        # Prefer a joint_sensor_count row when duplicate configurations exist.
        if p not in by_parameter or row["group"] == "joint_sensor_count":
            by_parameter[p] = row
    return [100.0 * float(by_parameter[p]["mean_absolute_relative_error"]) for p in (0, 1)]


def grouped_panel(ax, categories, values, title, xlabel=None, rotate=0):
    xx = np.arange(len(categories))
    width = 0.34
    b1 = ax.bar(xx-width/2, [v[0] for v in values], width, color=BLUE,
                label="Parameter 1 (truth 0.8)")
    b2 = ax.bar(xx+width/2, [v[1] for v in values], width, color=ORANGE,
                label="Parameter 2 (truth 0.7)")
    ax.set_title(title)
    ax.set_ylabel("Mean absolute relative error (%)")
    ax.set_xticks(xx)
    ax.set_xticklabels(categories, rotation=rotate, ha="right" if rotate else "center", fontsize=8)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.grid(axis="y", alpha=0.25)
    label_bars(ax, b1, "{:.2f}")
    label_bars(ax, b2, "{:.2f}")
    ax.set_ylim(0, max(max(v) for v in values) * 1.42 + 0.3)

fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.6))
layouts = ["outside_inferred", "target_sparse", "uniform"]
values = [match("joint_sensor_count" if layout == "uniform" else "joint", 0.05, 512, layout)
          for layout in layouts]
grouped_panel(axes[0, 0], ["Outside inferred", "Target sparse", "Uniform"], values,
              "(a) Sensor layout (512 sensors, 5% noise)", rotate=15)

coverage_values = [
    match("joint", 0.0, 512, "outside_inferred"),
    match("joint", 0.05, 512, "outside_inferred"),
    match("joint", 0.0, 512, "target_sparse"),
    match("joint", 0.05, 512, "target_sparse"),
]
grouped_panel(axes[0, 1], ["Outside\n0%", "Outside\n5%", "Target-sparse\n0%", "Target-sparse\n5%"],
              coverage_values, "(b) Noise and target-region coverage (512 sensors)")

sensor_values = [match("joint_sensor_count", 0.05, n, "uniform") for n in (512, 2048)]
grouped_panel(axes[1, 0], ["512", "2048"], sensor_values,
              "(c) Uniform sensor count (5% noise)")

bias_values = [match("joint_sensor_count" if b == 0.0 else "joint_biased_k", 0.05, 512, "uniform", b)
               for b in (-0.05, 0.0, 0.05)]
grouped_panel(axes[1, 1], ["-5%", "0%", "+5%"], bias_values,
              "(d) Biased eigenvalue observation (512 sensors, 5% noise)")
handles, legend_labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, legend_labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.015))
fig.suptitle("CASE6 simultaneous two-parameter inversion: three independent seeds per configuration", fontsize=11, y=1.065)
fig.tight_layout()
fig.savefig(OUT / "response_case6_inverse_robustness.png")
plt.close(fig)


# CASE10 material summary regenerated from the current per-trajectory table.
s5 = read_csv("S5_case10_independent_trajectories.csv")
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
arm_labels = {"global": "Global sampling", "rod": "Rod-focused sampling"}
arm_colors = {"global": BLUE, "rod": ORANGE}
xx = np.arange(2)
width = 0.34
for j, metric in enumerate(["global_relative_l2", "rod_relative_l2"]):
    values = []
    for arm in ("global", "rod"):
        rows = [r for r in s5 if r["cohort"] == "original" and r["sampling_arm"] == arm]
        values.append(100.0 * np.mean([float(r[metric]) for r in rows]))
    bars = axes[0].bar(xx + (j-0.5)*width, values, width,
                       color=[BLUE, ORANGE][j], label=["Global flux", "Rod-region flux"][j])
    label_bars(axes[0], bars, "{:.3f}", dy=2)
axes[0].set_xticks(xx)
axes[0].set_xticklabels([arm_labels[a] for a in ("global", "rod")])
axes[0].set_ylabel("Mean relative $L_2$ error (%)")
axes[0].set_title("(a) Cohort A flux errors (seeds 1–3)")
axes[0].grid(axis="y", alpha=0.25)
axes[0].legend(frameon=False, fontsize=8)
axes[0].set_ylim(0, 2.95)

categories = [("original", "global"), ("original", "rod"),
              ("extension", "global"), ("extension", "rod")]
cat_labels = ["A: global", "A: rod-focused", "B: global", "B: rod-focused"]
xx = np.arange(4)
for i, ((cohort, arm), label) in enumerate(zip(categories, cat_labels)):
    rows = [r for r in s5 if r["cohort"] == cohort and r["sampling_arm"] == arm]
    vals = 100.0 * np.array([float(r["k_relative_error"]) for r in rows])
    axes[1].bar(i, vals.mean(), 0.65, color=arm_colors[arm], alpha=0.8)
    axes[1].scatter(np.full(len(vals), i), vals, color="black", s=18, zorder=3)
    axes[1].text(i, vals.mean()-0.018, f"{vals.mean():.4f}", ha="center", va="top", fontsize=7)
axes[1].axhline(0, color="black", linewidth=0.7)
axes[1].set_xticks(xx)
axes[1].set_xticklabels(cat_labels, rotation=15, ha="right", fontsize=8)
axes[1].set_ylabel("Signed relative $k$ error (%)")
axes[1].set_title("(b) Independent eigenvalue trajectories")
axes[1].grid(axis="y", alpha=0.25)
axes[1].set_ylim(-0.41, 0.035)
fig.suptitle("CASE9 sampling-arm comparison from current per-seed results", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "case10_large_material_metrics.png")
plt.close(fig)


# Reuse only figures whose definitions agree with the current manuscript tables.
for name in [
    "case7_reference_convergence.png",
    "case7_openmc_flux_comparison.png",
    "case7_derivative_verification.png",
    "case10_large_independent.png",
]:
    shutil.copy2(ROOT / "results" / "figures" / name, OUT / name)

for name in [
    "response_case7_fairness.png", "response_case7_source_iteration.png",
    "response_case6_inverse_robustness.png", "case7_reference_convergence.png",
    "case7_openmc_flux_comparison.png", "case7_derivative_verification.png",
    "case10_large_independent.png",
]:
    path = OUT / name
    print(f"{name}: {path.stat().st_size} bytes")
