#!/usr/bin/env python3
"""
README hero figure: best SAC agent vs. rule-based controller on the WLTC.

Top:    speed tracking of the SAC agent against the WLTC target.
Bottom: cumulative tailpipe NOx of both controllers.

Reads the same files as compare_wltc.py (run load_rule_based.py first) and
writes a light and a dark version to docs/figures/.

    python 02_rl_control/plotting_modules/plot_readme_hero.py
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(os.path.dirname(RL_DIR), "docs", "figures")
SAC_DIR = os.path.join(
    RL_DIR, "logs_cluster_phase2/logs/sac/phase2_seeds/seed_7_wltc/eval_wltc"
)
RB_DIR = os.path.join(RL_DIR, "rule_based_results/_adapted/eval_wltc")

DT = 0.5  # s per step
EURO6 = 80.0  # mg/km

THEMES = {
    "light": dict(
        bg="#ffffff", ink="#191919", ink2="#666666", grid="#e8e8e8",
        target="#b5b5b5", sac="#008a17", rb="#ee7fac",
    ),
    "dark": dict(
        bg="#0d1117", ink="#efefef", ink2="#9c9c9c", grid="#262c34",
        target="#5c636c", sac="#0aac23", rb="#e24d8b",
    ),
}


def load(directory):
    with open(os.path.join(directory, "evaluation_metrics.json")) as f:
        metrics = json.load(f)
    return metrics, pd.read_csv(os.path.join(directory, "evaluation_data.csv"))


def plot(theme, sac_m, sac, rb_m, rb):
    c = THEMES[theme]
    plt.rcParams.update(
        {
            "font.family": ["Arial", "DejaVu Sans"],
            "font.size": 13,
            "text.color": c["ink"],
            "axes.labelcolor": c["ink2"],
            "xtick.color": c["ink2"],
            "ytick.color": c["ink2"],
        }
    )
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12.8, 7.2), sharex=True, height_ratios=[1, 1.55],
        facecolor=c["bg"],
    )
    fig.subplots_adjust(left=0.07, right=0.8, top=0.79, bottom=0.09, hspace=0.24)

    sac_mg = sac_m["nox_g_per_km"] * 1000
    rb_mg = rb_m["nox_g_per_km"] * 1000
    cut = 100 * (1 - sac_mg / rb_mg)
    fuel = 100 * (sac_m["total_fuel_burned_g"] / rb_m["total_fuel_burned_g"] - 1)

    fig.text(
        0.07, 0.925,
        f"Reinforcement learning cuts hybrid-vehicle NOx by {cut:.0f}%",
        fontsize=27, fontweight="bold",
    )
    fig.text(
        0.07, 0.875,
        "Best SAC agent (seed 7 of 10) vs. rule-based controller on the unseen WLTC "
        f"driving cycle, in simulation. Fuel use: +{fuel:.0f}%.",
        fontsize=13.5, color=c["ink2"],
    )

    for ax in (ax1, ax2):
        ax.set_facecolor(c["bg"])
        ax.grid(True, axis="y", color=c["grid"], lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)

    # --- speed ------------------------------------------------------------
    t = np.arange(len(sac)) * DT
    ax1.fill_between(t, sac["speed_target"], color=c["target"], alpha=0.35, lw=0)
    ax1.plot(t, sac["speed_actual"], color=c["sac"], lw=2)
    ax1.set_ylim(0, 140)
    ax1.set_yticks([0, 50, 100])
    ax1.set_title("Vehicle speed (km/h)", loc="left", fontsize=13, color=c["ink"])
    x = 1.025
    ax1.plot([x, x + 0.025], [0.76, 0.76], color=c["sac"], lw=2.5,
             transform=ax1.transAxes, clip_on=False)
    ax1.text(x + 0.035, 0.76, "SAC agent", transform=ax1.transAxes, va="center")
    ax1.fill_between([x, x + 0.025], 0.50, 0.58, color=c["target"], alpha=0.5, lw=0,
                     transform=ax1.transAxes, clip_on=False)
    ax1.text(x + 0.035, 0.54, "WLTC target", transform=ax1.transAxes, va="center")
    ax1.text(
        x, 0.24,
        f"Speed error (RMSE)\n{sac_m['rmse_speed_kmph']:.2f} vs. "
        f"{rb_m['rmse_speed_kmph']:.2f} km/h",
        transform=ax1.transAxes, va="center", color=c["ink2"], fontsize=12,
        linespacing=1.4,
    )

    # --- cumulative NOx ---------------------------------------------------
    for df, key in ((rb, "rb"), (sac, "sac")):
        tt = np.arange(len(df)) * DT
        y = np.cumsum(df["nox"].to_numpy()) * DT
        ax2.fill_between(tt, y, color=c[key], alpha=0.10, lw=0)
        ax2.plot(tt, y, color=c[key], lw=2.5, solid_capstyle="round")
        ax2.plot(tt[-1], y[-1], "o", ms=10, color=c[key], mec=c["bg"], mew=2,
                 clip_on=False, zorder=5)
    limit = EURO6 * sac_m["total_distance_km"] / 1000
    ax2.axhline(limit, color=c["ink2"], lw=1.5, dashes=(6, 4), zorder=1)
    ax2.text(430, limit - 0.08, "Euro 6 limit: 80 mg/km over the full cycle",
             color=c["ink2"], fontsize=12, va="top")
    ax2.set_ylim(0, 3.75)
    ax2.set_yticks([0, 1, 2, 3])
    ax2.set_xlim(0, 1800)
    ax2.set_xticks(range(0, 1801, 300))
    ax2.set_title("Cumulative tailpipe NOx (g)", loc="left", fontsize=13,
                  color=c["ink"])
    ax2.set_xlabel("Time (s)")

    for m, name, mg in ((rb_m, "Rule-based", rb_mg), (sac_m, "SAC agent", sac_mg)):
        y = m["total_nox_g"]
        ax2.annotate(f"{mg:.0f} mg/km", (1800, y), xytext=(16, 2),
                     textcoords="offset points", fontsize=21, fontweight="bold",
                     va="center", annotation_clip=False)
        ax2.annotate(name, (1800, y), xytext=(16, -21), textcoords="offset points",
                     fontsize=13, color=c["ink2"], va="center", annotation_clip=False)

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"rl-hybrid-vehicle-nox-reduction-wltc-{theme}.png")
    fig.savefig(path, dpi=150, facecolor=c["bg"])
    plt.close(fig)
    print(f"wrote {path}")


if __name__ == "__main__":
    sac_metrics, sac_steps = load(SAC_DIR)
    rb_metrics, rb_steps = load(RB_DIR)
    for name in THEMES:
        plot(name, sac_metrics, sac_steps, rb_metrics, rb_steps)
