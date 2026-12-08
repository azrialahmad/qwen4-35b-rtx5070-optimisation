"""Generate crisp, publication-quality charts from ledger.jsonl for README.md."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results", "charts")
os.makedirs(OUT_DIR, exist_ok=True)

# Modern dark-friendly / GitHub-clean light theme
plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#f8fafc",
    "axes.edgecolor": "#cbd5e1",
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
})


def chart_hillclimb():
    """Chart 1: Single-user decode progression (llama.cpp -> Strata) vs theoretical ceilings."""
    stages = [
        "llama.cpp\n00-broken\n(-ot conflict)",
        "llama.cpp\n01-baseline\n(auto-fit)",
        "llama.cpp\n03-mtp-k2\n(+MTP k=2)",
        "llama.cpp\n09-ncmoe23\n(+q8 KV)",
        "llama.cpp\n21-champion\n(+ub1024 -t7)",
        "Strata\n22-stock\n(auto cache)",
        "Strata\ns02-kv-grow\n(+kv-grow)",
        "Strata\ns18-champion\n(+res128)",
    ]
    medians = [7.4, 40.05, 49.56, 55.04, 55.25, 145.8, 154.37, 157.72]
    code_peaks = [7.4, 41.63, 56.74, 60.75, 65.72, 162.71, 162.76, 169.47]
    colors = [
        "#94a3b8", "#64748b", "#3b82f6", "#2563eb", "#1d4ed8",
        "#10b981", "#059669", "#047857",
    ]

    fig, ax = plt.subplots(figsize=(11.5, 5.4), dpi=180)
    x = np.arange(len(stages))
    bars = ax.bar(x, medians, width=0.58, color=colors, edgecolor="#0f172a", linewidth=0.6, zorder=3, label="6-prompt median (c1 decode)")
    ax.scatter(x[1:], code_peaks[1:], color="#f59e0b", edgecolor="#78350f", s=55, zorder=5, label="Code prompt peak (Python / Bash)")

    # Theoretical ceilings
    ax.axhline(75, color="#1d4ed8", linestyle=":", linewidth=1.4, zorder=2)
    ax.text(0.05, 78.5, "llama.cpp split-bandwidth ceiling (~75 tok/s, DDR4-2666)", color="#1d4ed8", fontsize=8.8, fontweight="bold")
    ax.axhline(225, color="#047857", linestyle=":", linewidth=1.4, zorder=2)
    ax.text(7.35, 228.5, "Strata per-expert cache ceiling (~225 tok/s, 90% VRAM hit + MTP)", color="#047857", fontsize=8.8, fontweight="bold", ha="right")

    for i, (bar, v) in enumerate(zip(bars, medians)):
        cx = bar.get_x() + bar.get_width() / 2
        if v >= 35:
            ax.text(cx, v - 6.5, f"{v:.1f}", ha="center", va="top", fontsize=9.2, fontweight="bold", color="#ffffff", zorder=4)
        else:
            ax.text(cx, v + 3.0, f"{v:.1f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0f172a", zorder=4)

    for i in range(1, len(stages)):
        if code_peaks[i] - medians[i] >= 5:
            ax.text(x[i], code_peaks[i] + 4.5, f"{code_peaks[i]:.0f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#b45309", zorder=6)

    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylabel("Tokens / second (tok/s)")
    ax.set_ylim(0, 255)
    ax.set_title("Qwen4-35B-A3B (UD-IQ4_XS) Hill-Climb Progression — RTX 5070 12 GB + 32 GB DDR4-2666")
    ax.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "hillclimb_decode.png")
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("saved", out)


def chart_head_to_head():
    """Chart 2: Side-by-side llama.cpp champion vs Strata champion across Decode & Prefill."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=180)

    # Panel A: Decode across contexts
    labels_d = ["Short c1\n(median)", "Code Peak\n(Python/Bash)", "Long Ctx\n(15.2K)", "Long Ctx\n(27.6K)"]
    llama_d = [54.41, 65.72, 59.25, 54.11]
    strata_d = [157.72, 169.47, 99.76, 129.49]
    x = np.arange(len(labels_d))
    w = 0.35
    b1 = ax1.bar(x - w / 2, llama_d, w, label="Tuned llama.cpp (b13045)", color="#2563eb", edgecolor="#0f172a", linewidth=0.6, zorder=3)
    b2 = ax1.bar(x + w / 2, strata_d, w, label="Tuned Strata (v0.2.28)", color="#059669", edgecolor="#0f172a", linewidth=0.6, zorder=3)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 2.5, f"{h:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_d)
    ax1.set_ylabel("Decode Speed (tok/s)")
    ax1.set_ylim(0, 195)
    ax1.set_title("Single-User Decode (Identical UD-IQ4_XS)")
    ax1.legend(loc="upper right", frameon=True, facecolor="#ffffff")

    # Panel B: Cold Prefill across lengths
    labels_p = ["Cold ~4K\n(2,810 tok)", "Cold ~15K\n(15,179 tok)", "Cold ~28K\n(27,626 tok)"]
    llama_p = [951.2, 1339.7, 1452.1]
    strata_p = [2925.9, 4032.5, 4176.2]
    x2 = np.arange(len(labels_p))
    b3 = ax2.bar(x2 - w / 2, llama_p, w, label="Tuned llama.cpp (b13045)", color="#2563eb", edgecolor="#0f172a", linewidth=0.6, zorder=3)
    b4 = ax2.bar(x2 + w / 2, strata_p, w, label="Tuned Strata (v0.2.28)", color="#059669", edgecolor="#0f172a", linewidth=0.6, zorder=3)
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 70, f"{h:,.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_p)
    ax2.set_ylabel("Cold Prefill Speed (tok/s)")
    ax2.set_ylim(0, 4800)
    ax2.set_title("Cold Prompt Prefill (3/3 Needles Verified)")
    ax2.legend(loc="upper left", frameon=True, facecolor="#ffffff")

    fig.suptitle("Head-to-Head: Tuned llama.cpp vs Tuned Strata — Same RTX 5070 12 GB, Same Weights", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(OUT_DIR, "head_to_head.png")
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    chart_hillclimb()
    chart_head_to_head()
