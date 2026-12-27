import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the Gaussian OLS validation figure.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    df = pd.read_csv(args.data)
    cases = [("internal_n8", 8), ("internal_n16", 16), ("internal_n32", 32), ("internal_n64", 64)]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), constrained_layout=True)

    for ax, (case, n) in zip(axes.flat, cases):
        g = df[df["case"] == case].sort_values("tau")
        ax.plot(g["tau"], g["theory_risk"], color="black", lw=1.6, label="Exact risk")
        ax.errorbar(
            g["tau"],
            g["mc_risk"],
            yerr=1.96 * g["mc_se"],
            fmt="o",
            ms=3.0,
            lw=0.8,
            capsize=1.5,
            color="#1f77b4",
            alpha=0.9,
            label="Monte Carlo (95% error bars)",
        )
        finite = g[g["theory_risk"] == g["theory_risk"].min()]
        if not finite.empty:
            ax.axvline(float(finite.iloc[0]["tau"]), color="#b22222", ls="--", lw=1.0, alpha=0.8)
        ax.set_xscale("log")
        ax.set_title(rf"$n={n}$")
        ax.set_xlabel(r"Auxiliary-noise level $\tau$")
        ax.set_ylabel("Prediction risk")
        ax.grid(True, which="major", color="#d9d9d9", lw=0.55)
        ax.spines[["top", "right"]].set_visible(False)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.035))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
