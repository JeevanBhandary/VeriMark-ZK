import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate IEEE paper figures from benchmark and ablation CSVs.")
    parser.add_argument("--benchmark-csv", type=str, default="outputs/results/benchmark_results.csv")
    parser.add_argument("--ablation-csv", type=str, default="outputs/results/ablation_tolerance.csv")
    parser.add_argument("--out-dir", type=str, default="outputs/figures")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bench_df = pd.read_csv(args.benchmark_csv)
    abl_df = pd.read_csv(args.ablation_csv)

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 300,
    })

    # Figure 1: Mean BER across image conditions
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.bar(bench_df["condition"], bench_df["mean_ber"], width=0.55)
    ax.set_ylabel("Mean Bit Error Rate (BER)")
    ax.set_xlabel("Image Condition / Distortion")
    ax.set_title("Watermark Bit Error Rate Across Conditions")
    ax.set_ylim(0.0, max(0.55, float(bench_df["mean_ber"].max()) * 1.15))
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_ber_by_condition.png")
    fig.savefig(out_dir / "fig1_ber_by_condition.pdf")
    plt.close(fig)

    # Figure 2: Verification pass rate vs. max_bit_errors tolerance
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for cond, grp in abl_df.groupby("condition", sort=False):
        grp_sorted = grp.sort_values("max_bit_errors")
        ax.plot(
            grp_sorted["max_bit_errors"],
            grp_sorted["verify_pass_rate"],
            marker="o",
            linewidth=1.8,
            label=cond,
        )
    ax.set_xlabel("Allowed Bit Errors (max_bit_errors out of 32 bits)")
    ax.set_ylabel("Cryptographic Verification Pass Rate")
    ax.set_title("Verification Pass Rate vs. Error Tolerance")
    ax.set_ylim(-0.03, 1.05)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_verify_vs_tolerance.png")
    fig.savefig(out_dir / "fig2_verify_vs_tolerance.pdf")
    plt.close(fig)

    print(f"Saved figures to {out_dir}")


if __name__ == "__main__":
    main()