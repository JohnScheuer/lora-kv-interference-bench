import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

PLOTS = Path("plots")
PLOTS.mkdir(exist_ok=True)

COLORS = {
    "single_adapter":  "#1f77b4",
    "round_robin_k1":  "#d62728",
    "batch_t4_k2":     "#ff7f0e",
    "hotset_32mb":     "#2ca02c",
    "hotset_64mb":     "#17becf",
    "hotset_batch_t4": "#9467bd",
}


def _color(s):
    return COLORS.get(s, "#444444")


def _save(fig, name):
    path = PLOTS / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved -> {path}")


def run_analysis(dfs):
    ts = dfs["timeseries"]
    summary = dfs["summary"]

    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.max_columns", 50)
    pd.set_option("display.width", 200)

    print("\n=== Summary ===")
    print(summary.to_string(index=False))

    for focus_workload in ["heavy", "heavy_mixed"]:
        heavy = ts[ts["workload"] == focus_workload].copy()
        models = sorted(heavy["model"].unique())
        summ_heavy = summary[summary["workload"] == focus_workload]

        if heavy.empty:
            continue

        # fragmentation over time
        fig, axes = plt.subplots(len(models), 1, figsize=(12, 4 * len(models)), sharex=True)
        if len(models) == 1:
            axes = [axes]
        for ax, model in zip(axes, models):
            sub = heavy[heavy["model"] == model]
            for s in sorted(sub["scenario"].unique()):
                ax.plot(sub[sub["scenario"] == s]["time_ms"] / 60000.0,
                        sub[sub["scenario"] == s]["external_frag"] * 100,
                        label=s, color=_color(s), linewidth=2)
            ax.set_title(model.split("/")[-1])
            ax.set_ylabel("external fragmentation (%)")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
        axes[-1].set_xlabel("simulated time (minutes)")
        fig.suptitle(f"Fragmentation — {focus_workload}")
        fig.tight_layout()
        _save(fig, f"01_frag_{focus_workload}.png")

        # throughput by scenario
        fig, axes = plt.subplots(1, len(models), figsize=(8 * len(models), 5), sharey=True)
        if len(models) == 1:
            axes = [axes]
        for ax, model in zip(axes, models):
            sub = summ_heavy[summ_heavy["model"] == model].sort_values("throughput_rps", ascending=False)
            ax.bar(sub["scenario"], sub["throughput_rps"], color=[_color(x) for x in sub["scenario"]])
            ax.set_title(model.split("/")[-1])
            ax.set_ylabel("throughput (req/s)")
            ax.tick_params(axis="x", rotation=25)
            ax.grid(axis="y", alpha=0.3)
        fig.suptitle(f"Throughput — {focus_workload}")
        fig.tight_layout()
        _save(fig, f"02_throughput_{focus_workload}.png")

        # swap vs frag scatter
        fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 5))
        if len(models) == 1:
            axes = [axes]
        for ax, model in zip(axes, models):
            sub = summ_heavy[summ_heavy["model"] == model]
            for _, row in sub.iterrows():
                ax.scatter(row["swap_events"], row["avg_external_frag"] * 100,
                           s=140, color=_color(row["scenario"]))
                ax.annotate(row["scenario"], (row["swap_events"], row["avg_external_frag"] * 100), fontsize=7)
            ax.set_title(model.split("/")[-1])
            ax.set_xlabel("swap_events")
            ax.set_ylabel("avg external frag (%)")
            ax.grid(True, alpha=0.3)
        fig.suptitle(f"Swap vs Frag — {focus_workload}")
        fig.tight_layout()
        _save(fig, f"03_swap_vs_frag_{focus_workload}.png")

    # Summary tables
    for focus_workload in ["heavy", "heavy_mixed"]:
        summ_heavy = summary[summary["workload"] == focus_workload]
        if summ_heavy.empty:
            continue

        print(f"\n=== {focus_workload}: swap interference ===")
        print(summ_heavy[[
            "model", "scenario", "throughput_rps", "rejected",
            "avg_wait_ms", "avg_external_frag",
            "swap_events", "swap_ms_total",
            "compaction_events", "adapter_churn_mb",
            "hotset_size", "hotset_total_mb",
        ]].sort_values(["model", "throughput_rps"], ascending=[True, False]).to_string(index=False))

        base = summ_heavy[summ_heavy["scenario"] == "single_adapter"][[
            "model", "avg_external_frag", "throughput_rps"
        ]].rename(columns={
            "avg_external_frag": "base_frag",
            "throughput_rps": "base_throughput",
        })
        merged = summ_heavy.merge(base, on="model", how="left")
        merged["frag_overhead"] = merged["avg_external_frag"] - merged["base_frag"]
        merged["throughput_delta"] = merged["throughput_rps"] - merged["base_throughput"]

        print(f"\n=== {focus_workload}: overhead vs single_adapter ===")
        print(merged[[
            "model", "scenario",
            "avg_external_frag", "frag_overhead",
            "throughput_rps", "throughput_delta",
            "swap_events", "hotset_size", "hotset_total_mb",
        ]].sort_values(["model", "frag_overhead"]).to_string(index=False))
