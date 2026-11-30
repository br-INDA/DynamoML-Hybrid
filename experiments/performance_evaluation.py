
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# Project paths

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "scheduler"))

from job_generator import generate_jobs
from simulation_engine import simulate


RESULTS_DIR = ROOT / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"

RESULTS_DIR.mkdir(exist_ok=True)
GRAPHS_DIR.mkdir(exist_ok=True)


# Experimental configuration

WORKLOAD_SIZES = [10, 50, 100, 500]

SEEDS = [42, 123, 2026, 7, 99]

ALGORITHMS = [
    "FCFS",
    "Priority",
    "Integrated Fixed",
    "Integrated Elastic"
]


# Run experiments

def run_experiments():

    results = []

    total_runs = (
        len(WORKLOAD_SIZES)
        * len(SEEDS)
        * len(ALGORITHMS)
    )

    run_number = 0

    for size in WORKLOAD_SIZES:

        for seed in SEEDS:

            # Same workload for every algorithm

            jobs = generate_jobs(size, seed=seed)

            for algorithm in ALGORITHMS:

                run_number += 1

                print(
                    f"[{run_number}/{total_runs}] "
                    f"Jobs={size}, Seed={seed}, "
                    f"Algorithm={algorithm}"
                )

                metrics, completed = simulate(
                    jobs,
                    algorithm
                )

                # Validate simulation

                assert len(completed) == size

                assert len({
                    j["job_id"]
                    for j in completed
                }) == size

                assert all(
                    j["jct"] ==
                    j["duration"] + j["waiting_time"]
                    for j in completed
                )

                metrics["Workload Size"] = size
                metrics["Seed"] = seed

                results.append(metrics)

    return pd.DataFrame(results)


# Calculate mean and standard deviation

def summarize_results(df):

    summary = df.groupby(
        ["Workload Size", "Algorithm"]
    ).mean(numeric_only=True)

    summary = summary.drop(
        columns=["Seed"],
        errors="ignore"
    ).reset_index()

    std = df.groupby(
        ["Workload Size", "Algorithm"]
    ).std(numeric_only=True)

    std = std.drop(
        columns=["Seed"],
        errors="ignore"
    ).reset_index()

    summary.to_csv(
        RESULTS_DIR / "average_results.csv",
        index=False
    )

    std.to_csv(
        RESULTS_DIR / "standard_deviation.csv",
        index=False
    )

    return summary


# Generate comparison graphs

def plot_metric(df, metric, ylabel, filename):

    plt.figure(figsize=(10, 6))

    x = np.arange(len(WORKLOAD_SIZES))

    width = 0.19

    colors = [
        "#64748b",
        "#f59e0b",
        "#2563eb",
        "#16a34a"
    ]

    for i, algorithm in enumerate(ALGORITHMS):

        subset = df[
            df["Algorithm"] == algorithm
        ]

        grouped = subset.groupby(
            "Workload Size"
        )[metric]

        means = grouped.mean().reindex(
            WORKLOAD_SIZES
        )

        stds = grouped.std().reindex(
            WORKLOAD_SIZES
        ).fillna(0)

        positions = x + (i - 1.5) * width

        plt.bar(
            positions,
            means,
            width=width,
            yerr=stds,
            capsize=3,
            label=algorithm,
            color=colors[i]
        )

    plt.xticks(x, WORKLOAD_SIZES)

    plt.xlabel("Number of ML Jobs")
    plt.ylabel(ylabel)

    plt.title(metric + " Comparison")

    plt.legend()

    plt.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        GRAPHS_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Graph saved:", filename)


# Generate all research graphs

def generate_graphs(df):

    graph_configs = [

        (
            "Average Waiting Time",
            "Waiting Time (seconds)",
            "01_waiting_time.png"
        ),

        (
            "Average JCT",
            "Job Completion Time (seconds)",
            "02_job_completion_time.png"
        ),

        (
            "Average Inference JCT",
            "Inference JCT (seconds)",
            "03_inference_jct.png"
        ),

        (
            "Makespan",
            "Total Completion Time (seconds)",
            "04_makespan.png"
        ),

        (
            "Throughput Jobs per Minute",
            "Jobs per Minute",
            "05_throughput.png"
        ),

        (
            "Memory Utilization Percent",
            "GPU Memory Utilization (%)",
            "06_memory_utilization.png"
        ),

        (
            "SLA Violation Percent",
            "SLA Violations (%)",
            "07_sla_violations.png"
        ),

        (
            "GPU Seconds",
            "GPU Resource Time (GPU-seconds)",
            "08_gpu_seconds.png"
        ),

        (
            "Preemptions",
            "Number of Preemptions",
            "09_preemptions.png"
        ),

        (
            "Scale Out Events",
            "Number of Scale-out Events",
            "10_scale_out.png"
        ),

        (
            "Scale In Events",
            "Number of Scale-in Events",
            "11_scale_in.png"
        )
    ]

    for metric, ylabel, filename in graph_configs:

        plot_metric(
            df,
            metric,
            ylabel,
            filename
        )


# Calculate percentage improvements

def calculate_improvements(summary):

    improvement_rows = []

    lower_is_better = [
        "Average Waiting Time",
        "Average JCT",
        "Average Inference JCT",
        "Makespan",
        "GPU Seconds",
        "SLA Violation Percent"
    ]

    higher_is_better = [
        "Throughput Jobs per Minute",
        "Memory Utilization Percent"
    ]

    for size in WORKLOAD_SIZES:

        subset = summary[
            summary["Workload Size"] == size
        ]

        baseline = subset[
            subset["Algorithm"] == "FCFS"
        ].iloc[0]

        proposed = subset[
            subset["Algorithm"]
            == "Integrated Elastic"
        ].iloc[0]

        for metric in (
            lower_is_better + higher_is_better
        ):

            base = baseline[metric]
            new = proposed[metric]

            if pd.isna(base) or pd.isna(new) or base == 0:

                improvement = None

            elif metric in lower_is_better:

                improvement = (
                    (base - new) / base
                ) * 100

            else:

                improvement = (
                    (new - base) / base
                ) * 100

            improvement_rows.append({
                "Workload Size": size,
                "Metric": metric,
                "FCFS": base,
                "Integrated Elastic": new,
                "Improvement Percent": improvement
            })

    improvements = pd.DataFrame(
        improvement_rows
    )

    improvements.to_csv(
        RESULTS_DIR / "improvements.csv",
        index=False
    )

    return improvements


# Main program

if __name__ == "__main__":

    print("=" * 75)
    print("DYNAMOML PERFORMANCE EVALUATION")
    print("=" * 75)

    print("\nStarting experiments...\n")

    df = run_experiments()

    df.to_csv(
        RESULTS_DIR / "all_experiment_results.csv",
        index=False
    )

    print("\nAll experiments completed.")

    print("Total simulation runs:", len(df))

    print(
        "Total job executions:",
        df["Total Jobs"].sum()
    )

    print("\nCalculating average results...")

    summary = summarize_results(df)

    print("\nGenerating research graphs...")

    generate_graphs(df)

    improvements = calculate_improvements(
        summary
    )

    print("\nAVERAGE PERFORMANCE RESULTS")

    print(
        summary.round(2).to_string(index=False)
    )

    print("\nPERFORMANCE IMPROVEMENTS")

    print(
        improvements.round(2).to_string(
            index=False
        )
    )

    print("\nResults directory:", RESULTS_DIR)

    print("Graphs directory:", GRAPHS_DIR)

    print("\nPERFORMANCE EVALUATION COMPLETED")
