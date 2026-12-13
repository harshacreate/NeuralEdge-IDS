"""Compare both training methods over several independent data seeds."""
import argparse
import json
import statistics

from experiments.run import nonnegative_seed, run

METRICS = ("detection_rate", "false_alarm_rate", "precision", "f1")


def summarize(values):
    if len(values) < 2:
        raise ValueError("Use at least two runs to measure variation.")
    return {
        "mean": statistics.mean(values),
        "sample_std": statistics.stdev(values),
        "min": min(values),
        "max": max(values),
    }


def paired_differences(runs, condition, metric):
    """Compare models on matching data seeds; positive means federated is higher."""
    return summarize([
        item["result"]["federated"][condition][metric]
        - item["result"]["centralized"][condition][metric]
        for item in runs
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=nonnegative_seed, nargs="+", default=list(range(5)))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2:
        parser.error("Provide at least two different seeds.")
    runs = [{"seed": seed, "result": run(seed)} for seed in args.seeds]
    summary = {}
    for model in ("centralized", "federated"):
        summary[model] = {}
        for condition in ("in_distribution", "under_drift"):
            summary[model][condition] = {
                metric: summarize([
                    item["result"][model][condition][metric] for item in runs
                ])
                for metric in METRICS
            }
    print(json.dumps({
        "data": "synthetic IoT traffic",
        "note": "Variation across seeds measures this simulation only.",
        "runs": runs,
        "summary": summary,
        "paired_federated_minus_centralized": {
            condition: {
                metric: paired_differences(runs, condition, metric)
                for metric in METRICS
            }
            for condition in ("in_distribution", "under_drift")
        },
    }, indent=2))


if __name__ == "__main__":
    main()
