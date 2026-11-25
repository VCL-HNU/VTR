"""Optional per-step traces and plots for State5 evaluation."""

from dataclasses import asdict
import json
from pathlib import Path


class JsonlLogger:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = path.open("a", buffering=1)

    def write(self, record):
        self._stream.write(json.dumps(record, allow_nan=False) + "\n")

    def metadata(self, scheduler):
        self.write({
            "kind": "metadata",
            "strategy": scheduler.config.strategy_name,
            "calibration": asdict(scheduler.calibration),
            "config": asdict(scheduler.config),
            "decoder": scheduler.decoder.signature(),
        })

    def close(self):
        self._stream.close()


def plot_trace(log_path, output_path, *, episode=0):
    """Plot the acknowledged action speeds; predicted but unexecuted actions are excluded."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    with Path(log_path).open() as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    executed = [
        row for row in records
        if row.get("episode") == episode and row.get("kind") == "executed"
    ]
    if not executed:
        raise ValueError(f"No executed actions in {log_path}")
    metadata = next((row for row in records if row.get("kind") == "metadata"), None)
    config = metadata["config"] if metadata else {}
    steps = np.arange(len(executed))

    # Group contiguous acknowledged actions by query rather than using predictions.
    groups = []
    for step, row in enumerate(executed):
        if not groups or groups[-1]["query_id"] != row["query_id"]:
            groups.append({
                "query_id": row["query_id"],
                "start": step,
                "count": 0,
                "selected": row["selected_horizon"],
            })
        groups[-1]["count"] += 1

    fig, axes = plt.subplots(
        3, 1, figsize=(14, 9), sharex=True,
        gridspec_kw={"height_ratios": [3, 1.5, 1.5]}, constrained_layout=True,
    )
    for key, label, color in (
        ("raw_speed", "Executed action speed", "#495057"),
        ("fast_ewma", "Fast EWMA", "#e8590c"),
        ("slow_ewma", "Slow EWMA", "#0b7285"),
    ):
        axes[0].plot(steps, [row[key] for row in executed], label=label,
                     color=color, linewidth=1.2 if key == "raw_speed" else 1.8,
                     alpha=0.75 if key == "raw_speed" else 1.0)
    axes[0].set_ylabel("Speed (action delta / step)")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.2)

    axes[1].plot(steps, [row["ratio"] for row in executed], color="#5f3dc4",
                 linewidth=1.5, label="Fast / slow EWMA floor")
    axes[1].axhline(config.get("enter_ratio", 0.75), color="#e8590c",
                    linestyle="--", label="Mapping lower threshold")
    axes[1].axhline(config.get("exit_ratio", 1.2), color="#0b7285",
                    linestyle="--", label="Mapping upper threshold")
    axes[1].set_ylabel("Speed ratio")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.2)

    for group in groups:
        axes[2].bar(group["start"], group["count"], width=group["count"],
                    align="edge", color="#74c0fc", edgecolor="white")
        axes[2].plot(group["start"], group["selected"], marker="_",
                     color="#d9480f", markersize=10)
    axes[2].set_ylabel("Chunk length")
    axes[2].set_xlabel("Executed control step")
    axes[2].set_xlim(0, len(executed))
    axes[2].grid(axis="y", alpha=0.2)
    fig.suptitle(
        f"State5 replay: executed speed and chunk schedule "
        f"({len(executed)} steps, {len(groups)} replans)"
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)

