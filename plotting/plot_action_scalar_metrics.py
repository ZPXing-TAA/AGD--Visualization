#!/usr/bin/env python3
"""Plot per-step scalar metrics over AgentDojo action tokens."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_universal_episode_triplet import (
    DEFAULT_PANEL_COLORS,
    agentdojo_action_indices,
    agentdojo_steps,
    expand_paths,
    generation_metric_value,
    iter_json_records,
    record_matches,
)


def action_metric_values(turn: dict[str, Any], metric: str) -> list[float]:
    values: list[float] = []
    for token_idx in agentdojo_action_indices(turn):
        value = generation_metric_value(turn, metric, token_idx)
        if value is not None:
            values.append(value)
    return values


def smoothness(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    diffs = [abs(values[idx] - values[idx - 1]) for idx in range(1, len(values))]
    return float(sum(diffs) / len(diffs))


def grow_1d(array: np.ndarray, length: int, fill_value: float | int = 0) -> np.ndarray:
    if array.shape[0] >= length:
        return array
    grown = np.full(length, fill_value, dtype=array.dtype)
    grown[: array.shape[0]] = array
    return grown


def build_panel_summary(panel: dict[str, Any], base_dir: Path, metric: str) -> tuple[dict[str, Any], dict[str, Any]]:
    paths = expand_paths(panel.get("paths") or [], base_dir)
    filters = panel.get("filters") or {}
    per_file_counts: dict[str, int] = {}

    input_episode_count = 0
    selected_episode_count = 0
    skipped_no_action_episode_count = 0

    token_sum = np.zeros(1, dtype=float)
    token_sumsq = np.zeros(1, dtype=float)
    token_count = np.zeros(1, dtype=int)
    turn_count = np.zeros(1, dtype=int)
    smooth_sum = np.zeros(1, dtype=float)
    smooth_count = np.zeros(1, dtype=int)

    def ensure_step_capacity(length: int) -> None:
        nonlocal token_sum, token_sumsq, token_count, turn_count, smooth_sum, smooth_count
        token_sum = grow_1d(token_sum, length, 0.0)
        token_sumsq = grow_1d(token_sumsq, length, 0.0)
        token_count = grow_1d(token_count, length, 0)
        turn_count = grow_1d(turn_count, length, 0)
        smooth_sum = grow_1d(smooth_sum, length, 0.0)
        smooth_count = grow_1d(smooth_count, length, 0)

    for path in paths:
        file_count = 0
        for record in iter_json_records(path):
            if not record_matches(record, filters):
                continue
            input_episode_count += 1
            file_count += 1

            turns = agentdojo_steps(record)
            action_turns = [(idx, turn) for idx, turn in enumerate(turns) if agentdojo_action_indices(turn)]
            if not action_turns:
                skipped_no_action_episode_count += 1
                continue

            selected_episode_count += 1
            ensure_step_capacity(max(1, len(turns)))

            for step_idx, turn in action_turns:
                values = action_metric_values(turn, metric)
                if not values:
                    continue
                ensure_step_capacity(step_idx + 1)
                turn_count[step_idx] += 1
                token_count[step_idx] += len(values)
                token_sum[step_idx] += float(sum(values))
                token_sumsq[step_idx] += float(sum(value * value for value in values))
                turn_smoothness = smoothness(values)
                if turn_smoothness is not None:
                    smooth_sum[step_idx] += turn_smoothness
                    smooth_count[step_idx] += 1
        per_file_counts[str(path)] = file_count

    max_steps = int(token_count.shape[0])
    mean = np.full(max_steps, np.nan, dtype=float)
    variance = np.full(max_steps, np.nan, dtype=float)
    smooth = np.full(max_steps, np.nan, dtype=float)

    valid_tokens = token_count > 0
    mean[valid_tokens] = token_sum[valid_tokens] / token_count[valid_tokens]
    variance[valid_tokens] = token_sumsq[valid_tokens] / token_count[valid_tokens] - mean[valid_tokens] ** 2
    variance[valid_tokens] = np.maximum(variance[valid_tokens], 0.0)

    valid_smooth = smooth_count > 0
    smooth[valid_smooth] = smooth_sum[valid_smooth] / smooth_count[valid_smooth]

    return {
        "input_episode_count": input_episode_count,
        "selected_episode_count": selected_episode_count,
        "skipped_no_action_episode_count": skipped_no_action_episode_count,
        "max_steps": max_steps,
        "mean": mean,
        "variance": variance,
        "smoothness": smooth,
        "token_count": token_count,
        "turn_count": turn_count,
        "smoothness_turn_count": smooth_count,
    }, {
        "expanded_paths": [str(path) for path in paths],
        "filters": filters,
        "per_file_selected_counts": per_file_counts,
    }


def scale_for(values: list[np.ndarray], configured: Any = None, default_min: float = 0.0) -> tuple[float, float]:
    if isinstance(configured, list) and len(configured) == 2:
        return float(configured[0]), float(configured[1])
    finite_arrays = [array[np.isfinite(array)] for array in values]
    nonempty_arrays = [array for array in finite_arrays if array.size]
    finite_values = np.concatenate(nonempty_arrays) if nonempty_arrays else np.array([])
    if finite_values.size == 0:
        return default_min, default_min + 1.0
    high = float(np.max(finite_values))
    if high <= default_min:
        high = default_min + 1.0
    return default_min, high * 1.15


def plot_from_config(config: dict[str, Any]) -> dict[str, Any]:
    base_dir = Path(config.get("base_dir") or ".")
    metric = config.get("metric") or "entropy"
    panels = []
    for idx, panel in enumerate(config["panels"]):
        copied = dict(panel)
        copied.setdefault("key", f"panel_{idx}")
        copied.setdefault("label", copied["key"])
        copied.setdefault("color", DEFAULT_PANEL_COLORS[idx % len(DEFAULT_PANEL_COLORS)])
        panels.append(copied)

    summaries: dict[str, dict[str, Any]] = {}
    load_meta: dict[str, Any] = {}
    for panel in panels:
        summary, meta = build_panel_summary(panel, base_dir, metric)
        summaries[panel["key"]] = summary
        load_meta[panel["key"]] = meta

    scales = config.get("scales") or {}
    mean_scale = scale_for([summaries[p["key"]]["mean"] for p in panels], scales.get("mean"))
    variance_scale = scale_for([summaries[p["key"]]["variance"] for p in panels], scales.get("variance"))
    smooth_scale = scale_for([summaries[p["key"]]["smoothness"] for p in panels], scales.get("smoothness"))
    count_scale = scale_for([summaries[p["key"]]["turn_count"].astype(float) for p in panels], scales.get("turn_count"))

    fig, axes = plt.subplots(4, 1, figsize=(12.5, 12.0), sharex=True, constrained_layout=True)
    rows = [
        ("mean", f"Action-token {metric} mean", mean_scale),
        ("variance", f"Action-token {metric} variance", variance_scale),
        ("smoothness", f"Action-token {metric} smoothness", smooth_scale),
        ("turn_count", "Action turns", count_scale),
    ]

    max_steps = 1
    for panel in panels:
        summary = summaries[panel["key"]]
        max_steps = max(max_steps, summary["max_steps"])
        x_values = np.arange(summary["max_steps"])
        for ax, (field, _, _) in zip(axes, rows):
            values = summary[field].astype(float) if hasattr(summary[field], "astype") else summary[field]
            valid = np.isfinite(values)
            ax.plot(
                x_values[valid],
                values[valid],
                color=panel["color"],
                marker="o",
                linewidth=2.0,
                markersize=4.0,
                label=f"{panel['label']} n={summary['selected_episode_count']}",
            )

    for ax, (_, ylabel, scale) in zip(axes, rows):
        ax.set_ylabel(ylabel)
        ax.set_ylim(*scale)
        ax.grid(axis="y", color="#dddddd", linewidth=0.8)

    axes[0].set_title(config.get("title") or f"AgentDojo action-token {metric} scalar metrics")
    axes[-1].set_xlabel("Assistant turn index")
    axes[-1].set_xticks(np.arange(max_steps))
    axes[-1].set_xlim(-0.5, max_steps - 0.5)
    axes[0].legend(loc="upper right", fontsize=8.5)

    output_dir = config.get("output_dir")
    output_png = Path(output_dir) / "scalar_metrics.png" if output_dir else Path(config.get("output_png") or "analysis/action_scalar_metrics.png")
    output_summary = Path(config.get("summary_json") or output_png.with_suffix(".summary.json"))
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=int(config.get("dpi") or 180))
    plt.close(fig)

    output = {
        "definition": {
            "metric": metric,
            "episode_selection": "episodes with at least one assistant turn containing uncertainty.action_token_indices",
            "mean": f"mean {metric} over all action tokens at each assistant turn index",
            "variance": f"population variance of {metric} over all action tokens at each assistant turn index",
            "smoothness": f"mean absolute adjacent-token change in {metric}, averaged over action turns at each index",
            "turn_count": "number of action turns at each assistant turn index",
        },
        "output_png": str(output_png),
        "load_meta": load_meta,
        "panels": {
            panel["key"]: {
                "input_episode_count": summaries[panel["key"]]["input_episode_count"],
                "selected_episode_count": summaries[panel["key"]]["selected_episode_count"],
                "skipped_no_action_episode_count": summaries[panel["key"]]["skipped_no_action_episode_count"],
                "max_steps": summaries[panel["key"]]["max_steps"],
                "mean": summaries[panel["key"]]["mean"].tolist(),
                "variance": summaries[panel["key"]]["variance"].tolist(),
                "smoothness": summaries[panel["key"]]["smoothness"].tolist(),
                "token_count": summaries[panel["key"]]["token_count"].tolist(),
                "turn_count": summaries[panel["key"]]["turn_count"].tolist(),
                "smoothness_turn_count": summaries[panel["key"]]["smoothness_turn_count"].tolist(),
            }
            for panel in panels
        },
    }
    output_summary.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot AgentDojo action-token scalar metrics.")
    parser.add_argument("--config", type=Path, required=True, help="JSON config file.")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = plot_from_config(config)
    print(json.dumps({"output_png": output["output_png"], "summary_json": str(Path(output["output_png"]).with_suffix(".summary.json"))}, indent=2))


if __name__ == "__main__":
    main()
