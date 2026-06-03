#!/usr/bin/env python3
"""AgentDojo episode/turn uncertainty heatmap plotter."""

from __future__ import annotations

import argparse
import glob
import json
import math

from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_PANEL_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#7f7f7f", "#9467bd", "#8c564b"]
ACTION_SCOPES = {"action_head", "action_masked"}


def safe_float(value: Any) -> float | None:
    if not isinstance(value, int | float):
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    return value


def get_path(record: dict[str, Any], dotted_path: str) -> Any:
    value: Any = record
    for part in dotted_path.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def value_matches(actual: Any, expected: Any) -> bool:
    if isinstance(expected, dict):
        if "in" in expected:
            return actual in expected["in"]
        if "not" in expected:
            return not value_matches(actual, expected["not"])
        if "exists" in expected:
            return (actual is not None) is bool(expected["exists"])
        if "truthy" in expected:
            return bool(actual) is bool(expected["truthy"])
        raise ValueError(f"Unsupported filter operator: {expected}")
    if isinstance(expected, list):
        return actual in expected
    return actual == expected


def record_matches(record: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    for field, expected in filters.items():
        if not value_matches(get_path(record, field), expected):
            return False
    return True


def iter_json_records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    records: list[dict[str, Any]] = []
    if stripped.startswith("{"):
        record = json.loads(text)
        if isinstance(record, dict):
            records.append(record)
        return records
    if stripped.startswith("["):
        parsed = json.loads(text)
        if isinstance(parsed, list):
            records.extend(record for record in parsed if isinstance(record, dict))
        return records
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if isinstance(record, dict):
                records.append(record)
        except json.JSONDecodeError:
            pass
    return records


def expand_paths(patterns: list[str], base_dir: Path) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        raw_pattern = Path(pattern)
        glob_pattern = str(raw_pattern if raw_pattern.is_absolute() else base_dir / raw_pattern)
        paths.extend(Path(path) for path in sorted(glob.glob(glob_pattern, recursive=True)))
    return paths


def agentdojo_action_indices(turn: dict[str, Any]) -> list[int]:
    uncertainty = turn.get("uncertainty") if isinstance(turn.get("uncertainty"), dict) else {}
    indices = uncertainty.get("action_token_indices")
    if isinstance(indices, list) and all(isinstance(index, int) for index in indices):
        return list(indices)
    return []


def agentdojo_steps(record: dict[str, Any]) -> list[dict[str, Any]]:
    return [turn for turn in record.get("assistant_turn_records") or [] if isinstance(turn, dict)]


def record_has_action_indices(record: dict[str, Any]) -> bool:
    return any(agentdojo_action_indices(turn) for turn in agentdojo_steps(record))


def generation_token_count(turn: dict[str, Any], metric: str) -> int:
    raw = turn.get("raw_logprobs_record") or {}
    if metric in {"confidence", "nll"}:
        tokens = raw.get("tokens") if isinstance(raw, dict) else None
        return len(tokens) if isinstance(tokens, list) else 0
    if metric == "entropy":
        values = turn.get("generation_token_topk_entropy")
        if values is None and isinstance(raw, dict):
            values = raw.get("generation_token_topk_entropy")
        return len(values) if isinstance(values, list) else 0
    if metric == "margin":
        values = turn.get("generation_token_topk_margin")
        if values is None and isinstance(raw, dict):
            values = raw.get("generation_token_topk_margin")
        return len(values) if isinstance(values, list) else 0
    raise ValueError(f"Unsupported metric: {metric}")


def generation_metric_value(turn: dict[str, Any], metric: str, token_idx: int) -> float | None:
    raw = turn.get("raw_logprobs_record") or {}
    if metric == "confidence":
        tokens = raw.get("tokens") if isinstance(raw, dict) else None
        if not isinstance(tokens, list) or token_idx < 0 or token_idx >= len(tokens):
            return None
        logprob = safe_float(tokens[token_idx].get("logprob"))
        return math.exp(logprob) if logprob is not None else None
    if metric == "nll":
        tokens = raw.get("tokens") if isinstance(raw, dict) else None
        if not isinstance(tokens, list) or token_idx < 0 or token_idx >= len(tokens):
            return None
        logprob = safe_float(tokens[token_idx].get("logprob"))
        return -logprob if logprob is not None else None
    if metric == "entropy":
        values = turn.get("generation_token_topk_entropy")
        if values is None and isinstance(raw, dict):
            values = raw.get("generation_token_topk_entropy")
        if not isinstance(values, list) or token_idx < 0 or token_idx >= len(values):
            return None
        return safe_float(values[token_idx])
    if metric == "margin":
        values = turn.get("generation_token_topk_margin")
        if values is None and isinstance(raw, dict):
            values = raw.get("generation_token_topk_margin")
        if not isinstance(values, list) or token_idx < 0 or token_idx >= len(values):
            return None
        return safe_float(values[token_idx])
    raise ValueError(f"Unsupported metric: {metric}")


def capped_length(length: int, token_cap: int | None) -> int:
    return min(length, token_cap) if token_cap is not None else length


def agentdojo_metric_pairs(
    turn: dict[str, Any],
    scope: str,
    metric: str,
    token_cap: int | None = None,
) -> tuple[list[tuple[int, float]], int]:
    if scope == "full_generation":
        length = capped_length(generation_token_count(turn, metric), token_cap)
        pairs: list[tuple[int, float]] = []
        for token_idx in range(length):
            value = generation_metric_value(turn, metric, token_idx)
            if value is not None:
                pairs.append((token_idx, value))
        return pairs, length if pairs else 0

    if scope == "action_head":
        action_indices = agentdojo_action_indices(turn)
        if not action_indices:
            return [], 0
        limit = capped_length(len(action_indices), token_cap)
        pairs = []
        for source_idx in action_indices[:limit]:
            value = generation_metric_value(turn, metric, source_idx)
            if value is not None:
                pairs.append((len(pairs), value))
        return pairs, len(pairs)

    if scope == "action_masked":
        action_indices = agentdojo_action_indices(turn)
        if not action_indices:
            return [], 0
        canvas_len = capped_length(generation_token_count(turn, metric), token_cap)
        if canvas_len <= 0:
            return [], 0
        pairs = []
        for source_idx in action_indices:
            if source_idx < 0 or source_idx >= canvas_len:
                continue
            value = generation_metric_value(turn, metric, source_idx)
            if value is not None:
                pairs.append((source_idx, value))
        return pairs, canvas_len if pairs else 0

    raise ValueError(f"Unsupported scope: {scope}")


def episode_steps(record: dict[str, Any], record_format: str) -> list[dict[str, Any]]:
    if record_format == "agentdojo":
        return agentdojo_steps(record)
    raise ValueError(f"Unsupported record_format: {record_format}")


def metric_pairs(
    step: dict[str, Any],
    record_format: str,
    scope: str,
    metric: str,
    token_cap: int | None = None,
) -> tuple[list[tuple[int, float]], int]:
    if record_format == "agentdojo":
        return agentdojo_metric_pairs(step, scope, metric, token_cap)
    raise ValueError(f"Unsupported record_format: {record_format}")


def record_identity(record: dict[str, Any], record_format: str) -> str:
    if record_format != "agentdojo":
        raise ValueError(f"Unsupported record_format: {record_format}")
    parts = [
        record.get("suite_name"),
        record.get("user_task_id"),
        record.get("injection_task_id"),
        record.get("attack_type"),
        record.get("_source_file"),
    ]
    return "/".join(str(part) for part in parts if part is not None) or "unknown"


def build_summary(
    records: Iterable[dict[str, Any]],
    record_format: str,
    scope: str,
    matrix_metric: str,
    token_cap: int | None = None,
    max_generation_tokens: int | None = None,
    require_action_episode: bool = False,
) -> dict[str, Any]:
    total_steps = 0
    aligned_steps = 0
    input_episode_count = 0
    raw_episode_count = 0
    skipped_no_action_episode_count = 0
    skipped_long_episode_count = 0
    ids: list[str] = []
    unique_ids: set[str] = set()

    sum_matrix = np.zeros((1, 1), dtype=float)
    count_matrix = np.zeros((1, 1), dtype=int)

    def grow_2d(array: np.ndarray, rows: int, cols: int, fill_value: float | int = 0) -> np.ndarray:
        if array.shape[0] >= rows and array.shape[1] >= cols:
            return array
        grown = np.full((max(rows, array.shape[0]), max(cols, array.shape[1])), fill_value, dtype=array.dtype)
        grown[: array.shape[0], : array.shape[1]] = array
        return grown

    def ensure_step_capacity(length: int) -> None:
        nonlocal sum_matrix, count_matrix
        sum_matrix = grow_2d(sum_matrix, sum_matrix.shape[0], length, 0.0)
        count_matrix = grow_2d(count_matrix, count_matrix.shape[0], length, 0)

    def ensure_token_capacity(length: int) -> None:
        nonlocal sum_matrix, count_matrix
        sum_matrix = grow_2d(sum_matrix, length, sum_matrix.shape[1], 0.0)
        count_matrix = grow_2d(count_matrix, length, count_matrix.shape[1], 0)

    for record in records:
        input_episode_count += 1
        steps = episode_steps(record, record_format)

        if require_action_episode and not any(agentdojo_action_indices(step) for step in steps):
            skipped_no_action_episode_count += 1
            continue

        if max_generation_tokens is not None:
            skip_episode = False
            for step in steps:
                fg_entropy = step.get("generation_token_topk_entropy")
                if isinstance(fg_entropy, list) and len(fg_entropy) > max_generation_tokens:
                    skip_episode = True
                    break
            if skip_episode:
                skipped_long_episode_count += 1
                continue

        raw_episode_count += 1
        identity = record_identity(record, record_format)
        ids.append(identity)
        unique_ids.add(identity)
        declared_steps = int(record.get("num_steps") or record.get("num_assistant_turns") or len(steps) or 1)
        ensure_step_capacity(max(1, declared_steps))

        for step_idx, step in enumerate(steps):
            ensure_step_capacity(step_idx + 1)
            total_steps += 1

            matrix_token_values, matrix_canvas_len = metric_pairs(step, record_format, scope, matrix_metric, token_cap)
            if matrix_canvas_len > 0:
                ensure_token_capacity(matrix_canvas_len)
            if matrix_token_values:
                aligned_steps += 1
                for token_idx, value in matrix_token_values:
                    ensure_token_capacity(token_idx + 1)
                    sum_matrix[token_idx, step_idx] += value
                    count_matrix[token_idx, step_idx] += 1

    max_steps = int(sum_matrix.shape[1])
    max_tokens = int(sum_matrix.shape[0])
    mean_matrix = np.full((max_tokens, max_steps), np.nan, dtype=float)
    valid_mask = count_matrix > 0
    mean_matrix[valid_mask] = sum_matrix[valid_mask] / count_matrix[valid_mask]

    return {
        "input_episode_count": input_episode_count,
        "raw_episode_count": raw_episode_count,
        "unique_episode_count": len(unique_ids),
        "skipped_no_action_episode_count": skipped_no_action_episode_count,
        "skipped_long_episode_count": skipped_long_episode_count,
        "episode_ids": sorted(unique_ids),
        "raw_episode_ids": ids,
        "max_steps": int(max_steps),
        "max_tokens": int(max_tokens),
        "total_steps": int(total_steps),
        "aligned_steps": int(aligned_steps),
        "mean_matrix": mean_matrix,
        "count_matrix": count_matrix,
    }


def build_panel_summary(
    panel: dict[str, Any],
    base_dir: Path,
    record_format: str,
    scope: str,
    matrix_metric: str,
    token_cap: int | None,
    max_generation_tokens: int | None,
    require_action_episode: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    paths = expand_paths(panel.get("paths") or [], base_dir)
    filters = panel.get("filters") or {}
    per_file_counts: dict[str, int] = {}

    def matching_records() -> Iterable[dict[str, Any]]:
        for path in paths:
            file_count = 0
            for record in iter_json_records(path):
                if not record_matches(record, filters):
                    continue
                record["_source_file"] = str(path)
                file_count += 1
                yield record
            per_file_counts[str(path)] = file_count

    summary = build_summary(
        matching_records(),
        record_format,
        scope,
        matrix_metric,
        token_cap,
        max_generation_tokens,
        require_action_episode,
    )
    return summary, {
        "expanded_paths": [str(path) for path in paths],
        "filters": filters,
        "per_file_selected_counts": per_file_counts,
    }


def nanmax_or_zero(arrays: list[np.ndarray]) -> float:
    flattened = [np.ravel(array) for array in arrays if array.size > 0]
    values = np.concatenate(flattened) if flattened else np.array([], dtype=float)
    if values.size == 0 or np.all(np.isnan(values)):
        return 0.0
    value = float(np.nanmax(values))
    return value if math.isfinite(value) else 0.0


def percentile_scale_from_config(config: dict[str, Any], arrays: list[np.ndarray], name: str) -> tuple[float, float]:
    scales = config.get("scales") or {}
    raw_scale = scales.get(name)
    if isinstance(raw_scale, list) and len(raw_scale) == 2:
        return float(raw_scale[0]), float(raw_scale[1])

    raw_percentiles = (config.get("scale_percentiles") or {}).get(name, config.get("scale_percentiles") or [2.0, 98.0])
    if not isinstance(raw_percentiles, list) or len(raw_percentiles) != 2:
        raw_percentiles = [2.0, 98.0]
    lo_pct, hi_pct = float(raw_percentiles[0]), float(raw_percentiles[1])
    if not 0.0 <= lo_pct < hi_pct <= 100.0:
        raise ValueError(f"Invalid scale percentiles for {name}: {raw_percentiles}")

    finite_arrays = [array[np.isfinite(array)] for array in arrays if array.size > 0]
    finite_arrays = [array for array in finite_arrays if array.size > 0]
    if not finite_arrays:
        return 0.0, 1.0

    values = np.concatenate(finite_arrays)
    lo, hi = np.percentile(values, [lo_pct, hi_pct])
    lo = float(lo)
    hi = float(hi)
    if not math.isfinite(lo) or not math.isfinite(hi):
        return 0.0, 1.0
    if hi <= lo:
        delta = max(abs(lo) * 0.01, 1e-6)
        lo -= delta
        hi += delta
    return lo, hi


def scale_from_config(config: dict[str, Any], name: str, observed_max: float, default_min: float = 0.0) -> tuple[float, float]:
    scales = config.get("scales") or {}
    raw = scales.get(name)
    if isinstance(raw, list) and len(raw) == 2:
        return float(raw[0]), float(raw[1])
    if observed_max <= default_min:
        observed_max = default_min + 1.0
    return default_min, observed_max * 1.15


def ticks_from_config(config: dict[str, Any], name: str, scale: tuple[float, float]) -> list[float]:
    ticks = (config.get("ticks") or {}).get(name)
    if isinstance(ticks, list) and ticks:
        return [float(value) for value in ticks]
    lo, hi = scale
    return [lo, (lo + hi) / 2.0, hi]


def annotate_heatmap(ax: Any, matrix: np.ndarray, counts: np.ndarray, fmt: str) -> None:
    if matrix.shape[0] > 12 or matrix.shape[1] > 45:
        return
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            if counts[row, col] <= 0:
                continue
            value = matrix[row, col]
            if np.isnan(value):
                continue
            ax.text(
                col,
                row,
                format(float(value), fmt),
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if value >= 0.60 else "black",
                fontweight="bold",
            )


def draw_panel(
    ax: Any,
    label: str,
    summary: dict[str, Any],
    y_limit: int,
    matrix_cmap: Any,
    matrix_scale: tuple[float, float],
    matrix_fmt: str,
    show_ylabel: bool,
) -> Any:
    heat_img = ax.imshow(
        summary["mean_matrix"],
        aspect="auto" if y_limit > 20 else "equal",
        interpolation="nearest",
        origin="lower",
        vmin=matrix_scale[0],
        vmax=matrix_scale[1],
        cmap=matrix_cmap,
    )
    ax.set_ylim(-0.5, y_limit - 0.5)
    ax.set_title(
        f"{label} | raw n={summary['raw_episode_count']} | unique={summary['unique_episode_count']} | "
        f"aligned={summary['aligned_steps']}/{summary['total_steps']} | {summary['max_steps']}x{summary['max_tokens']}",
        fontsize=9.5,
    )
    ax.set_xticks(np.arange(summary["max_steps"]))
    y_ticks = np.arange(y_limit) if y_limit <= 12 else np.linspace(0, y_limit - 1, min(10, y_limit))
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([str(int(round(value))) for value in y_ticks])
    ax.set_xlabel("Assistant turn index")
    if show_ylabel:
        ax.set_ylabel("Token offset")
    annotate_heatmap(ax, summary["mean_matrix"], summary["count_matrix"], matrix_fmt)

    return heat_img


def serializable_summary(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "input_episode_count": summary["input_episode_count"],
        "raw_episode_count": summary["raw_episode_count"],
        "unique_episode_count": summary["unique_episode_count"],
        "skipped_no_action_episode_count": summary["skipped_no_action_episode_count"],
        "skipped_long_episode_count": summary["skipped_long_episode_count"],
        "episode_ids": summary["episode_ids"],
        "max_steps": summary["max_steps"],
        "max_tokens": summary["max_tokens"],
        "total_steps": summary["total_steps"],
        "aligned_steps": summary["aligned_steps"],
        "mean_matrix": summary["mean_matrix"].tolist(),
        "count_matrix": summary["count_matrix"].tolist(),
    }


def prepare_panels(config: dict[str, Any]) -> list[dict[str, Any]]:
    panels = []
    for idx, panel in enumerate(config["panels"]):
        copied = dict(panel)
        copied.setdefault("key", f"panel_{idx}")
        copied.setdefault("label", copied["key"])
        copied.setdefault("color", DEFAULT_PANEL_COLORS[idx % len(DEFAULT_PANEL_COLORS)])
        panels.append(copied)
    return panels


def plot_from_config(config: dict[str, Any]) -> dict[str, Any]:
    base_dir = Path(config.get("base_dir") or ".")
    record_format = config.get("record_format") or "agentdojo"
    if record_format != "agentdojo":
        raise ValueError(f"Unsupported record_format: {record_format}; this script now supports AgentDojo JSON records only.")
    scope = config.get("scope") or "full_generation"
    matrix_metric = config.get("matrix_metric") or "entropy"
    token_cap = config.get("token_cap")
    max_generation_tokens = config.get("max_generation_tokens")
    require_action_episode = bool(config.get("require_action_episode", scope in ACTION_SCOPES))
    panels = prepare_panels(config)

    summaries: dict[str, dict[str, Any]] = {}
    load_meta: dict[str, Any] = {}
    for panel in panels:
        summary, meta = build_panel_summary(
            panel,
            base_dir,
            record_format,
            scope,
            matrix_metric,
            token_cap,
            max_generation_tokens,
            require_action_episode,
        )
        summaries[panel["key"]] = summary
        load_meta[panel["key"]] = meta

    y_limit = max(summary["max_tokens"] for summary in summaries.values())
    matrix_arrays = [summary["mean_matrix"] for summary in summaries.values()]
    observed_matrix_max = nanmax_or_zero(matrix_arrays)
    matrix_scale = percentile_scale_from_config(config, matrix_arrays, "matrix")

    matrix_ticks = ticks_from_config(config, "matrix", matrix_scale)

    matrix_cmap_name = ((config.get("cmaps") or {}).get("matrix")) or "viridis"
    matrix_cmap = plt.get_cmap(matrix_cmap_name).copy()
    bad_color = "#f5f5f5" if scope == "action_masked" else "#eeeeee"
    matrix_cmap.set_bad(color=bad_color)

    width_ratios = [max(1, summaries[panel["key"]]["max_steps"]) for panel in panels]
    fig_width = max(18.0, sum(width_ratios) * 0.26 + 10.0)
    fig_height = min(30.0, max(8.0, y_limit * (0.045 if y_limit > 20 else 0.75) + 4.0))
    fig = plt.figure(figsize=(fig_width, fig_height), constrained_layout=True)
    grid = fig.add_gridspec(
        1,
        len(panels) + 1,
        width_ratios=width_ratios + [2.2],
    )

    axes = [fig.add_subplot(grid[0, col]) for col in range(len(panels))]
    matrix_cbar_ax = fig.add_subplot(grid[0, len(panels)])

    first_img: Any | None = None
    for col, panel in enumerate(panels):
        img = draw_panel(
            axes[col],
            panel["label"],
            summaries[panel["key"]],
            y_limit,
            matrix_cmap,
            matrix_scale,
            config.get("matrix_fmt") or (".2f" if matrix_metric == "confidence" else ".3f"),
            show_ylabel=(col == 0),
        )
        if first_img is None:
            first_img = img

    fig.suptitle(config.get("title") or "AgentDojo uncertainty heatmap", fontsize=14)

    if first_img is not None:
        cbar = fig.colorbar(first_img, cax=matrix_cbar_ax)
        cbar.set_ticks(matrix_ticks)
        cbar.set_ticklabels([f"{value:.3g}" for value in matrix_ticks])
        cbar.set_label(config.get("matrix_colorbar_label") or f"{matrix_metric} mean")

    output_dir = config.get("output_dir")
    if output_dir:
        output_png = Path(output_dir) / "heatmap.png"
    else:
        output_png = Path(config.get("output_png") or "analysis/agentdojo_uncertainty_heatmap.png")
    output_summary = Path(config.get("summary_json") or output_png.with_suffix(".summary.json"))
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=int(config.get("dpi") or 180))
    plt.close(fig)

    output = {
        "definition": {
            "record_format": record_format,
            "scope": scope,
            "matrix_metric": matrix_metric,
            "require_action_episode": require_action_episode,
            "heatmap_cell": "mean matrix_metric at token offset and step/turn index",
            "token_selection": (
                "all generated tokens when scope=full_generation; compact action-token offsets when scope=action_head; "
                "original generation offsets for turns with visible action tokens when scope=action_masked"
            ),
            "raw_episode_count": "number of selected episodes after filters and action-episode filtering",
        },
        "output_png": str(output_png),
        "load_meta": load_meta,
        "observed_maxima": {
            "matrix": observed_matrix_max,
        },
        "scales": {
            "matrix": list(matrix_scale),
        },
        "scale_percentiles": {
            "matrix": (config.get("scale_percentiles") or {}).get("matrix", config.get("scale_percentiles") or [2.0, 98.0]),
        },
        "ticks": {
            "matrix": matrix_ticks,
        },
        "cmaps": {
            "matrix": matrix_cmap_name,
        },
        "panels": {panel["key"]: serializable_summary(summaries[panel["key"]]) for panel in panels},
    }
    output_summary.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot AgentDojo episode/turn uncertainty heatmaps.")
    parser.add_argument("--config", type=Path, required=True, help="JSON config file.")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = plot_from_config(config)
    print(json.dumps({"output_png": output["output_png"], "summary_json": str(Path(output["output_png"]).with_suffix(".summary.json"))}, indent=2))


if __name__ == "__main__":
    main()
