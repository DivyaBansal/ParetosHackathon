"""
Estimate the token usage and USD cost for Claude Opus to *implement* a task,
as a companion to the developer-time estimate.

Two layers:
  1. Pricing (deterministic) -- ``cost_from_usage``. Given token counts, dollars
     is fixed arithmetic from the Opus 4.8 rates + prompt-caching multipliers in
     ``OPUS_PRICING``.
  2. Token volume (estimated) -- ``estimate_usage``. How many input/output tokens
     an agentic Opus coding run consumes, driven by the predicted developer-hours.
     The coefficients in ``TOKEN_VOLUME_MODEL`` are PRIORS; calibrate them on real
     runs by capturing ``response.usage`` (see ``calibrate_from_usage``).

Phase 1 is parametric -- no training data needed, because the Slack JSON has no
record of token usage. To upgrade to a trained token regressor later (Phase 2),
replace ``estimate_usage`` with a model ``.predict`` and keep ``cost_from_usage``
unchanged.
"""
from typing import Any, Dict, Iterable

from src.config import OPUS_PRICING, TOKEN_VOLUME_MODEL


def cost_from_usage(usage: Dict[str, float], pricing: Dict[str, Any] = OPUS_PRICING) -> float:
    """
    Exact USD cost for a set of token buckets. Deterministic -- this is the
    pricing layer and does not depend on any estimate.

    Args:
        usage: Token counts with any of the keys ``input_tokens`` (uncached,
            full price), ``cache_write_tokens`` (1.25x premium, one-time),
            ``cache_read_tokens`` (~0.1x), ``output_tokens``. Missing keys = 0.
        pricing: Rate table (defaults to Opus 4.8).

    Returns:
        Cost in USD.
    """
    inp = pricing["input_per_mtok"]
    out = pricing["output_per_mtok"]
    return (
        usage.get("input_tokens", 0.0)       * inp
        + usage.get("cache_write_tokens", 0.0) * inp * pricing["cache_write_multiplier"]
        + usage.get("cache_read_tokens", 0.0)  * inp * pricing["cache_read_multiplier"]
        + usage.get("output_tokens", 0.0)      * out
    ) / 1_000_000


def estimate_usage(
    predicted_hours: float,
    model: Dict[str, Any] = TOKEN_VOLUME_MODEL,
) -> Dict[str, float]:
    """
    Parametric token estimate for an agentic Opus run, driven by predicted
    developer-hours. This is the ESTIMATED layer -- swap it out for a trained
    token regressor (Phase 2) without touching ``cost_from_usage``.

    Output scales linearly with the work; input is the output scaled by the
    agentic loop ratio, then split into cached (cheap re-reads) and uncached
    (full-price) portions.

    Args:
        predicted_hours: Estimated developer-hours for the task (the driver;
            comes from the trained time model). Clamped to >= 0.
        model: Token-volume coefficients (defaults to ``TOKEN_VOLUME_MODEL``).

    Returns:
        Dict of token buckets: ``output_tokens``, ``input_tokens`` (uncached),
        ``cache_read_tokens``, ``cache_write_tokens``.
    """
    hours = max(0.0, float(predicted_hours))

    out_tok = model["output_tokens_per_hour"] * hours
    naive_in = out_tok * model["input_output_ratio"]

    hit = model["cache_hit_fraction"]
    uncached_in = naive_in * (1.0 - hit)
    return {
        "output_tokens": out_tok,
        "input_tokens": uncached_in,                 # full price
        "cache_read_tokens": naive_in * hit,         # ~0.1x price
        "cache_write_tokens": uncached_in * model["cache_write_fraction"],  # one-time premium
    }


def estimate_cost(
    predicted_hours: float,
    model: Dict[str, Any] = TOKEN_VOLUME_MODEL,
    pricing: Dict[str, Any] = OPUS_PRICING,
) -> Dict[str, float]:
    """
    Convenience wrapper: predicted hours -> token usage -> USD.

    Returns the usage buckets plus ``model`` (the priced model id), ``usd``
    (total cost), and ``total_input_tokens`` (all input buckets summed, for
    display alongside ``output_tokens``).
    """
    usage = estimate_usage(predicted_hours, model=model)
    total_input = (
        usage["input_tokens"] + usage["cache_read_tokens"] + usage["cache_write_tokens"]
    )
    return {
        **usage,
        "total_input_tokens": total_input,
        "usd": cost_from_usage(usage, pricing=pricing),
        "model": pricing["model"],
    }


def add_cost_columns(df, hours_col: str = "predicted_time", prefix: str = "est_"):
    """
    Attach per-task cost estimates to a predictions DataFrame in place.

    Adds ``<prefix>input_tokens`` (all input buckets summed),
    ``<prefix>output_tokens``, and ``<prefix>cost_usd``, each derived row-wise
    from ``hours_col``.

    Args:
        df: DataFrame with a predicted-hours column.
        hours_col: Name of the predicted-hours column (default ``predicted_time``).
        prefix: Column-name prefix for the added columns.

    Returns:
        The same DataFrame, mutated.
    """
    usage = df[hours_col].apply(estimate_usage)
    df[prefix + "input_tokens"] = usage.apply(
        lambda u: u["input_tokens"] + u["cache_read_tokens"] + u["cache_write_tokens"]
    )
    df[prefix + "output_tokens"] = usage.apply(lambda u: u["output_tokens"])
    df[prefix + "cost_usd"] = usage.apply(cost_from_usage)
    return df


def calibrate_from_usage(records: Iterable[Dict[str, float]]) -> Dict[str, float]:
    """
    Fit ``TOKEN_VOLUME_MODEL`` coefficients from real Opus runs (the Phase-1 ->
    Phase-2 bridge). Capture ``response.usage`` for a handful of representative
    tasks alongside the hours each took, then feed them here and paste the
    result into ``TOKEN_VOLUME_MODEL`` in src/config.py.

    Args:
        records: Iterable of dicts, each with ``hours`` plus the four
            ``response.usage`` fields: ``input_tokens``,
            ``cache_creation_input_tokens``, ``cache_read_input_tokens``,
            ``output_tokens``.

    Returns:
        Fitted coefficients (means across the records). Empty dict if no usable
        records (zero hours / zero output are skipped).
    """
    out_per_hour, io_ratios, hit_fracs, write_fracs = [], [], [], []
    for r in records:
        hours = float(r.get("hours", 0.0))
        out_tok = float(r.get("output_tokens", 0.0))
        if hours <= 0 or out_tok <= 0:
            continue
        uncached = float(r.get("input_tokens", 0.0))
        cache_write = float(r.get("cache_creation_input_tokens", 0.0))
        cache_read = float(r.get("cache_read_input_tokens", 0.0))
        total_in = uncached + cache_write + cache_read
        if total_in <= 0:
            continue

        out_per_hour.append(out_tok / hours)
        io_ratios.append(total_in / out_tok)
        hit_fracs.append(cache_read / total_in)
        # write fraction is relative to the uncached (full-price) portion
        if uncached + cache_write > 0:
            write_fracs.append(cache_write / (uncached + cache_write))

    if not out_per_hour:
        return {}

    def _mean(xs):
        return sum(xs) / len(xs)

    fitted = {
        "output_tokens_per_hour": _mean(out_per_hour),
        "input_output_ratio": _mean(io_ratios),
        "cache_hit_fraction": _mean(hit_fracs),
    }
    if write_fracs:
        fitted["cache_write_fraction"] = _mean(write_fracs)
    return fitted
