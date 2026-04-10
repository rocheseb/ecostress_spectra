"""
Private helpers shared across the package, plus the one public
stand-alone utility (add_spectral_bands).
"""

from __future__ import annotations

import itertools
import math
import re
import string

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ._defaults import SPECTRAL_WINDOWS


_SPECTRAL_DATA_COLS: frozenset[str] = frozenset(
    {
        "wavelength_um",
        "reflectance",
        "reflectance_unit",
        "wavelength_bin",
        "First X Value",
        "Last X Value",
        "Number of X Values",
        "First Column",
        "Second Column",
        "X Units",
        "Y Units",
    }
)


# ── public stand-alone utility ────────────────────────────────────────────────


def add_spectral_bands(
    ax: plt.Axes | None = None,
    bands: dict[str, tuple[float, float]] | None = None,
    color: str = "grey",
    alpha: float = 0.15,
    label_bands: bool = True,
    label_y: float = 0.97,
) -> plt.Axes:
    """
    Overlay vertical shaded bands on a spectral plot.

    Parameters
    ----------
    ax : plt.Axes, optional
        Target axes; defaults to ``plt.gca()``.
    bands : dict, optional
        ``{name: (wl_min, wl_max)}`` in micrometres.
        Defaults to the module-level :data:`SPECTRAL_WINDOWS`.
    color, alpha :
        Appearance of the shaded regions.
    label_bands : bool
        Annotate each band with its name at the top.
    label_y : float
        Vertical position of labels in axes-fraction coordinates.
    """
    ax = ax or plt.gca()
    bands = bands or SPECTRAL_WINDOWS

    for name, (wl_min, wl_max) in bands.items():
        ax.axvspan(wl_min, wl_max, color=color, alpha=alpha, zorder=0)
        if label_bands:
            ax.text(
                (wl_min + wl_max) / 2,
                label_y,
                name,
                transform=ax.get_xaxis_transform(),  # x=data, y=axes coords
                ha="center",
                va="top",
                fontsize=7,
                color="dimgrey",
            )
    return ax


# ── filtering ─────────────────────────────────────────────────────────────────


def _apply_filter_by(subset: pd.DataFrame, filter_by: dict) -> pd.DataFrame:
    """
    Filter *subset* by ``{column: value}`` pairs.

    Value may be a scalar (exact, case-insensitive) or a list (``isin``).
    """
    for col, val in filter_by.items():
        if col not in subset.columns:
            raise KeyError(f"Column {col!r} not found in DataFrame.")
        if isinstance(val, list):
            subset = subset[subset[col].str.lower().isin([v.lower() for v in val])]
        else:
            subset = subset[subset[col].str.lower() == val.lower()]
    return subset


def _build_subset(
    df: pd.DataFrame,
    key: str | list[str] | None = None,
    filter_by: dict | None = None,
) -> pd.DataFrame:
    """
    Filter *df* by *key* (matched against ``source_file``) and/or *filter_by*.

    Raises :class:`ValueError` if the result is empty.
    """
    if key is None and filter_by is None:
        raise ValueError("Supply at least one of: key, filter_by.")

    subset = df

    if key is not None:
        if isinstance(key, str):
            key = [key]
        matched: set[str] = set()
        for k in key:
            matched |= set(
                subset[subset["source_file"].str.contains(k, case=False)]["source_file"].unique()
            )
        if not matched:
            raise ValueError(f"No source_file matched any of: {key!r}")
        subset = subset[subset["source_file"].isin(matched)]

    if filter_by:
        subset = _apply_filter_by(subset, filter_by)

    if subset.empty:
        raise ValueError(f"No rows survived filtering: key={key!r}, filter_by={filter_by!r}.")
    return subset


# ── window / contrast helpers ─────────────────────────────────────────────────


def _resolve_contrast_pairs(
    windows: dict,
    contrast_pairs: list[tuple[str, str]] | None,
) -> list[tuple[str, str]]:
    """
    Return window pairs to contrast.

    If *contrast_pairs* is ``None`` every unique pairwise combination of
    window keys is returned (``itertools.combinations`` order).
    """
    keys = list(windows.keys())
    if contrast_pairs is None:
        return list(itertools.combinations(keys, 2))

    for a, b in contrast_pairs:
        for name in (a, b):
            if name not in windows:
                raise KeyError(
                    f"Window {name!r} not found in supplied windows. " f"Available: {keys}"
                )
    return list(contrast_pairs)


def _window_mean_per_file(grp: pd.DataFrame, wl_min: float, wl_max: float) -> pd.Series:
    """Mean reflectance per ``source_file`` within ``[wl_min, wl_max]``."""
    mask = (grp["wavelength_um"] >= wl_min) & (grp["wavelength_um"] <= wl_max)
    in_window = grp[mask]
    if in_window.empty:
        return pd.Series(dtype=float)
    return in_window.groupby("source_file")["reflectance"].mean()


def _window_mean(grp: pd.DataFrame, wl_min: float, wl_max: float) -> float:
    """Scalar mean reflectance within ``[wl_min, wl_max]``."""
    mask = (grp["wavelength_um"] >= wl_min) & (grp["wavelength_um"] <= wl_max)
    vals = grp.loc[mask, "reflectance"]
    return float(vals.mean()) if not vals.empty else np.nan


# ── colour / legend / title helpers ──────────────────────────────────────────


def _choose_colours(n: int) -> list:
    """Return *n* visually distinct colour specs."""
    if n <= 10:
        return [f"C{i}" for i in range(n)]
    if n <= 20:
        return list(cm.tab20(np.linspace(0, 1, n)))
    return list(cm.turbo(np.linspace(0.05, 0.95, n)))


def _fit_outside_legend(
    ax: plt.Axes,
    n_entries: int,
    title: str | None = None,
    max_per_col: int = 25,
) -> None:
    """
    Place the legend to the right of *ax*, auto-expanding the figure
    so the axes panel is not squished.
    """
    ncol = max(1, math.ceil(n_entries / max_per_col))
    entries_per_col = math.ceil(n_entries / ncol)

    fig = ax.get_figure()
    cur_w, cur_h = fig.get_size_inches()
    needed_h = max(cur_h, entries_per_col * 0.22 + 0.8)
    needed_w = cur_w + (ncol - 1) * 2.2
    fig.set_size_inches(needed_w, needed_h)

    ax.legend(
        title=title or None,  # suppress empty-string title box
        fontsize=7,
        title_fontsize=8,
        bbox_to_anchor=(1.01, 1),
        loc="upper left",
        borderaxespad=0,
        ncol=ncol,
    )
    fig.tight_layout()


def _setup_axes_width(ax: plt.Axes, min_width: float = 12.0) -> None:
    """Ensure the figure is at least *min_width* inches wide."""
    fig = ax.get_figure()
    cur_w, cur_h = fig.get_size_inches()
    if cur_w < min_width:
        fig.set_size_inches(min_width, cur_h)


def _build_title(
    key: str | list[str] | None = None,
    filter_by: dict | None = None,
    group_by: str | None = None,
    n_files: int | None = None,
    prefix: str = "",
) -> str:
    """Join non-empty parts with em-dashes into a plot title."""
    parts: list[str] = []
    if prefix:
        parts.append(prefix)
    if key is not None:
        key_str = ", ".join(key) if isinstance(key, list) else key
        parts.append(f"key={key_str}")
    if filter_by:
        parts.append(" | ".join(f"{k}={v}" for k, v in filter_by.items()))
    if group_by:
        parts.append(f"grouped by {group_by}")
    if n_files is not None:
        parts.append(f"n={n_files} files")
    return "  —  ".join(parts)


# ── short-label mapping box ───────────────────────────────────────────────────


def _short_labels(n: int) -> list[str]:
    """Generate ``A, B, …, Z, AA, AB, …`` for *n* items."""
    letters = string.ascii_uppercase
    result: list[str] = []
    for i in range(n):
        result.append(letters[i] if i < 26 else letters[(i // 26) - 1] + letters[i % 26])
    return result


def _add_mapping_box(
    fig: plt.Figure,
    labels: list[str],
    files: list[str],
    n_cols: int = 2,
    position: str = "bottom",
    font_size: int = 7,
) -> None:
    """
    Add a monospaced label → filename mapping box, resizing the figure
    to make room above or below the axes.
    """
    entries = [f"{lbl}: {fname}" for lbl, fname in zip(labels, files)]
    n_rows = math.ceil(len(entries) / n_cols)

    lines = ["    ".join(entries[r * n_cols : (r + 1) * n_cols]) for r in range(n_rows)]
    mapping_text = "\n".join(lines)

    line_h_in = font_size * 1.6 / 72  # 1.6× line-spacing converted to inches
    text_h_in = n_rows * line_h_in + 0.3  # add a little padding

    fig_w, fig_h = fig.get_size_inches()
    new_fig_h = fig_h + text_h_in
    fig.set_size_inches(fig_w, new_fig_h)

    margin_frac = text_h_in / new_fig_h

    if position == "bottom":
        fig.subplots_adjust(bottom=margin_frac + 0.05)
        text_y, va = 0.005, "bottom"
    else:
        fig.subplots_adjust(top=1 - margin_frac - 0.02)
        text_y, va = 0.995, "top"

    fig.text(
        0.01,
        text_y,
        mapping_text,
        fontsize=font_size,
        fontfamily="monospace",
        va=va,
        ha="left",
        transform=fig.transFigure,
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="lightyellow",
            alpha=0.8,
            edgecolor="grey",
        ),
    )


# ── get_window_contrast helpers ──────────────────────────────────────────────────────────


def _clean_window_name(name: str) -> str:
    """
    Convert a window name to a safe column-name fragment.

    Runs of non-alphanumeric characters (LaTeX markup, spaces, etc.)
    are collapsed to a single underscore; leading/trailing underscores
    are stripped.

    Examples
    --------
    >>> _clean_window_name("CH$_4$")
    'CH_4'
    >>> _clean_window_name("O$_2$")
    'O_2'
    >>> _clean_window_name("near IR")
    'near_IR'
    """
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def _meta_cols(df: pd.DataFrame) -> list[str]:
    """
    Return column names that are not raw spectral data columns.

    These are the metadata columns (Name, Type, Class, Subclass, …)
    that should be carried forward into per-file summary DataFrames.
    """
    return [c for c in df.columns if c not in _SPECTRAL_DATA_COLS]
