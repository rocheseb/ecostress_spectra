"""
WindowContrast
======================
Compute and aggregate spectral window reflectance contrasts.

Per-file results are computed lazily on first access and cached, so
repeated calls with the same (key, filter_by, windows, contrast_pairs)
skip the expensive spectral-data traversal entirely.
"""

from __future__ import annotations

import pandas as pd

from ._defaults import SPECTRAL_WINDOWS
from ._utils import (
    _build_subset,
    _clean_window_name,
    _meta_cols,
    _resolve_contrast_pairs,
    _window_mean,
)


def _contrast_col(win_a: str, win_b: str) -> str:
    """
    Column name fragment for the win_a − win_b contrast.

    Double-underscore separates the two window fragments so that names
    containing single underscores (e.g. ``CH_4``) remain unambiguous.

    >>> _contrast_col("CH$_4$", "CO$_2$")
    'CH_4__CO_2'
    """
    return f"{_clean_window_name(win_a)}__{_clean_window_name(win_b)}"


def _make_cache_key(
    key: str | list[str] | None,
    filter_by: dict | None,
    windows: dict,
    pairs: list[tuple[str, str]],
) -> tuple:
    """
    Build a stable, hashable cache key from call parameters.

    List values in *filter_by* are sorted before hashing so that
    ``{"Class": ["rock", "mineral"]}`` and
    ``{"Class": ["mineral", "rock"]}`` produce the same key.
    """
    key_norm: tuple = (
        tuple(sorted(key)) if isinstance(key, list) else (key,) if key is not None else ()
    )

    if filter_by:
        fb_norm = tuple(
            (k, tuple(sorted(v)) if isinstance(v, list) else v)
            for k, v in sorted(filter_by.items())
        )
    else:
        fb_norm = ()

    return (
        key_norm,
        fb_norm,
        tuple(sorted(windows.items())),  # values are (float, float) — hashable
        tuple(sorted(pairs)),
    )


def _ordered_per_file_cols(
    result: pd.DataFrame,
    pairs: list[tuple[str, str]],
    windows: dict,
) -> list[str]:
    """Canonical column order for the per-file DataFrame."""
    contrast = [_contrast_col(a, b) for a, b in pairs]
    win_mean = [f"{_clean_window_name(n)}_mean" for n in windows]
    meta = [c for c in result.columns if c not in ["source_file"] + contrast + win_mean]
    return ["source_file"] + contrast + win_mean + meta


def _ordered_aggregate_cols(
    result: pd.DataFrame,
    group_by: str | None,
    pairs: list[tuple[str, str]],
    window_mean_cols: list[str],
) -> list[str]:
    """Canonical column order for the aggregate DataFrame."""
    id_cols = ([group_by] if group_by else []) + ["n_files"]

    # interleave _mean / _std for each contrast pair
    contrast_stats = [
        stat
        for a, b in pairs
        for stat in (
            f"{_contrast_col(a, b)}_mean",
            f"{_contrast_col(a, b)}_std",
        )
    ]

    # per-file col is e.g. "CH_4_mean"; aggregate re-uses base "CH_4"
    window_stats = [
        stat
        for col in window_mean_cols
        for stat in (
            f"{col.removesuffix('_mean')}_mean",
            f"{col.removesuffix('_mean')}_std",
        )
    ]

    return id_cols + contrast_stats + window_stats


class WindowContrast:
    """
    Compute and aggregate spectral window reflectance contrasts.

    Parameters
    ----------
    df : pd.DataFrame
        Long-form reflectance DataFrame (same format as ``SpectralPlotter``).
    spectral_windows : dict, optional
        Default window definitions ``{name: (wl_min, wl_max)}`` in µm.
        Defaults to :data:`~spectral_plots.SPECTRAL_WINDOWS`.

    Examples
    --------
    Basic usage::

        a = WindowContrast(df)

        # per-file result — expensive on first call, cached thereafter
        pf = a.get_window_contrast(key="vegetation", aggregate=False)

        # aggregate subsets — both hit the same cache entry
        by_class    = a.get_window_contrast(key="vegetation", group_by="Class")
        by_subclass = a.get_window_contrast(key="vegetation", group_by="Subclass")

    Custom windows and explicit contrast pairs::

        my_windows = {"A": (1.2, 1.3), "B": (1.5, 1.6), "C": (1.63, 1.65)}
        a.get_window_contrast(
            key="granite",
            windows=my_windows,
            contrast_pairs=[("A", "B"), ("A", "C")],
        )

    Column layout (``aggregate=False``)::

        source_file | {A}__{B} … | {window}_mean … | <metadata>

    Column layout (``aggregate=True``)::

        [group_by] | n_files | {A}__{B}_mean | {A}__{B}_std … | {window}_mean | {window}_std …

    Window name fragments are sanitised by :func:`_clean_window_name`:
    ``"CH$_4$"`` → ``"CH_4"``, so a CH₄ − CO₂ contrast column is
    named ``"CH_4__CO_2"``.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        spectral_windows: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        self.df = df
        self.spectral_windows: dict[str, tuple[float, float]] = spectral_windows or SPECTRAL_WINDOWS
        self._cache: dict[tuple, pd.DataFrame] = {}

    # ── public API ─────────────────────────────────────────────────────────────

    def get_window_contrast(
        self,
        key: str | list[str] | None = None,
        filter_by: dict | None = None,
        group_by: str | None = None,
        contrast_pairs: list[tuple[str, str]] | None = None,
        aggregate: bool = True,
        windows: dict[str, tuple[float, float]] | None = None,
    ) -> pd.DataFrame:
        """
        Compute reflectance differences between spectral windows.

        Parameters
        ----------
        key : str or list of str, optional
            Substring(s) matched against ``source_file`` (union of matches).
        filter_by : dict, optional
            ``{column: value}`` pairs.  Value may be a scalar or a list.
        group_by : str, optional
            Column to group rows by.  Ignored when ``aggregate=False``.
        contrast_pairs : list of ``(window_a, window_b)`` tuples, optional
            Each pair produces one contrast column (window_a − window_b).
            Both names must be keys in *windows*.
            Defaults to **all** pairwise combinations of window keys::

                contrast_pairs=[("CH$_4$", "CO$_2$"), ("CH$_4$", "O$_2$")]

        aggregate : bool, default ``True``
            ``True``  — one row per group (or one row total if *group_by*
                        is ``None``), with mean ± std across files.
            ``False`` — one row per ``source_file``.
        windows : dict, optional
            Override instance ``spectral_windows`` for this call only.
        """
        if key is None and filter_by is None:
            raise ValueError("Supply at least one of: key, filter_by.")

        windows = windows or self.spectral_windows
        pairs = _resolve_contrast_pairs(windows, contrast_pairs)

        per_file = self._get_per_file(key, filter_by, windows, pairs)

        if not aggregate:
            return per_file.reset_index(drop=True)

        return self._compute_aggregate(per_file, group_by, pairs)

    def invalidate_cache(self) -> None:
        """Clear all cached per-file results."""
        self._cache.clear()

    # ── caching ────────────────────────────────────────────────────────────────

    def _get_per_file(
        self,
        key: str | list[str] | None,
        filter_by: dict | None,
        windows: dict,
        pairs: list[tuple[str, str]],
    ) -> pd.DataFrame:
        """Return cached per-file result, computing and storing on first call."""
        cache_key = _make_cache_key(key, filter_by, windows, pairs)
        if cache_key not in self._cache:
            subset = _build_subset(self.df, key, filter_by)
            self._cache[cache_key] = self._compute_per_file(subset, windows, pairs)
        # always return a copy so callers can't mutate the cache
        return self._cache[cache_key].copy()

    # ── per-file computation ───────────────────────────────────────────────────

    def _compute_per_file(
        self,
        subset: pd.DataFrame,
        windows: dict,
        pairs: list[tuple[str, str]],
    ) -> pd.DataFrame:
        """
        Build one row per source_file:
        contrast values, per-window means, and carried-forward metadata.
        """
        meta_columns = _meta_cols(subset)
        records: list[dict] = []

        for fname in sorted(subset["source_file"].unique()):
            grp = subset[subset["source_file"] == fname]

            win_means: dict[str, float] = {
                name: _window_mean(grp, wl_min, wl_max)
                for name, (wl_min, wl_max) in windows.items()
            }

            row: dict = {"source_file": fname}

            for win_a, win_b in pairs:
                row[_contrast_col(win_a, win_b)] = win_means[win_a] - win_means[win_b]

            for name, val in win_means.items():
                row[f"{_clean_window_name(name)}_mean"] = val

            # carry metadata from the first spectral row of this file
            first = grp[meta_columns].iloc[0].to_dict()
            first.pop("source_file", None)
            row.update(first)

            records.append(row)

        result = pd.DataFrame(records)
        return result[_ordered_per_file_cols(result, pairs, windows)].reset_index(drop=True)

    # ── aggregation ────────────────────────────────────────────────────────────

    def _compute_aggregate(
        self,
        per_file: pd.DataFrame,
        group_by: str | None,
        pairs: list[tuple[str, str]],
    ) -> pd.DataFrame:
        """
        Aggregate per-file DataFrame: mean ± std per group.

        Per-file window columns (e.g. ``CH_4_mean``) become cross-file
        ``CH_4_mean`` (mean across files) and ``CH_4_std`` in the output.
        """
        contrast_cols = [_contrast_col(a, b) for a, b in pairs]
        window_mean_cols = [c for c in per_file.columns if c.endswith("_mean")]

        if group_by:
            per_file = per_file.copy()
            per_file[group_by] = per_file[group_by].str.lower()
            groups: list = sorted(per_file[group_by].dropna().unique(), key=str.lower)
        else:
            groups = [None]

        records: list[dict] = []

        for group_val in groups:
            grp_df = (
                per_file[per_file[group_by] == group_val] if group_val is not None else per_file
            )

            row: dict = {}
            if group_by:
                row[group_by] = group_val
            row["n_files"] = len(grp_df)

            for col in contrast_cols:
                row[f"{col}_mean"] = grp_df[col].mean()
                row[f"{col}_std"] = grp_df[col].std()

            # per-file col "CH_4_mean" → aggregate cols "CH_4_mean", "CH_4_std"
            for col in window_mean_cols:
                base = col.removesuffix("_mean")
                row[f"{base}_mean"] = grp_df[col].mean()
                row[f"{base}_std"] = grp_df[col].std()

            records.append(row)

        result = pd.DataFrame(records)
        return result[
            _ordered_aggregate_cols(result, group_by, pairs, window_mean_cols)
        ].reset_index(drop=True)
