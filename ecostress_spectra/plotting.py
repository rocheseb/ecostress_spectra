"""
Core plotting class.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ._defaults import SPECTRAL_WINDOWS
from ._utils import (
    add_spectral_bands,
    _build_subset,
    _build_title,
    _choose_colours,
    _fit_outside_legend,
    _setup_axes_width,
    _short_labels,
    _add_mapping_box,
    _resolve_contrast_pairs,
    _window_mean,
    _window_mean_per_file,
)


class SpectralPlotter:
    """
    Spectral plotting toolkit bound to a long-form reflectance DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Long-form DataFrame with at minimum the columns::

            source_file, wavelength_um, reflectance, reflectance_unit

        Extra columns (e.g. ``Class``, ``Subclass``) can be used via
        *group_by* and *filter_by*.

    spectral_windows : dict, optional
        Default window definitions ``{name: (wl_min, wl_max)}`` in
        micrometres.  Defaults to the module-level
        :data:`~spectral_plots.SPECTRAL_WINDOWS`.

    Examples
    --------
    >>> p = SpectralPlotter(df)
    >>> ax = p.plot_spectrum(key="granite", aggregate=True, group_by="Class")
    >>> p.add_spectral_bands(ax)

    >>> p.plot_window_contrast(
    ...     filter_by={"Class": "rock"},
    ...     contrast_pairs=[("CH$_4$", "CO$_2$"), ("CH$_4$", "O$_2$")],
    ...     group_by="Subclass",
    ... )
    """

    def __init__(
        self,
        df: pd.DataFrame,
        spectral_windows: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        self.df = df
        self.spectral_windows: dict[str, tuple[float, float]] = spectral_windows or SPECTRAL_WINDOWS

    # ──────────────────────────────────────────────────────────────────────────
    # Spectral band overlay
    # ──────────────────────────────────────────────────────────────────────────

    def add_spectral_bands(
        self,
        ax: plt.Axes | None = None,
        bands: dict | None = None,
        color: str = "grey",
        alpha: float = 0.15,
        label_bands: bool = True,
        label_y: float = 0.97,
    ) -> plt.Axes:
        """
        Overlay shaded spectral windows on *ax*.

        Defaults to ``self.spectral_windows``; pass *bands* to override.
        """
        return add_spectral_bands(
            ax=ax,
            bands=bands or self.spectral_windows,
            color=color,
            alpha=alpha,
            label_bands=label_bands,
            label_y=label_y,
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Spectrum plots
    # ──────────────────────────────────────────────────────────────────────────

    def plot_spectrum(
        self,
        key: str | list[str] | None = None,
        filter_by: dict | None = None,
        group_by: str | None = None,
        ax: plt.Axes | None = None,
        aggregate: bool = True,
        show_std: bool = True,
        wavelength_bins: int = 500,
        legend_title: str | None = None,
        **line_kwargs,
    ) -> plt.Axes:
        """
        Plot reflectance vs wavelength.

        Parameters
        ----------
        key : str or list of str, optional
            Substring(s) matched against ``source_file`` (union of matches).
        filter_by : dict, optional
            ``{column: value}`` pairs applied after *key* filtering.
        group_by : str, optional
            Column used to colour-separate aggregated lines
            (ignored when ``aggregate=False``).
        ax : plt.Axes, optional
        aggregate : bool, default ``True``
            ``True``  — bin wavelengths, plot group mean ± 1 std.
            ``False`` — plot one raw line per ``source_file``.
        show_std : bool, default ``True``
            Shaded ± 1 std band (aggregate mode only).
        wavelength_bins : int, default 500
        **line_kwargs
            Forwarded to ``ax.plot()``.
        """
        if key is None and filter_by is None:
            raise ValueError("Supply at least one of: key, filter_by.")

        subset = _build_subset(self.df, key, filter_by)
        ax = ax or plt.gca()
        _setup_axes_width(ax)
        unit = subset["reflectance_unit"].iloc[0]

        if aggregate:
            return self._plot_aggregate(
                subset,
                key=key,
                filter_by=filter_by,
                group_by=group_by,
                ax=ax,
                unit=unit,
                show_std=show_std,
                wavelength_bins=wavelength_bins,
                legend_title=legend_title,
                **line_kwargs,
            )
        return self._plot_individual(
            subset,
            key=key,
            filter_by=filter_by,
            ax=ax,
            unit=unit,
            legend_title=legend_title,
            **line_kwargs,
        )

    # ── private spectrum helpers ──────────────────────────────────────────────

    def _plot_individual(
        self,
        subset: pd.DataFrame,
        key=None,
        filter_by=None,
        ax: plt.Axes = None,
        unit: str = "Reflectance",
        legend_title: str | None = None,
        **line_kwargs,
    ) -> plt.Axes:
        """One raw line per ``source_file``."""
        files = sorted(subset["source_file"].unique())

        for fname in files:
            grp = subset[subset["source_file"] == fname]
            ax.plot(  # no color kwarg — cycler advances
                grp["wavelength_um"],
                grp["reflectance"],
                label=fname,
                **line_kwargs,
            )

        ax.set_xlabel("Wavelength (μm)")
        ax.set_ylabel(unit)
        ax.set_title(_build_title(key=key, filter_by=filter_by, n_files=len(files)))
        ax.grid(True, alpha=0.3)
        _fit_outside_legend(
            ax, n_entries=len(files), title="source_file" if legend_title is None else legend_title
        )
        return ax

    def _plot_aggregate(
        self,
        subset: pd.DataFrame,
        key=None,
        filter_by=None,
        group_by: str | None = None,
        ax: plt.Axes = None,
        unit: str = "Reflectance",
        show_std: bool = True,
        wavelength_bins: int = 500,
        legend_title: str | None = None,
        **line_kwargs,
    ) -> plt.Axes:
        """Binned mean ± std, optionally split by *group_by*."""
        wl_min = subset["wavelength_um"].min()
        wl_max = subset["wavelength_um"].max()
        bins = np.linspace(wl_min, wl_max, wavelength_bins + 1)
        bin_centres = np.round((bins[:-1] + bins[1:]) / 2, 4)

        subset = subset.copy()
        subset["wavelength_bin"] = pd.cut(
            subset["wavelength_um"], bins=bins, labels=bin_centres
        ).astype(float)

        if group_by:
            subset[group_by] = subset[group_by].str.lower()
            groups: list = sorted(subset[group_by].dropna().unique(), key=str.lower)
        else:
            groups = [None]

        # ── no colours list; the cycler drives colour for all cases ──────────────
        for group_val in groups:
            grp = subset[subset[group_by] == group_val] if group_val is not None else subset
            n_grp_files = grp["source_file"].nunique()
            label = self._group_line_label(group_val, key, filter_by, n_grp_files)

            agg = (
                grp.groupby(["source_file", "wavelength_bin"])["reflectance"]
                .mean()
                .groupby("wavelength_bin")
                .agg(["mean", "std"])
                .sort_index()
            )

            # plot first — then read the colour matplotlib assigned
            (line,) = ax.plot(
                agg.index,
                agg["mean"],
                label=label,
                **line_kwargs,  # no color kwarg
            )

            if show_std:
                ax.fill_between(
                    agg.index,
                    agg["mean"] - agg["std"].fillna(0),
                    agg["mean"] + agg["std"].fillna(0),
                    alpha=0.2,
                    color=line.get_color(),  # paired to the line just drawn
                )

        ax.set_xlabel("Wavelength (μm)")
        ax.set_ylabel(unit)
        ax.set_title(
            _build_title(
                key=key,
                filter_by=filter_by,
                group_by=group_by,
                n_files=subset["source_file"].nunique(),
            )
        )
        ax.grid(True, alpha=0.3)
        _fit_outside_legend(
            ax, n_entries=len(groups), title=group_by if legend_title is None else legend_title
        )
        return ax

    @staticmethod
    def _group_line_label(
        group_val,
        key,
        filter_by,
        n_files: int,
    ) -> str:
        """Human-readable legend label for one group."""
        if group_val is not None:
            return f"{group_val} ({n_files})"
        parts: list[str] = []
        if key:
            parts.append(f"key={', '.join(key) if isinstance(key, list) else key}")
        if filter_by:
            parts.extend(f"{k}={v}" for k, v in filter_by.items())
        base = ", ".join(parts) if parts else "all"
        return f"{base} ({n_files})"

    # ──────────────────────────────────────────────────────────────────────────────
    # Window contrast  (public entry point)
    # ──────────────────────────────────────────────────────────────────────────────

    def plot_window_contrast(
        self,
        key: str | list[str] | None = None,
        filter_by: dict | None = None,
        group_by: str | None = None,
        contrast_pairs: list[tuple[str, str]] | None = None,
        ax: plt.Axes | None = None,
        windows: dict | None = None,
        aggregate: bool = True,
        mapping_cols: int = 2,
        mapping_position: str = "bottom",
    ) -> plt.Axes:
        """
        Bar chart of mean reflectance differences between spectral windows.

        Parameters
        ----------
        key, filter_by :
            Row selection — at least one required.
        group_by : str, optional
            Column to split into separate bar clusters.
            Only used when ``aggregate=True``.
        contrast_pairs : list of ``(window_a, window_b)`` tuples, optional
            Each pair produces one bar colour per cluster.
            Both names must be keys in *windows*.
            Defaults to all pairwise combinations of window keys.
        aggregate : bool, default ``True``
            ``True``  — one cluster per group, bars show mean ± std across files.
            ``False`` — one cluster per file, letter labels + mapping box.
        mapping_cols, mapping_position :
            Mapping box layout.  Only used when ``aggregate=False``.
        windows : dict, optional
            Defaults to ``self.spectral_windows``.
        """
        if key is None and filter_by is None:
            raise ValueError("Supply at least one of: key, filter_by.")

        windows = windows or self.spectral_windows
        pairs = _resolve_contrast_pairs(windows, contrast_pairs)
        subset = _build_subset(self.df, key, filter_by)
        ax = ax or plt.gca()
        _setup_axes_width(ax)

        if aggregate:
            return self._plot_contrast_aggregate(
                subset,
                key=key,
                filter_by=filter_by,
                group_by=group_by,
                pairs=pairs,
                windows=windows,
                ax=ax,
            )
        return self._plot_contrast_individual(
            subset,
            key=key,
            filter_by=filter_by,
            pairs=pairs,
            windows=windows,
            ax=ax,
            mapping_cols=mapping_cols,
            mapping_position=mapping_position,
        )

    # ── private contrast helpers ──────────────────────────────────────────────────

    def _plot_contrast_aggregate(
        self,
        subset: pd.DataFrame,
        key=None,
        filter_by=None,
        group_by: str | None = None,
        pairs: list[tuple[str, str]] = None,
        windows: dict = None,
        ax: plt.Axes = None,
    ) -> plt.Axes:
        """One bar cluster per group, mean ± inter-file std."""
        if group_by:
            subset = subset.copy()
            subset[group_by] = subset[group_by].str.lower()
            groups: list = sorted(subset[group_by].dropna().unique(), key=str.lower)
        else:
            groups = [None]

        n_groups = len(groups)
        n_pairs = len(pairs)
        means = np.full((n_groups, n_pairs), np.nan)
        stds = np.full((n_groups, n_pairs), np.nan)
        labels: list[str] = []

        for g_i, group_val in enumerate(groups):
            grp = subset[subset[group_by] == group_val] if group_val is not None else subset
            labels.append(
                self._group_bar_label(group_val, key, filter_by, grp["source_file"].nunique())
            )
            for p_i, (win_a, win_b) in enumerate(pairs):
                diff = (
                    _window_mean_per_file(grp, *windows[win_a])
                    - _window_mean_per_file(grp, *windows[win_b])
                ).dropna()
                means[g_i, p_i] = diff.mean()
                stds[g_i, p_i] = diff.std()

        x = np.arange(n_groups)
        self._draw_contrast_bars(ax, x, pairs, means, stds=stds)
        self._style_contrast_axes(
            ax,
            x,
            labels,
            xlabel=group_by or "",
            title=_build_title(
                key=key,
                filter_by=filter_by,
                group_by=group_by,
                n_files=subset["source_file"].nunique(),
                prefix="Window contrast",
            ),
        )
        _fit_outside_legend(ax, n_entries=n_pairs, title="Comparison")
        return ax

    def _plot_contrast_individual(
        self,
        subset: pd.DataFrame,
        key=None,
        filter_by=None,
        pairs: list[tuple[str, str]] = None,
        windows: dict = None,
        ax: plt.Axes = None,
        mapping_cols: int = 2,
        mapping_position: str = "bottom",
    ) -> plt.Axes:
        """One bar cluster per source_file, letter labels + mapping box."""
        sorted_files = sorted(subset["source_file"].unique())
        short = _short_labels(len(sorted_files))
        n_files = len(sorted_files)
        n_pairs = len(pairs)

        values = np.full((n_files, n_pairs), np.nan)
        for f_i, fname in enumerate(sorted_files):
            grp = subset[subset["source_file"] == fname]
            for p_i, (win_a, win_b) in enumerate(pairs):
                values[f_i, p_i] = _window_mean(grp, *windows[win_a]) - _window_mean(
                    grp, *windows[win_b]
                )

        x = np.arange(n_files)
        self._draw_contrast_bars(ax, x, pairs, values)  # no stds — no error bars
        self._style_contrast_axes(
            ax,
            x,
            short,
            xlabel=f"Sample  [{mapping_position} mapping]",
            title=_build_title(
                key=key,
                filter_by=filter_by,
                n_files=n_files,
                prefix="Window contrast (per file)",
            ),
            tick_fontsize=9,
            tick_rotation=0,
        )
        _fit_outside_legend(ax, n_entries=n_pairs, title="Comparison")

        _add_mapping_box(
            fig=ax.get_figure(),
            labels=short,
            files=sorted_files,
            n_cols=mapping_cols,
            position=mapping_position,
            font_size=7,
        )
        return ax

    @staticmethod
    def _draw_contrast_bars(
        ax: plt.Axes,
        x: np.ndarray,
        pairs: list[tuple[str, str]],
        values: np.ndarray,
        stds: np.ndarray | None = None,
    ) -> None:
        """
        Draw one bar per pair at each x position.

        Parameters
        ----------
        values : ndarray, shape ``(n_clusters, n_pairs)``
            Bar heights.
        stds : ndarray, shape ``(n_clusters, n_pairs)``, optional
            If supplied, error bars are drawn.  Omit for per-file plots.
        """
        n_pairs = len(pairs)
        bw = 0.8 / n_pairs
        offsets = (np.arange(n_pairs) - (n_pairs - 1) / 2) * bw
        colours = _choose_colours(n_pairs)

        for p_i, ((win_a, win_b), offset, colour) in enumerate(zip(pairs, offsets, colours)):
            bar_kw: dict = dict(label=f"{win_a} − {win_b}", color=colour)
            if stds is not None:
                bar_kw.update(yerr=stds[:, p_i], capsize=3, error_kw={"elinewidth": 0.8})
            ax.bar(x + offset, values[:, p_i], bw * 0.9, **bar_kw)

    @staticmethod
    def _group_bar_label(
        group_val,
        key,
        filter_by,
        n_files: int,
    ) -> str:
        """Tick label for one bar cluster."""
        if group_val is not None:
            return f"{group_val} (n={n_files})"
        parts: list[str] = []
        if key:
            parts.append(f"key={', '.join(key) if isinstance(key, list) else key}")
        if filter_by:
            parts.extend(f"{k}={v}" for k, v in filter_by.items())
        base = ", ".join(parts) if parts else "all"
        return f"{base} (n={n_files})"

    @staticmethod
    def _style_contrast_axes(
        ax: plt.Axes,
        x: np.ndarray,
        tick_labels: list[str],
        xlabel: str = "",
        title: str = "",
        tick_fontsize: int = 8,
        tick_rotation: int = 90,
    ) -> None:
        """Apply common styling to a contrast bar chart."""
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(
            tick_labels,
            rotation=tick_rotation,
            ha="right" if tick_rotation else "center",
            fontsize=tick_fontsize,
        )
        ax.set_ylabel("ΔReflectance (fraction 0–1)")
        ax.set_xlabel(xlabel)
        ax.grid(True, alpha=0.3, axis="y")
        ax.set_title(title)
