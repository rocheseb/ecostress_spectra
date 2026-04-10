"""Default spectral absorption windows (wavelength in micrometres)."""

SPECTRAL_WINDOWS: dict[str, tuple[float, float]] = {
    "O$_2$": (1.249, 1.287),
    "CO$_2$": (1.598, 1.618),
    "CH$_4$": (1.629, 1.654),
}
