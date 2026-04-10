import os
import re
import pandas as pd

# ---------------------------------------------------------------------------
# Field schema reference — documents which headers appear for each Type
# ---------------------------------------------------------------------------
TYPE_FIELDS: dict[str, list[str]] = {
    "common": [
        "Name",
        "Type",
        "Class",
        "Sample No.",
        "Owner",
        "Wavelength Range",
        "Origin",
        "Collection Date",
        "Description",
        "Measurement",
        "First Column",
        "Second Column",
        "X Units",
        "Y Units",
        "First X Value",
        "Last X Value",
        "Number of X Values",
        "Additional Information",
    ],
    # These types carry Subclass + Particle Size
    "rock": ["Subclass", "Particle Size"],
    "soil": ["Subclass", "Particle Size"],
    "manmade": ["Subclass", "Particle Size"],
    "water": ["Subclass", "Particle Size"],
    # Vegetation types carry Genus + Species instead
    "vegetation": ["Genus", "Species"],
    "non photosynthetic vegetation": ["Genus", "Species"],
}


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------

_RE_PERCENT = re.compile(r"percent(?:age)?", re.IGNORECASE)
_RE_MICRON = re.compile(r"micromet(?:er|ers)", re.IGNORECASE)
_RE_DATA = re.compile(r"^\s*[-+]?\d*\.?\d+\s+[-+]?\d*\.?\d+\s*$")


def _normalise_y_units(raw: str) -> str:
    """Collapse 'percent' / 'percentage' → 'Reflectance (percent)'."""
    if _RE_PERCENT.search(raw):
        return "Reflectance (percent)"
    return raw.strip()


def _normalise_x_units(raw: str) -> str:
    """Collapse 'micrometer' / 'micrometers' → 'Wavelength (micrometers)'."""
    if _RE_MICRON.search(raw):
        return "Wavelength (micrometers)"
    return raw.strip()


def _normalise_type(raw: str) -> str:
    """Lower-case and strip the Type field for consistent filtering."""
    return raw.strip().lower()


def _normalise_additional_info(raw: str) -> str | None:
    """Return None when the field is explicitly 'none' or empty."""
    stripped = raw.strip()
    if not stripped or stripped.lower() == "none":
        return None
    return stripped


# ---------------------------------------------------------------------------
# Single-file parser
# ---------------------------------------------------------------------------


def parse_ecostress_file(filepath: str) -> tuple[dict, list[float], list[float]]:
    """
    Parse one ECOSTRESS spectral library file.

    Handles all known surface-type header variants:
      • rock / soil / manmade / water  → Subclass + Particle Size
      • vegetation / non-photosynthetic vegetation → Genus + Species

    Parameters
    ----------
    filepath : str
        Path to the .txt ECOSTRESS file.

    Returns
    -------
    header : dict
        Normalised header metadata.
    wavelengths : list[float]
        Wavelength values in micrometers.
    reflectances : list[float]
        Reflectance values in percent.
    """
    header: dict[str, str | None] = {}
    wavelengths: list[float] = []
    reflectances: list[float] = []
    in_data = False

    with open(filepath, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue

            # ----------------------------------------------------------------
            # Data block
            # ----------------------------------------------------------------
            if in_data:
                parts = stripped.split()
                if len(parts) >= 2:
                    try:
                        wavelengths.append(float(parts[0]))
                        reflectances.append(float(parts[1]))
                    except ValueError:
                        pass
                continue

            # ----------------------------------------------------------------
            # Detect the first data row
            # ----------------------------------------------------------------
            if _RE_DATA.match(stripped):
                in_data = True
                parts = stripped.split()
                wavelengths.append(float(parts[0]))
                reflectances.append(float(parts[1]))
                continue

            # ----------------------------------------------------------------
            # Header key: value pairs
            # partition() splits only on the FIRST colon so values that
            # contain colons (URLs, catalogue numbers, coordinates) are safe.
            # ----------------------------------------------------------------
            if ":" in stripped:
                key, _, value = stripped.partition(":")
                key = key.strip()
                value = value.strip()

                # Per-field normalisation
                if key == "Y Units":
                    value = _normalise_y_units(value)
                elif key == "X Units":
                    value = _normalise_x_units(value)
                elif key == "Type":
                    value = _normalise_type(value)
                elif key == "Additional Information":
                    value = _normalise_additional_info(value)

                header[key] = value

    return header, wavelengths, reflectances


# ---------------------------------------------------------------------------
# Multi-file DataFrame builder
# ---------------------------------------------------------------------------


def build_ecostress_dataframe(
    filepaths: list[str],
    normalize_reflectance: bool = False,
) -> pd.DataFrame:
    """
    Ingest a list of ECOSTRESS spectral library files into a long-format
    DataFrame.  Each row is one (wavelength, reflectance) measurement;
    all header metadata is broadcast across every row from the same file.

    Header field coverage by surface type
    ──────────────────────────────────────
    Type                           Extra fields
    ─────────────────────────────  ──────────────────────────
    rock / soil / manmade / water  Subclass, Particle Size
    vegetation / non-photosyn. veg Genus, Species
    (fields absent for a given file appear as NaN)

    Parameters
    ----------
    filepaths : list[str]
        Paths to one or more ECOSTRESS .txt files.
    normalize_reflectance : bool, default False
        When True, divide percent reflectance values by 100 so the
        column contains fractions in [0, 1].

    Returns
    -------
    pd.DataFrame
        Core columns
        ────────────
        source_file      – basename of the originating file
        wavelength_um    – wavelength in micrometers, sorted ascending
        reflectance      – reflectance (percent or fraction, see above)
        reflectance_unit – canonical unit label

        Metadata columns (one per unique header key found across all files)
        ────────────────
        Name, Type, Class, Subclass*, Particle Size*, Genus*, Species*,
        Sample No., Owner, Wavelength Range, Origin, Collection Date,
        Description, Measurement, X Units, Y Units, First X Value,
        Last X Value, Number of X Values, Additional Information
        (* present only for the relevant surface types, NaN elsewhere)
    """
    records: list[dict] = []

    for filepath in filepaths:
        try:
            header, wavelengths, reflectances = parse_ecostress_file(filepath)
        except OSError as exc:
            print(f"Warning: could not open {filepath!r}: {exc}")
            continue

        if not wavelengths:
            print(f"Warning: no spectral data found in {filepath!r}")
            continue

        # Decide reflectance unit label
        y_units = header.get("Y Units", "")
        is_percent = bool(_RE_PERCENT.search(y_units))
        unit_label = (
            "Reflectance (fraction 0-1)" if (normalize_reflectance and is_percent) else y_units
        )

        base = os.path.basename(filepath)

        for wl, ref in zip(wavelengths, reflectances):
            if normalize_reflectance and is_percent:
                ref /= 100.0

            row: dict = {
                "source_file": base,
                "wavelength_um": wl,
                "reflectance": ref,
                "reflectance_unit": unit_label,
            }
            row.update(header)  # spread all header fields as extra columns
            records.append(row)

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)

    # Prefer leading columns in a logical order; push remaining header
    # columns (which vary by file) to the right
    preferred_cols = [
        "source_file",
        "wavelength_um",
        "reflectance",
        "reflectance_unit",
        "Name",
        "Type",
        "Class",
        "Subclass",
        "Particle Size",
        "Genus",
        "Species",
        "Sample No.",
        "Owner",
    ]
    ordered = [c for c in preferred_cols if c in df.columns]
    rest = [c for c in df.columns if c not in ordered]
    df = df[ordered + rest]

    # Sort: sample name → wavelength ascending
    sort_cols = (["Name"] if "Name" in df.columns else []) + ["wavelength_um"]
    df = df.sort_values(sort_cols).reset_index(drop=True)

    return df
