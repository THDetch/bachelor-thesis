"""Sentinel-2 band layout. Every band index in the pipeline is looked up here by name.

S2_BANDS=13 (default) is the original layout. S2_BANDS=10 drops the atmospheric bands
B1 (aerosol), B9 (water vapour) and B10 (cirrus). The prepared arrays always hold all 13
bands; the 10-band layout is a channel selection at load time, so patches, normalization
constants and probe patches are identical between the two.
"""

import os

ALL = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12")
ATMOSPHERIC = ("B1", "B9", "B10")
SURFACE = tuple(b for b in ALL if b not in ATMOSPHERIC)
NATIVE_10M = ("B2", "B3", "B4", "B8")
RGB = ("B4", "B3", "B2")

N_BANDS = int(os.environ.get("S2_BANDS", 13))
if N_BANDS not in (13, 10):
    raise ValueError(f"S2_BANDS must be 13 or 10, got {N_BANDS}")

LAYOUT = ALL if N_BANDS == 13 else SURFACE
# Position in LAYOUT -> channel index in the 13-band arrays on disk.
SRC = tuple(ALL.index(b) for b in LAYOUT)
RUN_SUFFIX = "" if N_BANDS == 13 else "_b10"


def indices(names, layout=LAYOUT):
    return [layout.index(n) for n in names]


def orig(i, layout=LAYOUT):
    """0-based index in the 13-band arrays of channel i in `layout`."""
    return ALL.index(layout[i])


def select(y):
    """Channels-last array or tensor in the 13-band layout -> LAYOUT."""
    return y if N_BANDS == 13 else y[..., list(SRC)]


def describe():
    return "\n".join([
        f"[BANDS] layout ({N_BANDS}): {', '.join(LAYOUT)}",
        f"[BANDS] source channels on disk: {list(SRC)}",
        f"[BANDS] RGB {RGB} -> {indices(RGB)}",
        f"[BANDS] native 10 m {NATIVE_10M} -> {indices(NATIVE_10M)}",
        f"[BANDS] surface {len(SURFACE)} -> {indices(SURFACE)}",
        f"[BANDS] NDVI/NDWI B3, B4, B8 -> {indices(('B3', 'B4', 'B8'))}",
    ])
