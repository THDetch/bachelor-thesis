"""Frozen geographic folds: rows per outer fold and role, and a Dataset over them.

The manifest (geo_folds/fold_manifest.csv, frozen 2026-12-20, reframed_paper_plan.md change
log) lists the 32,000 patches with their outer fold and, for every outer fold k, a role
(test / inner_val / train). Patches are read from the existing X/y_{train,val,test}.npy through
the manifest's source_split / source_row, so nothing is copied.

    import folds
    tr = folds.select(fold=2, role="train")        # dict of arrays, manifest order
    ds = folds.FoldDataset(2, "train")             # torch Dataset over those rows

FOLD_MANIFEST=<csv> points at another manifest (tests only); the checksum is then not checked.
"""

import csv
import functools
import hashlib
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MANIFEST = os.path.join(HERE, "geo_folds", "fold_manifest.csv")
MANIFEST_SHA256 = "8e03fdd3fc07dd2d707a81d5d942692a53eb6e8fafd2185221d6c28be36f2719"
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(HERE, "dataset_all_seasons_scenesplit"))
N_FOLDS = 5
ROLES = ("train", "inner_val", "test")
SOURCE_SPLITS = ("train", "val", "test")
SEASONS = ("spring", "summer", "fall", "winter")


def manifest_path():
    return os.environ.get("FOLD_MANIFEST", DEFAULT_MANIFEST)


@functools.lru_cache(maxsize=4)
def _load(path):
    with open(path, "rb") as f:
        raw = f.read()
    if os.path.abspath(path) == os.path.abspath(DEFAULT_MANIFEST):
        digest = hashlib.sha256(raw).hexdigest()
        if digest != MANIFEST_SHA256:
            raise RuntimeError(f"{path} changed since the freeze: sha256 {digest}, expected "
                               f"{MANIFEST_SHA256}. Folds are frozen; see the plan's change log.")
    rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
    out = {k: np.array([r[k] for r in rows]) for k in
           ("source_split", "scene", "season", "group")}
    out["source_row"] = np.array([int(r["source_row"]) for r in rows])
    out["patch"] = np.array([int(r["patch"]) for r in rows])
    out["fold"] = np.array([int(r["fold"]) for r in rows])
    out["role"] = np.stack([np.array([r[f"role_f{k}"] for r in rows]) for k in range(N_FOLDS)], 1)
    return out


def manifest():
    """All manifest columns as arrays, in manifest order (role: shape (n, N_FOLDS))."""
    return _load(manifest_path())


@functools.lru_cache(maxsize=4)
def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def manifest_sha256():
    """sha256 of the manifest file actually in use (equals MANIFEST_SHA256 for the frozen one)."""
    return _sha256(manifest_path())


def mask(fold, role):
    """Boolean mask over manifest rows for one outer fold and role."""
    if not 0 <= fold < N_FOLDS:
        raise ValueError(f"fold must be 0..{N_FOLDS - 1}, got {fold}")
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")
    return manifest()["role"][:, fold] == role


def select(fold, role):
    """Manifest columns for one outer fold and role, in manifest order, plus 'manifest_row'."""
    m = manifest()
    keep = mask(fold, role)
    out = {k: v[keep] for k, v in m.items() if k != "role"}
    out["manifest_row"] = np.flatnonzero(keep)
    return out


class FoldDataset:
    """(X, y) pairs of one outer fold and role, read from the three source memmaps.

    Same interface as myutils.NPYPairDataset (channel_select, y_select, return_index,
    x_shape, y_shape), so the training script can swap it in. return_index gives the
    position within this dataset, not the source row.
    """

    def __init__(self, fold, role, data_dir=None, channel_select=None, return_index=False,
                 y_select=None):
        import torch                                    # noqa: F401  (fail early if missing)
        self.fold, self.role = fold, role
        self.data_dir = data_dir or DATA_DIR
        self.channel_select = channel_select
        self.return_index = return_index
        self.y_select = None if y_select is None else list(y_select)
        sel = select(fold, role)
        self.rows = sel
        self.split_code = np.array([SOURCE_SPLITS.index(s) for s in sel["source_split"]])
        self.source_row = sel["source_row"]
        self.scenes = list(sel["scene"])
        self.seasons = list(sel["season"])
        self.groups = list(sel["group"])
        self._len = len(self.source_row)
        x0 = np.load(self._path("X", "train"), mmap_mode="r")
        y0 = np.load(self._path("y", "train"), mmap_mode="r")
        self.x_shape = (self._len,) + tuple(x0.shape[1:])
        self.y_shape = (self._len,) + tuple(y0.shape[1:-1]) + (
            y0.shape[-1] if self.y_select is None else len(self.y_select),)
        for code in np.unique(self.split_code):
            sp = SOURCE_SPLITS[code]
            n = len(np.load(self._path("X", sp), mmap_mode="r"))
            top = int(self.source_row[self.split_code == code].max())
            if top >= n:
                raise ValueError(f"manifest row {top} beyond {self._path('X', sp)} ({n} rows)")
        del x0, y0
        self._mm = None                                 # opened per DataLoader worker

    def _path(self, kind, split):
        return os.path.join(self.data_dir, f"{kind}_{split}.npy")

    def _open(self):
        if self._mm is None:
            self._mm = {sp: (np.load(self._path("X", sp), mmap_mode="r"),
                             np.load(self._path("y", sp), mmap_mode="r"))
                        for sp in SOURCE_SPLITS if os.path.isfile(self._path("X", sp))}

    def __len__(self):
        return self._len

    def arrays(self, idx):
        """Numpy (x, y) of dataset position idx, after channel / band selection."""
        self._open()
        X, Y = self._mm[SOURCE_SPLITS[self.split_code[idx]]]
        r = int(self.source_row[idx])
        x, y = X[r], Y[r]
        if self.channel_select is not None:
            x = x[..., self.channel_select:self.channel_select + 1]
        if self.y_select is not None:
            y = y[..., self.y_select]
        return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32)

    def __getitem__(self, idx):
        import torch
        x, y = self.arrays(idx)
        out = (torch.from_numpy(x), torch.from_numpy(y))
        return out + (idx,) if self.return_index else out


def fold_loaders(fold, batch_size, seed, channel_select=None, y_select=None, num_workers=16,
                 data_dir=None):
    """Train loader (role train, shuffled, drop_last, returns positions) and inner-validation
    loader for one outer fold. The train shuffle has its own generator seeded with `seed`, so
    two arms with the same seed see the same batch order whatever else draws random numbers."""
    import torch
    from torch.utils.data import DataLoader
    tr = FoldDataset(fold, "train", data_dir, channel_select, return_index=True,
                     y_select=y_select)
    va = FoldDataset(fold, "inner_val", data_dir, channel_select, return_index=False,
                     y_select=y_select)
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    common = dict(num_workers=num_workers, pin_memory=True,
                  persistent_workers=num_workers > 0)
    train_loader = DataLoader(tr, batch_size=batch_size, shuffle=True, drop_last=True,
                              generator=gen, **common)
    val_loader = DataLoader(va, batch_size=batch_size, shuffle=False, **common)
    return train_loader, val_loader


def summary():
    """Patches per fold and role, for a quick look."""
    lines = []
    for k in range(N_FOLDS):
        lines.append(f"outer {k}: " + ", ".join(f"{r} {int(mask(k, r).sum())}" for r in ROLES))
    return "\n".join(lines)


if __name__ == "__main__":
    print(manifest_path())
    print(summary())
