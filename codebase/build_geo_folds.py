"""Geographic groups and five outer folds (reframed_paper_plan.md, section 3).

Metadata only. Grouping and fold assignment use GeoTIFF headers (CRS, bounds) and the scene and
season of each selected patch. No pixel values and no model scores enter the assignment; land
cover is reported afterwards, never optimised.

Steps
  1. Read the header of every SEN12MS S1 patch under SEN12MS_DIR (all ~180,662, not only the
     32,000 selected), so groups describe places, not our sample.
  2. For every pair of scenes that could lie within NEAR_KM of each other, reproject the patch
     corners of both scenes into the CRS of the first and intersect the patch squares exactly.
     Two patches overlap when their shared area is thicker than TOL_M (shared area / its longest
     extent; default 10 m = one pixel). Two scenes are linked when any of their patches overlap.
  3. Linked scenes are joined into geographic groups (connected components: A~B and B~C put
     A, B, C in one group).
  4. Whole groups go to N_FOLDS folds, balancing the selected patches per season: greedy
     (largest group first) and then single moves / pairwise swaps while they reduce the
     imbalance. SEED only breaks ties in the order.
  5. Per outer fold, whole groups from the other folds (about INNER_FRAC of the training
     patches, per season) become the inner validation set; same procedure.
  6. Assertions, composition (seasons; IGBP land cover if the *_lc tiles exist; S2 NDVI/NDWI
     proxy if the arrays exist; reported only) and nearby non-overlapping scene pairs.

Files written to OUT_DIR (default codebase/geo_folds/):
  patch_footprints.csv.gz  every S1 patch: scene, season, patch, EPSG, bounds; selected flag
  patch_overlaps.csv.gz    every overlapping patch pair (different scenes): area, fraction,
                           thickness
  scene_pairs.csv          every scene pair within NEAR_KM: linked, patch pairs, max overlap,
                           thickness, minimum distance, folds
  groups.csv               scene -> group, fold, patch counts, role per outer fold
  fold_manifest.csv        the selected patches: scene, group, fold, role per outer fold
                           (test / inner_val / train), source split and row in DATA_DIR arrays
  fold_composition.csv     per outer fold and role: patches, scenes, groups, seasons, land cover
  nearby_pairs.csv         scene pairs in different outer folds within NEAR_KM
  assertions.json          every check, passed or not, with the numbers behind it
  summary.json             parameters, dataset-wide overlap statistics, balance, distances
plus the readable report reports/build_geo_folds.txt.

Run on the remote, where the raw GeoTIFFs are:
    python build_geo_folds.py
    NUM_WORKERS=16 python build_geo_folds.py
    RESCAN=1 python build_geo_folds.py     # re-read headers instead of the cached footprints
    PROXY=0 python build_geo_folds.py      # skip the S2 proxy (it reads all ~109 GB of y_*.npy)
Smoke test on synthetic data: python test_build_geo_folds.py
"""

import csv
import glob
import gzip
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEN12MS_DIR = os.environ.get("SEN12MS_DIR", "/home/dll1801/mdpi_manuscript/datasets/SEN12MS")
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(HERE, "dataset_all_seasons_scenesplit"))
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(HERE, "geo_folds"))
SEED = int(os.environ.get("SEED", 20261220))
TOL_M = float(os.environ.get("TOL_M", 10.0))
NEAR_KM = float(os.environ.get("NEAR_KM", 50.0))
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", 8))
RESCAN = os.environ.get("RESCAN") == "1"
PROXY_ON = os.environ.get("PROXY", "1") == "1"
N_FOLDS = 5
INNER_FRAC = 0.10
SEASONS = ("spring", "summer", "fall", "winter")
OLD_SPLITS = ("train", "val", "test")
ROLES = ("test", "inner_val", "train")
EARTH_R = 6371008.8
NAME_RE = re.compile(r"(ROIs\d+)_(spring|summer|fall|winter)_s1_(\d+)_p(\d+)\.tif$")
PROXY = ("water", "dense_veg", "sparse_veg", "bare_urban")
FP_COLS = ("scene", "season", "patch", "epsg", "left", "bottom", "right", "top",
           "width_px", "height_px", "file")

try:
    from tqdm import tqdm
except ImportError:                                    # pragma: no cover
    def tqdm(x, **_):
        return x


# ----------------------------------------------------------------------------- 1. headers

def list_s1():
    dirs = sorted(glob.glob(os.path.join(SEN12MS_DIR, "ROIs*_*_s1")))
    if not dirs:
        raise SystemExit(f"no ROIs*_<season>_s1 folders under {SEN12MS_DIR}")
    paths, skipped = [], 0
    for d in dirs:
        for root, _, files in os.walk(d):
            for fn in files:
                if not fn.lower().endswith(".tif"):
                    continue
                if NAME_RE.match(fn):
                    paths.append(os.path.join(root, fn))
                else:
                    skipped += 1
    paths.sort(key=os.path.basename)
    return paths, skipped


def key_of(path):
    roi, season, sid, pid = NAME_RE.match(os.path.basename(path)).groups()
    return f"{roi}_{season}_{sid}", season, int(pid)


def read_header(path):
    import rasterio
    with rasterio.open(path) as src:
        epsg = src.crs.to_epsg() if src.crs else None
        if epsg is None:
            raise ValueError(f"no EPSG code for the CRS of {path}")
        b = src.bounds
        return epsg, b.left, b.bottom, b.right, b.top, src.width, src.height


def scan():
    """All S1 patch headers, from the cache when it matches the folder listing."""
    paths, skipped = list_s1()
    keys = [key_of(p) for p in paths]
    cache = os.path.join(OUT_DIR, "patch_footprints.csv.gz")
    if os.path.isfile(cache) and not RESCAN:
        with gzip.open(cache, "rt", newline="") as f:
            rows = list(csv.DictReader(f))
        if sorted((r["scene"], int(r["patch"])) for r in rows) == sorted((k[0], k[2]) for k in keys):
            print(f"  headers: {len(rows)} from cache {cache}")
            return [{c: r[c] for c in FP_COLS} for r in rows], skipped, True
        print("  cache does not match the folder listing: re-reading headers")
    with ProcessPoolExecutor(NUM_WORKERS) as ex:
        hdr = list(tqdm(ex.map(read_header, paths, chunksize=256), total=len(paths),
                        desc="headers"))
    rows = []
    for p, (scene, season, pid), h in zip(paths, keys, hdr):
        rows.append(dict(zip(FP_COLS, (scene, season, pid) + h
                             + (os.path.relpath(p, SEN12MS_DIR).replace(os.sep, "/"),))))
    return rows, skipped, False


# ----------------------------------------------------------------------------- 2. geometry

def lonlat_unit(epsg, xs, ys):
    from rasterio.warp import transform
    lon, lat = transform(f"EPSG:{epsg}", "EPSG:4326", list(xs), list(ys))
    lon, lat = np.radians(lon), np.radians(lat)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def corners_xy(bounds):
    """(n, 4, 2) corners, counter-clockwise: (l,b) (r,b) (r,t) (l,t)."""
    l, b, r, t = bounds.T
    return np.stack([np.stack([l, r, r, l], 1), np.stack([b, b, t, t], 1)], -1)


def _cross(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _hit(s, p, a, b):
    d1, d2 = _cross(a, b, s), _cross(a, b, p)
    u = d1 / (d1 - d2)
    return (s[0] + u * (p[0] - s[0]), s[1] + u * (p[1] - s[1]))


def clip(subject, clipper):
    """Sutherland-Hodgman: subject polygon clipped by a convex counter-clockwise polygon."""
    out = [tuple(p) for p in subject]
    for i in range(len(clipper)):
        a, b = clipper[i], clipper[(i + 1) % len(clipper)]
        inp, out = out, []
        if not inp:
            break
        s = inp[-1]
        for p in inp:
            p_in, s_in = _cross(a, b, p) >= 0, _cross(a, b, s) >= 0
            if p_in:
                if not s_in:
                    out.append(_hit(s, p, a, b))
                out.append(p)
            elif s_in:
                out.append(_hit(s, p, a, b))
            s = p
    return out


def poly_area(poly):
    if len(poly) < 3:
        return 0.0
    x = np.array([p[0] for p in poly])
    y = np.array([p[1] for p in poly])
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def intersection(pa, pb):
    """Shared area (m^2) and thickness (area / longest extent, m) of two patch quadrilaterals."""
    o = pa[0]
    poly = clip(pb - o, pa - o)
    area = poly_area(poly)
    if area <= 0:
        return 0.0, 0.0
    q = np.array(poly)
    ext = max(np.ptp(q[:, 0]), np.ptp(q[:, 1]))
    return area, area / ext


class Geometry:
    def __init__(self, fp):
        self.fp = fp
        self.scenes = sorted({r["scene"] for r in fp})
        self.sid = {s: i for i, s in enumerate(self.scenes)}
        self.season = {r["scene"]: r["season"] for r in fp}
        self.scene_idx = np.array([self.sid[r["scene"]] for r in fp])
        self.epsg = np.array([int(r["epsg"]) for r in fp])
        self.bounds = np.array([[float(r[c]) for c in ("left", "bottom", "right", "top")]
                                for r in fp])
        self.members = [np.flatnonzero(self.scene_idx == i) for i in range(len(self.scenes))]
        self.ref_epsg = [Counter(self.epsg[m]).most_common(1)[0][0] for m in self.members]
        self.mixed_crs = [s for s, m in zip(self.scenes, self.members)
                          if len(set(self.epsg[m])) > 1]
        self._cache = {}

    def corners(self, si, ref):
        """Patch corners of scene si in EPSG ref."""
        key = (si, ref)
        if key not in self._cache:
            from rasterio.warp import transform
            m = self.members[si]
            c = corners_xy(self.bounds[m]).copy()
            for e in set(self.epsg[m]) - {ref}:
                k = self.epsg[m] == e
                xs, ys = transform(f"EPSG:{e}", f"EPSG:{ref}",
                                   c[k, :, 0].ravel().tolist(), c[k, :, 1].ravel().tolist())
                c[k] = np.stack([np.reshape(xs, (-1, 4)), np.reshape(ys, (-1, 4))], -1)
            self._cache[key] = c
            if len(self._cache) > 64:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[key]

    def candidate_pairs(self):
        """Scene pairs whose enclosing caps on the globe are within NEAR_KM."""
        cen, rad = [], []
        for si, m in enumerate(self.members):
            c = corners_xy(self.bounds[m])
            v = np.concatenate([lonlat_unit(e, c[self.epsg[m] == e, :, 0].ravel(),
                                            c[self.epsg[m] == e, :, 1].ravel())
                                for e in sorted(set(self.epsg[m]))])
            mu = v.mean(0)
            mu /= np.linalg.norm(mu)
            cen.append(mu)
            rad.append(float(np.arccos(np.clip(v @ mu, -1, 1)).max()))
        cen, rad = np.array(cen), np.array(rad)
        ang = np.arccos(np.clip(cen @ cen.T, -1, 1))
        limit = rad[:, None] + rad[None, :] + NEAR_KM * 1000 / EARTH_R
        a, b = np.nonzero(np.triu(ang <= limit, 1))
        return list(zip(a.tolist(), b.tolist()))

    def compare(self, a, b):
        """Patch-level comparison of scenes a and b in the CRS of a."""
        ref = self.ref_epsg[a]
        pa, pb = self.corners(a, ref), self.corners(b, ref)
        lo_a, hi_a = pa.min(1), pa.max(1)
        lo_b, hi_b = pb.min(1), pb.max(1)
        ix = np.minimum(hi_a[:, None, 0], hi_b[None, :, 0]) - np.maximum(lo_a[:, None, 0],
                                                                           lo_b[None, :, 0])
        iy = np.minimum(hi_a[:, None, 1], hi_b[None, :, 1]) - np.maximum(lo_a[:, None, 1],
                                                                           lo_b[None, :, 1])
        # Distance between bounding boxes: exact for same-CRS squares, a slight under-estimate
        # for reprojected ones (their boxes are a little larger than the squares).
        dist = float(np.hypot(np.clip(-ix, 0, None), np.clip(-iy, 0, None)).min())
        overlaps, max_thick = [], 0.0
        for i, j in zip(*np.nonzero((ix > 0) & (iy > 0))):
            area, thick = intersection(pa[i], pb[j])
            if area <= 0:
                continue
            max_thick = max(max_thick, thick)
            frac = area / min(poly_area(pa[i]), poly_area(pb[j]))
            if thick > TOL_M:
                overlaps.append((int(self.members[a][i]), int(self.members[b][j]),
                                 area, frac, thick))
        if max_thick > 0:
            dist = 0.0
        return overlaps, max_thick, dist


# ----------------------------------------------------------------------------- 3. groups

def connected_groups(n, edges):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    comp = defaultdict(list)
    for i in range(n):
        comp[find(i)].append(i)
    return sorted(comp.values(), key=lambda m: min(m))


# ----------------------------------------------------------------------------- 4./5. balance

def _tiebreak(*parts):
    return hashlib.sha256("|".join(map(str, (SEED,) + parts)).encode()).hexdigest()


def _row_cost(row, target):
    return float((((row - target) / np.maximum(target, 1.0)) ** 2).sum())


def assign_folds(W, names):
    """Whole groups (rows of W: selected patches per season) to N_FOLDS folds."""
    G = len(W)
    T = W.sum(0) / N_FOLDS
    L = np.zeros((N_FOLDS, W.shape[1]))
    fold = np.full(G, -1)
    order = sorted(range(G), key=lambda g: (-W[g].sum(), _tiebreak("fold", names[g])))
    for g in order:
        if W[g].sum() == 0:
            continue
        gain = [_row_cost(L[f] + W[g], T) - _row_cost(L[f], T) for f in range(N_FOLDS)]
        f = int(np.argmin(gain))
        fold[g] = f
        L[f] += W[g]
    active = [g for g in order if fold[g] >= 0]
    for _ in range(10000):
        best, move = -1e-12, None
        for g in active:
            f = fold[g]
            for f2 in range(N_FOLDS):
                if f2 == f:
                    continue
                d = (_row_cost(L[f] - W[g], T) + _row_cost(L[f2] + W[g], T)
                     - _row_cost(L[f], T) - _row_cost(L[f2], T))
                if d < best:
                    best, move = d, ("move", g, f2)
        for x, g in enumerate(active):
            for h in active[x + 1:]:
                f, f2 = fold[g], fold[h]
                if f == f2:
                    continue
                dw = W[h] - W[g]
                d = (_row_cost(L[f] + dw, T) + _row_cost(L[f2] - dw, T)
                     - _row_cost(L[f], T) - _row_cost(L[f2], T))
                if d < best:
                    best, move = d, ("swap", g, h)
        if move is None:
            break
        if move[0] == "move":
            _, g, f2 = move
            L[fold[g]] -= W[g]
            L[f2] += W[g]
            fold[g] = f2
        else:
            _, g, h = move
            f, f2 = fold[g], fold[h]
            L[f] += W[h] - W[g]
            L[f2] += W[g] - W[h]
            fold[g], fold[h] = f2, f
    return fold, L, T


def select_inner(W, pool, names, k):
    """Whole groups from pool (group indices) holding about INNER_FRAC of its patches per season."""
    t = INNER_FRAC * W[pool].sum(0)
    inside = set()
    s = np.zeros(W.shape[1])
    for g in sorted(pool, key=lambda g: _tiebreak("inner", k, names[g])):
        if _row_cost(s + W[g], t) < _row_cost(s, t):
            inside.add(g)
            s += W[g]
    for _ in range(10000):
        base, best, move = _row_cost(s, t), -1e-12, None
        for g in pool:
            d = _row_cost(s - W[g] if g in inside else s + W[g], t) - base
            if d < best:
                best, move = d, (g,)
        for g in sorted(inside):
            for h in pool:
                if h in inside:
                    continue
                d = _row_cost(s - W[g] + W[h], t) - base
                if d < best:
                    best, move = d, (g, h)
        if move is None:
            break
        for g in move:
            if g in inside:
                inside.remove(g)
                s -= W[g]
            else:
                inside.add(g)
                s += W[g]
    return inside, s, t


# ----------------------------------------------------------------------------- 6. composition

def igbp_fractions(sel_rows):
    """Per selected patch: fraction of each simplified IGBP class, or None if tiles are missing."""
    from split_composition import IGBP_SIMPLE
    names = sorted(set(IGBP_SIMPLE.values())) + ["other"]
    paths = []
    for r in sel_rows:
        roi, season, sid = r["scene"].rsplit("_", 2)
        p = os.path.join(SEN12MS_DIR, f"{roi}_{season}_lc", f"lc_{sid}",
                         f"{roi}_{season}_lc_{sid}_p{r['patch']}.tif")
        if not os.path.isfile(p):
            return None, names, p
        paths.append(p)
    with ProcessPoolExecutor(NUM_WORKERS) as ex:
        hist = list(tqdm(ex.map(_igbp_one, paths, chunksize=256), total=len(paths), desc="igbp"))
    out = np.zeros((len(paths), len(names)))
    for i, h in enumerate(hist):
        tot = sum(h.values())
        for v, c in h.items():
            out[i, names.index(IGBP_SIMPLE.get(v, "other"))] += c / tot
    return out, names, None


def _igbp_one(path):
    import rasterio
    with rasterio.open(path) as src:
        v, c = np.unique(src.read(1), return_counts=True)
    return {int(a): int(b) for a, b in zip(v, c)}


def proxy_fractions(sel_rows):
    """S2 NDVI/NDWI land-cover proxy per selected patch (split_composition.py definition)."""
    sys.path.insert(0, HERE)
    import bands
    files = [os.path.join(DATA_DIR, f"y_{sp}.npy") for sp in OLD_SPLITS]
    clip_file = os.path.join(DATA_DIR, "S2_clip.json")
    if not PROXY_ON or not all(os.path.isfile(f) for f in files + [clip_file]):
        return None
    with open(clip_file) as f:
        clip_dn = {int(k): tuple(v) for k, v in json.load(f).items()}
    idx = {b: bands.ALL.index(b) for b in ("B3", "B4", "B8")}
    per = {}
    for sp in OLD_SPLITS:
        y = np.load(os.path.join(DATA_DIR, f"y_{sp}.npy"), mmap_mode="r")
        out = np.empty((len(y), len(PROXY)))
        for s in tqdm(range(0, len(y), 256), desc=f"proxy {sp}"):
            blk = y[s:s + 256]
            dn = {}
            for b, i in idx.items():
                lo, hi = clip_dn[i + 1]
                dn[b] = lo + (np.asarray(blk[..., i], dtype=np.float32) + 1.0) * 0.5 * (hi - lo)
            ndvi = (dn["B8"] - dn["B4"]) / np.maximum(dn["B8"] + dn["B4"], 1e-6)
            ndwi = (dn["B3"] - dn["B8"]) / np.maximum(dn["B3"] + dn["B8"], 1e-6)
            water = ndwi > 0
            masks = (water, ~water & (ndvi > 0.5), ~water & (ndvi > 0.2) & (ndvi <= 0.5),
                     ~water & (ndvi <= 0.2))
            for k, m in enumerate(masks):
                out[s:s + len(blk), k] = m.mean((1, 2))
        per[sp] = out
    return np.array([per[r["source_split"]][r["source_row"]] for r in sel_rows])


# ----------------------------------------------------------------------------- output helpers

def write_csv(name, header, rows, gz=False):
    path = os.path.join(OUT_DIR, name)
    opener = (lambda: gzip.open(path, "wt", newline="")) if gz else \
        (lambda: open(path, "w", newline="", encoding="utf-8"))
    with opener() as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return path


def write_json(name, obj):
    with open(os.path.join(OUT_DIR, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def season_pair(a, b):
    return "-".join(sorted((a, b), key=SEASONS.index))


# ----------------------------------------------------------------------------- main

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"SEN12MS_DIR {SEN12MS_DIR}\nDATA_DIR    {DATA_DIR}\nOUT_DIR     {OUT_DIR}")
    print(f"SEED {SEED}, TOL_M {TOL_M:g} m, NEAR_KM {NEAR_KM:g}, folds {N_FOLDS}, "
          f"inner {INNER_FRAC:.0%}\n")
    checks = []

    def check(name, ok, **detail):
        checks.append({"name": name, "passed": bool(ok), **detail})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}"
              + (f"  {json.dumps(detail)}" if detail else ""))

    # 1. headers ---------------------------------------------------------------------------
    print("=== 1. patch headers ===")
    fp, skipped, cached = scan()
    geo = Geometry(fp)
    per_season = Counter(r["season"] for r in fp)
    print(f"  {len(fp)} S1 patches in {len(geo.scenes)} scenes; per season {dict(per_season)}; "
          f"tif files with other names skipped: {skipped}")
    sizes = Counter((int(r["width_px"]), int(r["height_px"])) for r in fp)
    print(f"  patch sizes (px): {dict(sizes)}; EPSG codes: {len(set(geo.epsg.tolist()))}; "
          f"scenes with patches in more than one CRS: {len(geo.mixed_crs)}")

    # selected patches ----------------------------------------------------------------------
    fp_index = {(r["scene"], int(r["patch"])): i for i, r in enumerate(fp)}
    sel = []
    for sp in OLD_SPLITS:
        with open(os.path.join(DATA_DIR, f"{sp}_pairs.csv"), newline="") as f:
            for row, r in enumerate(csv.DictReader(f)):
                scene = f"{r['roi_group']}_{r['season']}_{r['roi_id']}"
                sel.append({"scene": scene, "season": r["season"], "patch": int(r["patch_id"]),
                            "source_split": sp, "source_row": row,
                            "fp": fp_index.get((scene, int(r["patch_id"])))})
    missing = [s for s in sel if s["fp"] is None]
    check("every selected patch has a raw header", not missing, selected=len(sel),
          missing=len(missing), example=(missing[0]["scene"], missing[0]["patch"]) if missing
          else None)
    if missing:
        raise SystemExit("selected patches missing from SEN12MS_DIR; cannot build folds")
    dup = len(sel) - len({s["fp"] for s in sel})
    check("selected patches are unique", dup == 0, duplicates=dup)
    is_sel = np.zeros(len(fp), bool)
    is_sel[[s["fp"] for s in sel]] = True
    old_split = {s["scene"]: s["source_split"] for s in sel}

    # 2. overlap ----------------------------------------------------------------------------
    print("\n=== 2. footprint overlap (all patches) ===")
    cand = geo.candidate_pairs()
    print(f"  scene pairs within {NEAR_KM:g} km (enclosing caps): {len(cand)}")
    pairs, patch_ov = [], []
    for a, b in tqdm(cand, desc="scene pairs"):
        ov, thick, dist = geo.compare(a, b)
        if dist > NEAR_KM * 1000:
            continue
        patch_ov.extend(ov)
        ia = {x[0] for x in ov}
        ib = {x[1] for x in ov}
        pairs.append({"a": a, "b": b, "linked": bool(ov), "patch_pairs": len(ov),
                      "patch_pairs_selected": sum(is_sel[x[0]] and is_sel[x[1]] for x in ov),
                      "patches_a": len(ia), "patches_b": len(ib),
                      "selected_a": int(is_sel[list(ia)].sum()) if ia else 0,
                      "selected_b": int(is_sel[list(ib)].sum()) if ib else 0,
                      "max_fraction": max((x[3] for x in ov), default=0.0),
                      "max_thickness_m": thick, "min_distance_m": dist})
    linked = [p for p in pairs if p["linked"]]
    touch = [p for p in pairs if not p["linked"] and p["max_thickness_m"] > 0]
    print(f"  scene pairs within {NEAR_KM:g} km: {len(pairs)}; overlapping (thicker than "
          f"{TOL_M:g} m): {len(linked)}; touching below tolerance: {len(touch)}")

    # 3. groups -----------------------------------------------------------------------------
    comps = connected_groups(len(geo.scenes), [(p["a"], p["b"]) for p in linked])
    gname = [f"G{i:03d}" for i in range(len(comps))]
    group_of = np.empty(len(geo.scenes), int)
    for g, m in enumerate(comps):
        group_of[m] = g
    n_sel_scene = np.bincount(geo.scene_idx[is_sel], minlength=len(geo.scenes))
    n_all_scene = np.bincount(geo.scene_idx, minlength=len(geo.scenes))
    W = np.zeros((len(comps), len(SEASONS)))
    for s in sel:
        W[group_of[geo.sid[s["scene"]]], SEASONS.index(s["season"])] += 1
    gsize = Counter(len(m) for m in comps)
    print(f"  geographic groups: {len(comps)}; scenes per group {dict(sorted(gsize.items()))}; "
          f"largest group {int(W.sum(1).max())} selected patches")

    # 4. folds ------------------------------------------------------------------------------
    print("\n=== 3. outer folds ===")
    fold, L, T = assign_folds(W, gname)
    print(f"  target per fold and season: {T.round(1).tolist()}")
    for f in range(N_FOLDS):
        dev = (L[f] - T) / T
        print(f"  fold {f}: {int(L[f].sum()):6d} patches, per season {L[f].astype(int).tolist()},"
              f" deviation {np.round(100 * dev, 1).tolist()} %, groups {(fold == f).sum()}")

    # 5. inner validation -------------------------------------------------------------------
    role = np.full((len(comps), N_FOLDS), "", dtype=object)
    inner_info = []
    for k in range(N_FOLDS):
        pool = [g for g in range(len(comps)) if fold[g] >= 0 and fold[g] != k]
        inside, s, t = select_inner(W, pool, gname, k)
        for g in range(len(comps)):
            if fold[g] < 0:
                continue
            role[g, k] = "test" if fold[g] == k else ("inner_val" if g in inside else "train")
        inner_info.append({"outer_fold": k, "groups": len(inside), "patches": int(s.sum()),
                           "per_season": s.astype(int).tolist(),
                           "target_per_season": np.round(t, 1).tolist(),
                           "share_of_training_portion": float(s.sum() / W[pool].sum())})
        print(f"  outer {k}: inner_val {int(s.sum())} patches ({s.sum() / W[pool].sum():.1%} of "
              f"the training portion), per season {s.astype(int).tolist()}, {len(inside)} groups")

    # manifest rows -------------------------------------------------------------------------
    for s in sel:
        g = group_of[geo.sid[s["scene"]]]
        s.update(group=gname[g], fold=int(fold[g]), roles=[role[g, k] for k in range(N_FOLDS)])

    # assertions ----------------------------------------------------------------------------
    print("\n=== 4. assertions ===")
    check("every selected patch is in exactly one fold",
          all(0 <= s["fold"] < N_FOLDS for s in sel), selected=len(sel))
    check("per outer fold, each selected patch has exactly one role",
          all(sum(r == "test" for r in s["roles"]) == 1 for s in sel)
          and all(r in ROLES for s in sel for r in s["roles"]))
    scene_fold = defaultdict(set)
    for s in sel:
        scene_fold[s["scene"]].add(s["fold"])
    check("every scene lies in one fold", all(len(v) == 1 for v in scene_fold.values()))
    gf = defaultdict(set)
    for s in sel:
        gf[s["group"]].add(s["fold"])
    check("every geographic group lies in one fold", all(len(v) == 1 for v in gf.values()))
    s_fold = {geo.scenes[i]: fold[group_of[i]] for i in range(len(geo.scenes))}
    cross = [(geo.scenes[p["a"]], geo.scenes[p["b"]]) for p in linked
             if s_fold[geo.scenes[p["a"]]] != s_fold[geo.scenes[p["b"]]]
             and min(s_fold[geo.scenes[p["a"]]], s_fold[geo.scenes[p["b"]]]) >= 0]
    check("no overlapping scene pair spans two folds", not cross, violations=cross[:10])
    pf = np.array([s_fold[geo.scenes[geo.scene_idx[i]]] for i in range(len(fp))])
    pcross = sum(1 for x in patch_ov if pf[x[0]] != pf[x[1]] and min(pf[x[0]], pf[x[1]]) >= 0)
    check("no overlapping patch pair (all patches) spans two folds", pcross == 0,
          overlapping_patch_pairs=len(patch_ov), spanning=pcross)
    for k in range(N_FOLDS):
        rk = {geo.scenes[i]: role[group_of[i], k] for i in range(len(geo.scenes))}
        bad = [(geo.scenes[p["a"]], geo.scenes[p["b"]]) for p in linked
               if rk[geo.scenes[p["a"]]] != rk[geo.scenes[p["b"]]]]
        check(f"outer {k}: test, inner_val and train share no ground", not bad,
              violations=bad[:10])
    tot = int(W.sum())
    check("fold sizes add up to the selected patches", int(L.sum()) == tot == len(sel),
          folds=int(L.sum()), selected=len(sel))
    maxdev = float(np.abs((L - T) / T).max())
    check("every fold within 10% of its per-season target", maxdev <= 0.10,
          max_relative_deviation=round(maxdev, 4))
    inner_dev = max(abs(i["share_of_training_portion"] - INNER_FRAC) for i in inner_info)
    check("inner validation between 8% and 12% of each training portion",
          inner_dev <= 0.02, max_abs_deviation=round(inner_dev, 4))

    # dataset-wide overlap statistics -------------------------------------------------------
    print("\n=== 5. dataset-wide overlap (all SEN12MS patches) ===")
    by_sp = Counter(season_pair(geo.season[geo.scenes[p["a"]]], geo.season[geo.scenes[p["b"]]])
                    for p in linked)
    scenes_ov = sorted({x for p in linked for x in (p["a"], p["b"])})
    patches_ov = {x for o in patch_ov for x in o[:2]}
    sel_ov = sum(1 for x in patches_ov if is_sel[x])
    old_cross = Counter("-".join(sorted((old_split[geo.scenes[p["a"]]],
                                         old_split[geo.scenes[p["b"]]])))
                        for p in linked if old_split.get(geo.scenes[p["a"]])
                        and old_split.get(geo.scenes[p["b"]]))
    overlap_stats = {
        "scenes": len(geo.scenes), "scenes_with_overlap": len(scenes_ov),
        "overlapping_scene_pairs": len(linked),
        "overlapping_scene_pairs_by_season_pair": dict(sorted(by_sp.items())),
        "cross_season_pairs": sum(v for k, v in by_sp.items() if k.split("-")[0] != k.split("-")[1]),
        "patches_all": len(fp), "patches_overlapping_another_scene": len(patches_ov),
        "selected": len(sel), "selected_overlapping_another_scene": sel_ov,
        "touching_below_tolerance_pairs": len(touch),
        "groups": len(comps), "scenes_per_group": {str(k): v for k, v in sorted(gsize.items())},
        "old_split_pairs_by_split_pair": dict(sorted(old_cross.items())),
    }
    print(f"  scenes overlapping another scene: {len(scenes_ov)} of {len(geo.scenes)}")
    print(f"  overlapping scene pairs by season pair: {dict(sorted(by_sp.items()))}")
    print(f"  patches overlapping a patch of another scene: {len(patches_ov)} of {len(fp)} "
          f"({len(patches_ov) / len(fp):.1%}); selected: {sel_ov} of {len(sel)}")
    print(f"  old scene split, overlapping pairs by split pair: {dict(sorted(old_cross.items()))}"
          f"  (check_data_integrity.py found test-train 3, train-train 7 on selected patches,"
          f" 1% area rule)")

    # composition ---------------------------------------------------------------------------
    print("\n=== 6. composition (reported, not used for assignment) ===")
    igbp, igbp_names, miss = igbp_fractions(sel)
    if igbp is None:
        print(f"  IGBP tiles not found (e.g. {miss}); skipped")
    prox = proxy_fractions(sel)
    if prox is None:
        print("  S2 proxy skipped (PROXY=0, or y_*.npy / S2_clip.json not in DATA_DIR)")
    comp_rows = []
    head = (["outer_fold", "role", "patches", "scenes", "groups"]
            + [f"n_{s}" for s in SEASONS]
            + ([f"igbp_{n}" for n in igbp_names] if igbp is not None else [])
            + ([f"proxy_{n}" for n in PROXY] if prox is not None else []))
    for k in range(N_FOLDS):
        for rl in ROLES:
            idx = [i for i, s in enumerate(sel) if s["roles"][k] == rl]
            row = [k, rl, len(idx), len({sel[i]["scene"] for i in idx}),
                   len({sel[i]["group"] for i in idx})]
            row += [sum(sel[i]["season"] == s for i in idx) for s in SEASONS]
            if igbp is not None:
                row += np.round(igbp[idx].mean(0), 4).tolist()
            if prox is not None:
                row += np.round(prox[idx].mean(0), 4).tolist()
            comp_rows.append(row)
    print("  " + " ".join(f"{h[:10]:>10}" for h in head[:9]))
    for r in comp_rows:
        print("  " + " ".join(f"{str(v):>10}" for v in r[:9]))
    if prox is not None:
        print("  S2 proxy (test role per fold): " + "; ".join(
            f"f{r[0]} " + "/".join(f"{100 * v:.0f}" for v in r[-4:])
            for r in comp_rows if r[1] == "test") + "  (water/dense/sparse/bare %)")

    # nearby --------------------------------------------------------------------------------
    print("\n=== 7. nearby scenes in different folds ===")
    near = [p for p in pairs if s_fold[geo.scenes[p["a"]]] != s_fold[geo.scenes[p["b"]]]]
    nearest = {}
    for p in near:
        for x in (p["a"], p["b"]):
            nearest[x] = min(nearest.get(x, np.inf), p["min_distance_m"])
    # Left-open bins (lo, hi]; distance 0 = footprints touch but overlap less than TOL_M.
    bins = [("touching (<= tolerance)", -1, 0), ("0-1 km", 0, 1e3), ("1-5 km", 1e3, 5e3),
            ("5-20 km", 5e3, 2e4), (f"20-{NEAR_KM:g} km", 2e4, NEAR_KM * 1e3)]
    dist_summary = {name: sum(1 for d in nearest.values() if lo < d <= hi)
                    for name, lo, hi in bins}
    dist_summary[f"none within {NEAR_KM:g} km"] = len(geo.scenes) - len(nearest)
    print(f"  scenes by distance to the nearest scene of another fold: {dist_summary}")

    # files ---------------------------------------------------------------------------------
    write_csv("patch_footprints.csv.gz", list(FP_COLS) + ["selected"],
              [[r[c] for c in FP_COLS] + [int(is_sel[i])] for i, r in enumerate(fp)], gz=True)
    write_csv("patch_overlaps.csv.gz",
              ["scene_a", "patch_a", "scene_b", "patch_b", "area_m2", "fraction",
               "thickness_m", "selected_a", "selected_b"],
              [[fp[i]["scene"], fp[i]["patch"], fp[j]["scene"], fp[j]["patch"], round(ar, 1),
                round(fr, 5), round(th, 2), int(is_sel[i]), int(is_sel[j])]
               for i, j, ar, fr, th in patch_ov], gz=True)
    write_csv("scene_pairs.csv",
              ["scene_a", "scene_b", "season_a", "season_b", "linked", "patch_pairs",
               "patch_pairs_selected", "patches_a", "patches_b", "selected_a", "selected_b",
               "max_fraction", "max_thickness_m", "min_distance_m", "group_a", "group_b",
               "fold_a", "fold_b", "old_split_a", "old_split_b"],
              [[geo.scenes[p["a"]], geo.scenes[p["b"]], geo.season[geo.scenes[p["a"]]],
                geo.season[geo.scenes[p["b"]]], int(p["linked"]), p["patch_pairs"],
                p["patch_pairs_selected"], p["patches_a"], p["patches_b"], p["selected_a"],
                p["selected_b"], round(p["max_fraction"], 5), round(p["max_thickness_m"], 2),
                round(p["min_distance_m"], 1), gname[group_of[p["a"]]], gname[group_of[p["b"]]],
                s_fold[geo.scenes[p["a"]]], s_fold[geo.scenes[p["b"]]],
                old_split.get(geo.scenes[p["a"]], ""), old_split.get(geo.scenes[p["b"]], "")]
               for p in pairs])
    write_csv("groups.csv",
              ["group", "scene", "season", "scenes_in_group", "patches_all", "patches_selected",
               "fold", "old_split"] + [f"role_f{k}" for k in range(N_FOLDS)],
              [[gname[g], geo.scenes[i], geo.season[geo.scenes[i]], len(comps[g]),
                int(n_all_scene[i]), int(n_sel_scene[i]), int(fold[g]),
                old_split.get(geo.scenes[i], "")] + list(role[g])
               for g in range(len(comps)) for i in comps[g]])
    write_csv("fold_manifest.csv",
              ["source_split", "source_row", "scene", "season", "patch", "group", "fold"]
              + [f"role_f{k}" for k in range(N_FOLDS)],
              [[s["source_split"], s["source_row"], s["scene"], s["season"], s["patch"],
                s["group"], s["fold"]] + s["roles"] for s in sel])
    write_csv("fold_composition.csv", head, comp_rows)
    write_csv("nearby_pairs.csv",
              ["scene_a", "scene_b", "fold_a", "fold_b", "min_distance_m", "max_thickness_m"],
              [[geo.scenes[p["a"]], geo.scenes[p["b"]], s_fold[geo.scenes[p["a"]]],
                s_fold[geo.scenes[p["b"]]], round(p["min_distance_m"], 1),
                round(p["max_thickness_m"], 2)]
               for p in sorted(near, key=lambda p: p["min_distance_m"])])
    passed = all(c["passed"] for c in checks)
    write_json("assertions.json", {"all_passed": passed, "checks": checks})
    write_json("summary.json", {
        "parameters": {"SEN12MS_DIR": SEN12MS_DIR, "DATA_DIR": os.path.relpath(DATA_DIR, HERE),
                       "seed": SEED, "tolerance_m": TOL_M, "near_km": NEAR_KM,
                       "folds": N_FOLDS, "inner_fraction": INNER_FRAC,
                       "overlap_rule": "patches overlap when shared area / its longest extent "
                                       "> tolerance_m; scenes linked when any patches overlap;"
                                       " groups = connected components",
                       "balancing": "greedy largest group first to the fold with least added "
                                    "squared relative per-season deviation, then best single "
                                    "move or pairwise swap until no improvement; seed breaks "
                                    "ties (sha256)",
                       "headers_from_cache": cached},
        "headers": {"patches": len(fp), "per_season": dict(per_season), "scenes": len(geo.scenes),
                    "skipped_tif_files": skipped, "epsg_codes": len(set(geo.epsg.tolist())),
                    "scenes_mixed_crs": geo.mixed_crs,
                    "patch_sizes_px": {f"{a}x{b}": n for (a, b), n in sizes.items()}},
        "overlap": overlap_stats,
        "folds": {"target_per_season": T.tolist(), "loads": L.astype(int).tolist(),
                  "max_relative_deviation": maxdev,
                  "groups_per_fold": [int((fold == f).sum()) for f in range(N_FOLDS)]},
        "inner_validation": inner_info,
        "nearest_other_fold_scene": dist_summary,
        "all_assertions_passed": passed,
    })
    print(f"\nfiles in {OUT_DIR}: " + ", ".join(sorted(os.listdir(OUT_DIR))))
    print(f"assertions: {'ALL PASS' if passed else 'FAILED, see assertions.json'}")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    from report_log import save_output
    save_output("build_geo_folds")
    main()
