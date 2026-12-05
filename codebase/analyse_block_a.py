"""Block A analysis: tables and intervals from the per-patch files of eval_block_a.py.

Numpy only. Estimators and readings are registered in success_criteria.md, 2026-12-05
(fourth amendment). Writes reports/block_a_analysis.txt and one summary JSON per split.

    python analyse_block_a.py                      # val and test
    SPLITS=val python analyse_block_a.py
    SMOKE=1 SPLITS=val python analyse_block_a.py   # reads the LIMIT smoke files

Three intervals are printed side by side. Seed: t-interval over the 3 seeds, i.e. training
variation on these exact patches. Patch: bootstrap over patches. Scene: bootstrap over
scenes, which respects that patches of one scene are not independent; this is the one
used in text.
"""

import csv
import json
import os

import numpy as np

import bands

DATA_DIR = "dataset_all_seasons_scenesplit"
REPORTS_DIR = os.environ.get("REPORTS_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "reports")
SPLITS = tuple(os.environ.get("SPLITS", "val,test").split(","))
SMOKE = os.environ.get("SMOKE") == "1"
ARMS = ("L1-only", "A3", "A3-g3")
SEEDS = (42, 43, 44)
REF = "L1-only"
TREATED = ("A3-g3", "A3")
N_BOOT = 2000
BOOT_SEED = 12345
T975_DF2 = 4.303
INSENSITIVE = 0.10          # reading 4: shuffled score within 10% of the model's score

NATIVE = bands.indices(bands.NATIVE_10M, bands.ALL)
SURF = bands.indices(bands.SURFACE, bands.ALL)
COVER = ("water", "dense_veg", "sparse_veg", "bare_urban")
SEASONS = ("spring", "summer", "fall", "winter")


# ----------------------------------------------------------------------------- helpers

def unit_sums(values, codes, n_units):
    """Sum per-patch values (N,) or (N, ...) into per-unit totals (U,) or (U, ...)."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        return np.bincount(codes, weights=values, minlength=n_units)
    flat = values.reshape(len(values), -1)
    out = np.stack([np.bincount(codes, weights=flat[:, j], minlength=n_units)
                    for j in range(flat.shape[1])], 1)
    return out.reshape((n_units,) + values.shape[1:])


def boot(fn, units, draws):
    """Bootstrap draws of fn applied to resampled unit totals; draws is (B, U)."""
    return fn(*[u[draws].sum(1) for u in units])


def ci(stats):
    lo, hi = np.nanpercentile(stats, [2.5, 97.5], axis=0)
    return lo, hi


def safe_div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1.0), np.nan)


def seed_ci(values):
    v = np.asarray(values, dtype=np.float64)
    half = T975_DF2 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
    return v.mean() - half, v.mean() + half


def fmt_ci(lo, hi, p=4):
    return f"[{lo:+.{p}f}, {hi:+.{p}f}]"


def excludes_zero(lo, hi):
    return lo > 0 or hi < 0


# ----------------------------------------------------------------------------- loading

def load_split(split):
    tag = f"{split}_smoke" if SMOKE else split
    t_path = os.path.join(DATA_DIR, f"block_a_targets_{tag}.npz")
    if not os.path.isfile(t_path):
        return None
    T = dict(np.load(t_path))
    runs = {}
    for a in ARMS:
        for s in SEEDS:
            p = os.path.join(f"trained_arm_{a}_s{s}", "pix2pix", f"block_a_{tag}.npz")
            if os.path.isfile(p):
                r = dict(np.load(p))
                if not np.array_equal(r["index"], T["index"]):
                    raise SystemExit(f"{p}: patch index differs from the targets file")
                runs[(a, s)] = r
    with open(os.path.join(DATA_DIR, f"{split}_pairs.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    rows = [rows[i] for i in T["index"]]
    scenes = [f"{r['roi_group']}_{r['season']}_{r['roi_id']}" for r in rows]
    names = sorted(set(scenes))
    codes = np.array([names.index(s) for s in scenes])
    seasons = np.array([r["season"] for r in rows])
    return {"split": split, "T": T, "runs": runs, "scenes": names, "codes": codes,
            "seasons": seasons, "n": len(codes), "S": len(names)}


# ----------------------------------------------------------------------------- metrics

def band_mean(key, sel=None):
    def get(r, p):
        v = r[p + key]
        return (v if sel is None else v[:, sel]).mean(1), None
    return get


def scalar(key):
    return lambda r, p: (r[p + key], None)


def pooled(name, what="ae"):
    return lambda r, p: (r[f"{p}{name}_{what}"], r[f"{p}{name}_n"])


# (label, getter, direction): +1 higher is better, -1 lower is better, 0 descriptive.
METRICS = [
    ("L1, 13 bands", band_mean("l1_band"), -1),
    ("L1, 10 surface bands", band_mean("l1_band", SURF), -1),
    ("RMSE DN, 13 bands", band_mean("rmse_dn_band"), -1),
    ("PSNR dB, MAX 10000", band_mean("psnr_fixed_band"), +1),
    ("PSNR dB, MAX band range", band_mean("psnr_range_band"), +1),
    ("SSIM, L 10000", band_mean("ssim_fixed_band"), +1),
    ("SSIM c-s term, L 10000", band_mean("cs_fixed_band"), +1),
    ("SSIM, L band range", band_mean("ssim_range_band"), +1),
    ("GMSD, 13 bands", band_mean("gmsd_band"), -1),
    ("SAM deg", scalar("sam_deg"), -1),
    ("LPIPS, RGB", scalar("lpips"), -1),
    ("band-pass corr, 10 m", band_mean("bp_corr_band", NATIVE), +1),
    ("band-pass ampl. ratio, 10 m", band_mean("bp_ratio_band", NATIVE), 0),
    ("high-pass corr, 10 m", band_mean("hf_corr_band", NATIVE), +1),
    ("high-pass ampl. ratio, 10 m", band_mean("hf_ratio_band", NATIVE), 0),
    ("NDVI MAE", pooled("ndvi_all"), -1),
    ("NDWI MAE", pooled("ndwi_all"), -1),
    ("NDVI bias", pooled("ndvi_all", "e"), 0),
    ("NDWI bias", pooled("ndwi_all", "e"), 0),
    ("NDWI MAE, water", pooled("ndwi_water"), -1),
    ("NDVI MAE, land", pooled("ndvi_land"), -1),
]
GETTER = {label: getter for label, getter, _ in METRICS}


def arm_arrays(D, arm, getter, prefix="m_"):
    """Per-seed (num, den) per patch, and their seed means."""
    per_seed = []
    for s in SEEDS:
        r = D["runs"].get((arm, s))
        if r is None:
            continue
        num, den = getter(r, prefix)
        num = np.asarray(num, dtype=np.float64)
        den = np.ones_like(num) if den is None else np.asarray(den, dtype=np.float64)
        per_seed.append((num, den))
    if not per_seed:
        return None
    num = np.mean([p[0] for p in per_seed], 0)
    den = np.mean([p[1] for p in per_seed], 0)
    return {"num": num, "den": den, "seeds": per_seed,
            "value": num.sum() / den.sum(),
            "seed_values": [n.sum() / d.sum() for n, d in per_seed]}


def diff_stats(D, a, b, draws_scene, draws_patch=None):
    """Paired difference of ratio-of-sums statistics, arm a minus arm b."""
    S, codes = D["S"], D["codes"]
    units_s = [unit_sums(x, codes, S) for x in (a["num"], a["den"], b["num"], b["den"])]
    fn = lambda na, da, nb, db: safe_div(na, da) - safe_div(nb, db)
    d = a["value"] - b["value"]
    out = {"diff": d, "rel": d / b["value"] if b["value"] else np.nan,
           "scene_ci": ci(boot(fn, units_s, draws_scene))}
    if len(a["seed_values"]) == len(b["seed_values"]) > 1:
        out["seed_ci"] = seed_ci(np.subtract(a["seed_values"], b["seed_values"]))
    else:
        out["seed_ci"] = (np.nan, np.nan)
    per_scene = units_s[0] / np.maximum(units_s[1], 1e-12) - units_s[2] / np.maximum(units_s[3], 1e-12)
    has = units_s[1] > 0
    out["same_sign"] = int(np.sum(np.sign(per_scene[has]) == np.sign(d)))
    out["n_scenes"] = int(has.sum())
    if draws_patch is not None:
        units_p = [a["num"], a["den"], b["num"], b["den"]]
        out["patch_ci"] = ci(boot(fn, units_p, draws_patch))
    return out


def level_stats(D, a, draws_scene, draws_patch):
    S, codes = D["S"], D["codes"]
    fn = lambda n, d: n / d
    return {"seed_ci": seed_ci(a["seed_values"]),
            "patch_ci": ci(boot(fn, [a["num"], a["den"]], draws_patch)),
            "scene_ci": ci(boot(fn, [unit_sums(a["num"], codes, S),
                                     unit_sums(a["den"], codes, S)], draws_scene))}


def kid_values(split):
    fname = "kid_indices.json" if split == "val" else f"kid_indices_{split}.json"
    out = {}
    for a in ARMS:
        rows = []
        for s in SEEDS:
            p = os.path.join(f"trained_arm_{a}_s{s}", "pix2pix", fname)
            if os.path.isfile(p):
                with open(p) as f:
                    rows.append(json.load(f))
        out[a] = rows
    return out


# ----------------------------------------------------------------------------- sections

def sanity(D, kid):
    print("=== 1. sanity: Block A reproduces kid_indices json (reading 1, tolerance 1e-4 rel) ===")
    if SMOKE:
        print("  skipped: smoke subset")
        return True
    ok = True
    for (a, s), r in sorted(D["runs"].items()):
        js_path = os.path.join(f"trained_arm_{a}_s{s}", "pix2pix",
                               "kid_indices.json" if D["split"] == "val"
                               else f"kid_indices_{D['split']}.json")
        if not os.path.isfile(js_path):
            print(f"  {a}_s{s}: no json to compare")
            continue
        with open(js_path) as f:
            js = json.load(f)
        mine = {"L1": r["m_l1_band"].mean(),
                "bp_corr_10m": r["m_bp_corr_band"][:, NATIVE].mean(),
                "ndvi_mae": r["m_ndvi_all_ae"].sum() / r["m_ndvi_all_n"].sum(),
                "ndwi_mae": r["m_ndwi_all_ae"].sum() / r["m_ndwi_all_n"].sum()}
        worst = max(abs(mine[k] - js[k]) / max(abs(js[k]), 1e-12) for k in mine)
        good = worst <= 1e-4
        ok &= good
        print(f"  {'PASS' if good else 'FAIL'}  {a}_s{s}: worst relative difference {worst:.2e}"
              + ("" if good else "  " + ", ".join(f"{k} {mine[k]:.6f} vs {js[k]:.6f}" for k in mine)))
    print("  -> " + ("all runs reproduce" if ok else "MISMATCH: do not read further"))
    return ok


def metric_table(D, kid, draws_scene, summary):
    print(f"\n=== 2. metrics, seed means; paired difference vs {REF} (reading 2) ===")
    print("  favours: arm the point estimate prefers; * = scene interval excludes zero")
    hdr = (f"  {'metric':30}" + "".join(f"{a:>10}" for a in ARMS) +
           f"{'A3-g3 diff':>12}{'rel':>8}  {'seed CI':>21}  {'scene CI':>21} {'scenes':>7} favours")
    print(hdr)
    rows = []
    for label, getter, direction in METRICS:
        arms = {a: arm_arrays(D, a, getter) for a in ARMS}
        if any(v is None for v in arms.values()) or np.isnan(arms[REF]["value"]):
            print(f"  {label:30} not available")
            continue
        d = diff_stats(D, arms["A3-g3"], arms[REF], draws_scene)
        d3 = diff_stats(D, arms["A3"], arms[REF], draws_scene)
        sig = excludes_zero(*d["scene_ci"])
        if direction == 0:
            fav = "-"
        else:
            fav = "A3-g3" if direction * d["diff"] > 0 else REF
            fav += "*" if sig else ""
        print(f"  {label:30}" + "".join(f"{arms[a]['value']:10.4f}" for a in ARMS) +
              f"{d['diff']:+12.4f}{100 * d['rel']:+7.1f}%  {fmt_ci(*d['seed_ci'])}  "
              f"{fmt_ci(*d['scene_ci'])} {d['same_sign']:>3}/{d['n_scenes']:<3} {fav}")
        rows.append({"metric": label, **{a: arms[a]["value"] for a in ARMS},
                     "diff_A3-g3": d["diff"], "rel_A3-g3": d["rel"],
                     "seed_ci_A3-g3": list(d["seed_ci"]), "scene_ci_A3-g3": list(d["scene_ci"]),
                     "same_sign_scenes": d["same_sign"], "n_scenes": d["n_scenes"],
                     "diff_A3": d3["diff"], "scene_ci_A3": list(d3["scene_ci"]),
                     "favours": fav})
    for key, label in (("kid_rgb_mean", "KID true colour (json)"),
                       ("kid_false_colour_mean", "KID false colour (json)")):
        vals = {a: [r[key] for r in kid[a]] for a in ARMS}
        if all(len(v) == 3 for v in vals.values()):
            m = {a: np.mean(v) for a, v in vals.items()}
            dd = np.subtract(vals["A3-g3"], vals[REF])
            lo, hi = seed_ci(dd)
            fav = ("A3-g3" if dd.mean() < 0 else REF) + ("*" if excludes_zero(lo, hi) else "")
            print(f"  {label:30}" + "".join(f"{m[a]:10.4f}" for a in ARMS) +
                  f"{dd.mean():+12.4f}{100 * dd.mean() / m[REF]:+7.1f}%  {fmt_ci(lo, hi)}  "
                  f"{'n/a (set-level metric)':>21}         {fav} (seed CI)")
    summary["metrics"] = rows


def uncertainty(D, draws_scene, draws_patch, summary):
    print("\n=== 3. what each interval sees: width of seed / patch / scene intervals ===")
    print(f"  {'quantity':36} {'seed':>9} {'patch':>9} {'scene':>9}  scene/patch")
    out = []
    l1 = {a: arm_arrays(D, a, GETTER["L1, 13 bands"]) for a in ARMS}
    bp = {a: arm_arrays(D, a, GETTER["band-pass corr, 10 m"]) for a in ARMS}
    nd = {a: arm_arrays(D, a, GETTER["NDVI MAE"]) for a in ARMS}
    items = [("L1 level, L1-only", level_stats(D, l1[REF], draws_scene, draws_patch))]
    for name, arr in (("L1", l1), ("band-pass corr", bp), ("NDVI MAE", nd)):
        items.append((f"{name}: A3-g3 - L1-only",
                      diff_stats(D, arr["A3-g3"], arr[REF], draws_scene, draws_patch)))
    for name, st in items:
        w = {k: st[k][1] - st[k][0] for k in ("seed_ci", "patch_ci", "scene_ci")}
        print(f"  {name:36} {w['seed_ci']:9.5f} {w['patch_ci']:9.5f} {w['scene_ci']:9.5f}"
              f"  x{w['scene_ci'] / w['patch_ci']:.1f}")
        out.append({"quantity": name, **{k: list(st[k]) for k in ("seed_ci", "patch_ci", "scene_ci")}})
    summary["uncertainty"] = out


def shuffled(D, summary):
    print("\n=== 4. shuffled SAR: same targets, SAR from another scene of the same season ===")
    print("  conditioning diagnostic (reading 4): 'insensitive' = shuffled score within "
          f"{int(100 * INSENSITIVE)}% of the model's score. KID is unchanged by construction.")
    print(f"  {'metric':30}{'L1-only':>10}{'shuffled':>10}{'A3-g3':>10}{'shuffled':>10}  reading")
    out = []
    for label, getter, direction in METRICS:
        vals = {}
        for a in (REF, "A3-g3"):
            m, s = arm_arrays(D, a, getter, "m_"), arm_arrays(D, a, getter, "s_")
            if m is None or s is None or np.isnan(m["value"]):
                break
            vals[a] = (m["value"], s["value"])
        if len(vals) < 2:
            continue
        flag = "-"
        if direction != 0:
            insens = [abs(s - m) <= INSENSITIVE * abs(m) for m, s in vals.values()]
            flag = "INSENSITIVE to location" if all(insens) else "location-sensitive"
        print(f"  {label:30}" + "".join(f"{v[0]:10.4f}{v[1]:10.4f}" for v in vals.values()) +
              f"  {flag}")
        out.append({"metric": label, **{f"{a}_model": v[0] for a, v in vals.items()},
                    **{f"{a}_shuffled": v[1] for a, v in vals.items()}, "reading": flag})
    summary["shuffled"] = out


def ring_arrays(D, arm, prefix="m_"):
    """Seed-mean per-patch ring sums, pooled over the native bands: (N, rings) each."""
    got = []
    for s in SEEDS:
        r = D["runs"].get((arm, s))
        if r is not None:
            got.append([r[prefix + k].sum(1) for k in ("spec_ff", "spec_rr", "spec_fr")])
    if not got:
        return None
    return [np.mean([g[i] for g in got], 0).astype(np.float64) for i in range(3)]


def ring_stats(ff, rr, fr):
    beta = fr / rr
    return {"power_ratio": ff / rr, "R": fr / np.sqrt(ff * rr), "beta": beta,
            "aligned_share": (fr / np.sqrt(ff * rr)) ** 2, "unaligned": ff / rr - beta ** 2}


def spectra(D, draws_scene, summary):
    lam = next(iter(D["runs"].values()))["ring_wavelength_m"]
    pb = [i for i, w in enumerate(lam) if 92.0 <= w <= 476.0]
    print("\n=== 5. scale-resolved structure, native 10 m bands, pooled (replaces the "
          "withdrawn decomposition) ===")
    print("  per ring: power = prediction/target power; R = real coherency (location-sensitive);")
    print("  unal = power of the prediction NOT explained by the target, relative to target power;")
    print("  MSC = magnitude-squared coherence (shift-insensitive; registration diagnostic only)")
    arr = {a: ring_arrays(D, a) for a in ARMS}
    shuf = ring_arrays(D, REF, "s_")
    st = {a: ring_stats(*[x.sum(0) for x in arr[a]]) for a in ARMS if arr[a] is not None}
    msc = {}
    for a in ARMS:
        v = []
        for s in SEEDS:
            r = D["runs"].get((a, s))
            if r is not None:
                v.append(r["m_msc_num"].sum(0) / r["m_msc_den"].sum(0))
        msc[a] = np.mean(v, 0)
    sh = ring_stats(*[x.sum(0) for x in shuf])
    hdr = f"  {'ring':>4} {'lambda m':>9}" + "".join(
        f"{a + ' power':>16}{'R':>8}{'unal':>10}{'MSC':>7}" for a in ARMS) + f"{'shuf R':>8}"
    print(hdr)
    for i, w in enumerate(lam):
        mark = "*" if i in pb else " "
        print(f"  {i:>3}{mark} {w:9.0f}" + "".join(
            f"{st[a]['power_ratio'][i]:16.4g}{st[a]['R'][i]:8.3f}{st[a]['unaligned'][i]:10.4g}"
            f"{msc[a][i]:7.3f}" for a in ARMS) + f"{sh['R'][i]:8.3f}")
    print("  * = ring inside the band-pass passband 92-476 m")

    S, codes = D["S"], D["codes"]
    units = {a: [unit_sums(x, codes, S) for x in arr[a]] for a in ARMS}
    print(f"\n  per ring, A3-g3 - L1-only with scene interval (reading 3: claim only if it "
          f"excludes zero)")
    print(f"  {'ring':>4} {'lambda m':>9} {'dR':>8} {'scene CI':>21}  {'d unal':>10} "
          f"{'scene CI':>23}")

    def fn_R(ff_a, rr_a, fr_a, ff_b, rr_b, fr_b):
        return fr_a / np.sqrt(ff_a * rr_a) - fr_b / np.sqrt(ff_b * rr_b)

    def fn_U(ff_a, rr_a, fr_a, ff_b, rr_b, fr_b):
        return (ff_a / rr_a - (fr_a / rr_a) ** 2) - (ff_b / rr_b - (fr_b / rr_b) ** 2)

    u = units["A3-g3"] + units[REF]
    ciR = ci(boot(fn_R, u, draws_scene))
    ciU = ci(boot(fn_U, u, draws_scene))
    rings = []
    for i, w in enumerate(lam):
        dR = st["A3-g3"]["R"][i] - st[REF]["R"][i]
        dU = st["A3-g3"]["unaligned"][i] - st[REF]["unaligned"][i]
        sR = "*" if excludes_zero(ciR[0][i], ciR[1][i]) else " "
        sU = "*" if excludes_zero(ciU[0][i], ciU[1][i]) else " "
        print(f"  {i:>4} {w:9.0f} {dR:+8.3f} {fmt_ci(ciR[0][i], ciR[1][i], 3):>21}{sR}"
              f" {dU:+10.4g} [{ciU[0][i]:+.4g}, {ciU[1][i]:+.4g}]{sU}")
        rings.append({"ring": i, "wavelength_m": float(w),
                      **{f"{a}_{k}": float(st[a][k][i]) for a in ARMS for k in st[a]},
                      **{f"{a}_msc": float(msc[a][i]) for a in ARMS},
                      "shuffled_R": float(sh["R"][i]), "dR": float(dR),
                      "dR_ci": [float(ciR[0][i]), float(ciR[1][i])], "d_unaligned": float(dU),
                      "d_unaligned_ci": [float(ciU[0][i]), float(ciU[1][i])]})

    print(f"\n  passband 92-476 m pooled (rings {pb}):")
    pb_units = {a: [x[:, pb].sum(1) for x in units[a]] for a in ARMS}
    pbs = {a: ring_stats(*[x.sum() for x in pb_units[a]]) for a in ARMS}
    print(f"  {'':10}" + "".join(f"{k:>14}" for k in ("power_ratio", "R", "beta", "aligned_share",
                                                     "unaligned")))
    for a in ARMS:
        print(f"  {a:10}" + "".join(f"{pbs[a][k]:14.4f}" for k in pbs[a]))
    def fn_B(ff_a, rr_a, fr_a, ff_b, rr_b, fr_b):
        return fr_a / rr_a - fr_b / rr_b

    u = pb_units["A3-g3"] + pb_units[REF]
    for name, fn in (("R", fn_R), ("unaligned", fn_U), ("beta", fn_B)):
        lo, hi = ci(boot(fn, u, draws_scene))
        d = pbs["A3-g3"][name] - pbs[REF][name]
        print(f"  A3-g3 - L1-only {name:10} {d:+.4f} scene CI {fmt_ci(lo, hi)}"
              f"{'  *' if excludes_zero(lo, hi) else ''}")
    summary["spectra"] = {"rings": rings, "passband_rings": pb,
                          "passband": {a: {k: float(v) for k, v in pbs[a].items()} for a in ARMS}}


def shift_test(D, summary):
    print("\n=== 6. shift test (reading 5): correlation vs shift in px, -3..+3 ===")
    shifts = list(range(-3, 4))
    out = {}
    print(f"  prediction vs target, band-pass, native bands")
    for a in ARMS:
        v = [r["m_bp_shift"].mean(0) for (aa, s), r in D["runs"].items() if aa == a]
        if not v:
            continue
        curve = np.mean(v, 0)
        peaks = [shifts[int(np.argmax(curve[k]))] for k in range(2)]
        out[a] = {"x": curve[0].tolist(), "y": curve[1].tolist(), "peak_x": peaks[0],
                  "peak_y": peaks[1]}
        for k, ax in enumerate("xy"):
            print(f"  {a:8} {ax}: " + " ".join(f"{c:+.3f}" for c in curve[k]) +
                  f"   peak {peaks[k]:+d}")
    off = [a for a, v in out.items() if v["peak_x"] != 0 or v["peak_y"] != 0]
    print("  -> " + (f"peak away from zero for every arm: misregistration is a factor"
                     if len(off) == len(out) else
                     f"peak at zero shift for {len(out) - len(off)} of {len(out)} arms"))
    print(f"  data level: gradient magnitude of smoothed SAR vs B8")
    g = D["T"]["sar_edge_shift"].mean(0)
    data = {}
    for p, pol in enumerate(("VV", "VH")):
        for k, ax in enumerate("xy"):
            peak = shifts[int(np.argmax(g[p, k]))]
            data[f"{pol}_{ax}"] = {"curve": g[p, k].tolist(), "peak": peak}
            print(f"  {pol} {ax}: " + " ".join(f"{c:+.3f}" for c in g[p, k]) + f"   peak {peak:+d}")
    summary["shift"] = {"prediction": out, "data": data}


def baselines(D, draws_scene, summary):
    print("\n=== 7. no-skill baselines and skill (reading 6) ===")
    T, S, codes = D["T"], D["S"], D["codes"]
    print("  per-season median NDVI / NDWI used (spring, summer, fall, winter): " +
          ", ".join(f"{a:+.3f}/{b:+.3f}" for a, b in zip(T["med_idx_ndvi"], T["med_idx_ndwi"])))
    out = {}
    print(f"  {'quantity':16}{'median bands':>14}{'median index':>14}" +
          "".join(f"{a:>10}" for a in ARMS))
    for name in ("ndvi_all", "ndwi_all", "ndvi_land", "ndwi_water"):
        b1 = T[f"base_{name}_ae"].sum() / T[f"base_{name}_n"].sum()
        b2 = T[f"medidx_{name}_ae"].sum() / T[f"medidx_{name}_n"].sum()
        arms = {a: arm_arrays(D, a, pooled(name)) for a in ARMS}
        print(f"  {name + ' MAE':16}{b1:14.4f}{b2:14.4f}" +
              "".join(f"{arms[a]['value']:10.4f}" for a in ARMS))
        out[name] = {"median_bands": float(b1), "median_index": float(b2),
                     **{a: float(arms[a]["value"]) for a in ARMS}}
    print(f"\n  skill = 1 - model error / baseline error, scene interval")
    fn = lambda m, b: 1.0 - m / b
    for name, base_key, label in (("ndvi_all", "medidx_ndvi_all_ae", "NDVI vs median index"),
                                  ("ndwi_all", "medidx_ndwi_all_ae", "NDWI vs median index"),
                                  ("ndvi_all", "base_ndvi_all_ae", "NDVI vs median bands"),
                                  ("ndwi_all", "base_ndwi_all_ae", "NDWI vs median bands")):
        bu = unit_sums(T[base_key], codes, S)
        line = f"  {label:24}"
        for a in ARMS:
            m = arm_arrays(D, a, pooled(name))
            mu = unit_sums(m["num"], codes, S)
            v = 1 - m["num"].sum() / T[base_key].sum()
            lo, hi = ci(boot(fn, [mu, bu], draws_scene))
            line += f"  {a} {v:+.3f} {fmt_ci(lo, hi, 3)}"
            out[f"skill_{label}_{a}"] = [float(v), float(lo), float(hi)]
        print(line)
    base_l1 = T["base_l1_band"].mean(1)
    bu = unit_sums(base_l1, codes, S)
    line = f"  {'L1 vs per-season median':24}"
    for a in ARMS:
        m = arm_arrays(D, a, GETTER["L1, 13 bands"])
        v = 1 - m["num"].sum() / base_l1.sum()
        lo, hi = ci(boot(fn, [unit_sums(m["num"], codes, S), bu], draws_scene))
        line += f"  {a} {v:+.3f} {fmt_ci(lo, hi, 3)}"
        out[f"skill_L1_{a}"] = [float(v), float(lo), float(hi)]
    print(line)
    summary["baselines"] = out


def strata(D, draws_scene, summary):
    print("\n=== 8. where the arms differ: strata (seed means) ===")
    T = D["T"]
    vv = T["sar_bp_std"][:, 0]
    q = np.quantile(vv, [1 / 3, 2 / 3])
    groups = {"SAR structure (VV band-pass std)": {
                  f"low  (< {q[0]:.3f})": vv < q[0],
                  f"mid": (vv >= q[0]) & (vv < q[1]),
                  f"high (>= {q[1]:.3f})": vv >= q[1]},
              "dominant cover class": {c: np.argmax(T["cover_frac"], 1) == i
                                       for i, c in enumerate(COVER)},
              "season": {s: D["seasons"] == s for s in SEASONS}}
    keys = [("bp corr", GETTER["band-pass corr, 10 m"]),
            ("bp ratio", GETTER["band-pass ampl. ratio, 10 m"]),
            ("hf ratio", GETTER["high-pass ampl. ratio, 10 m"]), ("L1", GETTER["L1, 13 bands"])]
    full = {k: {a: arm_arrays(D, a, g) for a in (REF, "A3-g3")} for k, g in keys}
    rng = np.random.default_rng(BOOT_SEED + 1)
    out = {}
    for gname, members in groups.items():
        print(f"  {gname}   (L1o = L1-only, g3 = A3-g3)")
        print(f"    {'stratum':18}{'patches':>8}{'scenes':>7}" + "".join(
            f"{k + ' L1o':>13}{k + ' g3':>12}" for k, _ in keys) + f"  {'d bp corr, scene CI':>22}")
        for sname, mask in members.items():
            if mask.sum() == 0:
                continue
            vals = {}
            for k, _ in keys:
                for a in (REF, "A3-g3"):
                    f = full[k][a]
                    vals[(k, a)] = f["num"][mask].sum() / f["den"][mask].sum()
            S, codes = D["S"], D["codes"]
            w = mask.astype(np.float64)
            fa, fb = full["bp corr"]["A3-g3"], full["bp corr"][REF]
            u = [unit_sums(x * w, codes, S) for x in (fa["num"], fa["den"], fb["num"], fb["den"])]
            # Resample only the scenes that contain this stratum: a draw of scenes without
            # it says nothing about it.
            inside = np.nonzero(u[1] > 0)[0]
            u = [x[inside] for x in u]
            draws = rng.integers(0, len(inside), (N_BOOT, len(inside)))
            lo, hi = ci(boot(lambda na, da, nb, db: safe_div(na, da) - safe_div(nb, db), u, draws))
            print(f"    {sname:18}{int(mask.sum()):8d}{len(inside):7d}" + "".join(
                f"{vals[(k, REF)]:13.4f}{vals[(k, 'A3-g3')]:12.4f}" for k, _ in keys) +
                f"  {fmt_ci(lo, hi):>22}")
            out[f"{gname}: {sname}"] = {f"{k} {a}": float(vals[(k, a)]) for k, _ in keys
                                        for a in (REF, "A3-g3")}
    summary["strata"] = out


def per_scene_export(D, summary):
    out = {}
    for label in ("L1, 13 bands", "band-pass corr, 10 m", "NDVI MAE"):
        getter = GETTER[label]
        for a in ARMS:
            m = arm_arrays(D, a, getter)
            n = unit_sums(m["num"], D["codes"], D["S"])
            d = unit_sums(m["den"], D["codes"], D["S"])
            out[f"{label} | {a}"] = {sc: [float(n[i]), float(d[i])] for i, sc in enumerate(D["scenes"])}
    summary["per_scene_sums"] = out


def main():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    for split in SPLITS:
        D = load_split(split)
        print(f"\n################ {split}{' (SMOKE)' if SMOKE else ''} ################")
        if D is None or not D["runs"]:
            print("  no Block A files for this split")
            continue
        missing = [f"{a}_s{s}" for a in ARMS for s in SEEDS if (a, s) not in D["runs"]]
        print(f"  {D['n']} patches, {D['S']} scenes, {len(D['runs'])} runs"
              + (f"; missing {missing}" if missing else ""))
        rng = np.random.default_rng(BOOT_SEED)
        draws_scene = rng.integers(0, D["S"], (N_BOOT, D["S"]))
        draws_patch = rng.integers(0, D["n"], (N_BOOT, D["n"]))
        kid = kid_values(split)
        summary = {"split": split, "smoke": SMOKE, "n_patches": D["n"], "n_scenes": D["S"]}
        summary["sanity_pass"] = bool(sanity(D, kid))
        if not summary["sanity_pass"]:
            continue
        metric_table(D, kid, draws_scene, summary)
        uncertainty(D, draws_scene, draws_patch, summary)
        shuffled(D, summary)
        spectra(D, draws_scene, summary)
        shift_test(D, summary)
        baselines(D, draws_scene, summary)
        strata(D, draws_scene, summary)
        per_scene_export(D, summary)
        path = os.path.join(REPORTS_DIR, f"block_a_summary_{split}{'_smoke' if SMOKE else ''}.json")
        with open(path, "w") as f:
            json.dump(summary, f, indent=1, default=float)
        print(f"\n  wrote {os.path.relpath(path)}")


if __name__ == "__main__":
    from report_log import save_output
    save_output("block_a_analysis" + ("_smoke" if SMOKE else ""))
    main()
