"""Fixed qualitative panels for the fold-0 development runs (inner validation and training).

Patch selection (fixed before looking at any output, model-blind): for each season, the
season's scenes in sorted order, N_SCENES evenly spaced among them, and within each chosen
scene its middle patch in manifest order. Applied to fold 0's inner_val role (main panel) and
to its train role (comparison: same models on ground they were trained on). Outer test is
never loaded. The selection uses manifest metadata only and is fixed before any prediction.

Columns: SAR (R = VV [-25, 0] dB, G = VH [-32.5, 0] dB, B = VV - VH [0, 15] dB), target,
MLP VV/VH, MLP VV/VH + season, L1-only, A3-g3 lr_D 5e-5, A3-g3 lr_D 2e-4 (same predictors as
eval_dev_ladder.py). True colour B4/B3/B2 and false colour B8/B4/B3, each band stretched with
fold 0's training p2-p98 window, identical for target and every model. Each tile is labelled
with its patch L1 (13 bands, normalised).

Verification (per selected patch): the stored X / y arrays are re-derived from the raw
SEN12MS GeoTIFFs listed in <split>_pairs.csv with the preparation formula (clip, map to
[-1, 1]); max abs difference must be < 1e-5. Band order is taken from the file (13 bands,
SEN12MS order B1..B12 with B8A after B8, = bands.ALL); soft physical checks: median B10
(cirrus) far below B2, NIR (B8) above red (B4) on vegetated pixels.

Files: reports/dev_pilot/panels/{inner_val,train}_{true,false}_colour.png,
panel_patches.csv / .json, verification.json; reports/dev_panels.txt.
"""
import csv
import json
import os

import numpy as np
import torch

import bands
import eval_dev_ladder as L
import eval_dev_pilot as E
import folds

N_SCENES = int(os.environ.get("N_SCENES", 2))
PANEL_DIR = os.path.join(E.OUT_DIR, "panels")
SAR_WIN = {"VV": (-25.0, 0.0), "VH": (-32.5, 0.0), "ratio": (0.0, 15.0)}
COLUMNS = ("MLP VV/VH", "MLP VV/VH + season", "L1-only", "A3-g3 lrD 5e-5", "A3-g3 lrD 2e-4")
VIEWS = {"true_colour": ("B4", "B3", "B2"), "false_colour": ("B8", "B4", "B3")}


def select(ds, n_scenes=N_SCENES):
    """Model-blind fixed rule; returns dataset positions."""
    scenes, seasons = np.asarray(ds.scenes), np.asarray(ds.seasons)
    pos = []
    for s in folds.SEASONS:
        sc = sorted(set(scenes[seasons == s]))
        if not sc:
            continue
        k = min(n_scenes, len(sc))
        for j in np.unique(np.linspace(0, len(sc) - 1, k).round().astype(int)):
            idx = np.flatnonzero(scenes == sc[j])
            pos.append(int(idx[len(idx) // 2]))
    return pos


def pairs_rows(split):
    with open(os.path.join(E.DATA_DIR, f"{split}_pairs.csv"), newline="") as f:
        return list(csv.DictReader(f))


def to_tanh(x, lo, hi):
    x = np.nan_to_num(x, nan=lo, posinf=hi, neginf=lo)
    return 2.0 * (np.clip(x, lo, hi) - lo) / (hi - lo + 1e-9) - 1.0


def verify(ds, pos, meta):
    """Raw GeoTIFF -> preparation formula vs stored arrays, for every selected patch."""
    try:
        import rasterio
    except ImportError:
        return {"status": "skipped: rasterio not installed"}
    with open(os.path.join(E.DATA_DIR, "S1_clip.json")) as f:
        s1c = json.load(f)
    with open(os.path.join(E.DATA_DIR, "S2_clip.json")) as f:
        s2c = {int(k): v for k, v in json.load(f).items()}
    out, b10_b2, nir_red = [], [], []
    for p, m in zip(pos, meta):
        rec = {"manifest_row": m["manifest_row"]}
        if not (os.path.exists(m["s1_path"]) and os.path.exists(m["s2_path"])):
            rec["status"] = "raw files not found"
            out.append(rec)
            continue
        x, y = ds.arrays(p)
        with rasterio.open(m["s1_path"]) as src:
            s1 = src.read().astype(np.float32)
            rec["s1_bands"], rec["s1_descriptions"] = src.count, list(src.descriptions)
        with rasterio.open(m["s2_path"]) as src:
            s2 = src.read().astype(np.float32)
            rec["s2_bands"], rec["s2_descriptions"] = src.count, list(src.descriptions)
        xs = np.stack([to_tanh(s1[0], *s1c["VV"]), to_tanh(s1[1], *s1c["VH"])], -1)
        ys = np.stack([to_tanh(s2[b], *s2c[b + 1]) for b in range(13)], -1)
        rec["max_abs_diff_X"] = float(np.abs(xs - x).max())
        rec["max_abs_diff_y"] = float(np.abs(ys - y).max())
        # Would a swapped band pair also match? (sensitivity of the check)
        sw = ys.copy()
        sw[..., [bands.ALL.index("B4"), bands.ALL.index("B8")]] = sw[..., [bands.ALL.index("B8"), bands.ALL.index("B4")]]
        rec["max_abs_diff_y_if_B4_B8_swapped"] = float(np.abs(sw - y).max())
        rec["status"] = "ok" if (rec["s2_bands"] == 13 and rec["s1_bands"] == 2
                                 and rec["max_abs_diff_X"] < 1e-5
                                 and rec["max_abs_diff_y"] < 1e-5) else "MISMATCH"
        dn = s2
        b10_b2.append(float(np.median(dn[bands.ALL.index("B10")]) / max(np.median(dn[bands.ALL.index("B2")]), 1.0)))
        red, nir = dn[bands.ALL.index("B4")], dn[bands.ALL.index("B8")]
        ndvi = (nir - red) / np.maximum(nir + red, 1.0)
        veg = ndvi > 0.4
        if veg.sum() > 100:
            nir_red.append(float(np.median(nir[veg] / np.maximum(red[veg], 1.0))))
        out.append(rec)
    checked = [r for r in out if r["status"] in ("ok", "MISMATCH")]
    return {"status": ("ok" if checked and all(r["status"] == "ok" for r in checked)
                       else "MISMATCH" if checked else "no raw files found"),
            "patches_checked": len(checked), "patches": out,
            "soft_checks": {"median_B10_over_B2": b10_b2,
                            "median_B8_over_B4_on_ndvi_gt_0.4": nir_red,
                            "expect": "B10/B2 well below 1 (cirrus band dark); B8/B4 > 1 on vegetation"}}


def u8(v, lo, hi):
    return np.clip((v - lo) / (hi - lo), 0, 1)


def render(img_norm, names, win, lo, hi):
    dn = lo + (img_norm + 1) * 0.5 * (hi - lo)
    return np.stack([u8(dn[..., bands.ALL.index(n)], *win[n]) for n in names], -1)


def sar_rgb(x):
    vv = -25.0 + (x[..., 0] + 1) * 0.5 * 25.0
    vh = -32.5 + (x[..., 1] + 1) * 0.5 * 32.5
    return np.stack([u8(vv, *SAR_WIN["VV"]), u8(vh, *SAR_WIN["VH"]),
                     u8(vv - vh, *SAR_WIN["ratio"])], -1)


def figure(rows, view, win, lo, hi, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = VIEWS[view]
    cols = ["SAR (VV, VH, VV-VH)", "target"] + list(COLUMNS)
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(1.9 * len(cols), 2.05 * len(rows) + 0.6),
                             squeeze=False)
    for i, r in enumerate(rows):
        tiles = [sar_rgb(r["x"]), render(r["y"], names, win, lo, hi)] + [
            render(r["pred"][c], names, win, lo, hi) for c in COLUMNS]
        labels = ["", ""] + [f"L1 {r['l1'][c]:.3f}" for c in COLUMNS]
        for j, (ax, t) in enumerate(zip(axes[i], tiles)):
            ax.imshow(t, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(cols[j], fontsize=8)
            if labels[j]:
                ax.text(0.02, 0.02, labels[j], transform=ax.transAxes, fontsize=6.5, color="white",
                        bbox=dict(facecolor="black", alpha=0.55, pad=1.2, lw=0))
        axes[i][0].set_ylabel(f"{r['scene']}\n{r['season']}, row {r['manifest_row']}", fontsize=6.5)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def main():
    from report_log import save_output
    save_output("dev_panels")
    os.makedirs(PANEL_DIR, exist_ok=True)
    device = torch.device(f"cuda:{os.environ.get('GPU_ID', 0)}" if torch.cuda.is_available()
                          else "cpu")
    st = L.load_stats()
    lo_t, hi_t, win = L.context(st, device)
    lo, hi = lo_t.cpu().numpy(), hi_t.cpu().numpy()
    pairing = L.check_networks()
    if not all(r["same_initial_weights"] and r["same_batch_order"] for r in pairing.values()):
        raise SystemExit("networks are not paired; stop")
    print(f"fold {E.FOLD}; device {device}; windows (fold-0 train p2-p98, DN) {win}")
    print(f"bands.ALL = {bands.ALL}; S2 clip per band from S2_clip.json; SAR windows {SAR_WIN}")

    pairs = {sp: pairs_rows(sp) for sp in ("train", "val", "test")}
    all_meta, verification = [], {}
    for role in ("inner_val", "train"):
        ds = folds.FoldDataset(E.FOLD, role, E.DATA_DIR)
        pos = select(ds)
        meta = []
        for p in pos:
            sp, row = ds.rows["source_split"][p], int(ds.rows["source_row"][p])
            pr = pairs[sp][row]
            meta.append({"role": role, "position": p, "manifest_row": int(ds.rows["manifest_row"][p]),
                         "source_split": sp, "source_row": row, "scene": ds.scenes[p],
                         "season": ds.seasons[p], "group": ds.groups[p],
                         "patch_id": pr["patch_id"], "s1_path": pr["s1_path"], "s2_path": pr["s2_path"]})
            scene = f"{pr['roi_group']}_{pr['season']}_{pr['roi_id']}"
            if scene != ds.scenes[p]:
                raise SystemExit(f"pairs CSV row {sp}/{row} is {scene}, manifest says {ds.scenes[p]}")
        all_meta += meta
        print(f"\n{role}: {len(pos)} patches selected (rule: {N_SCENES} evenly spaced scenes per "
              f"season, middle patch): " + ", ".join(f"{m['scene']}#{m['patch_id']}" for m in meta))
        verification[role] = verify(ds, pos, meta)
        print(f"  raw GeoTIFF check: {verification[role]['status']} "
              f"({verification[role].get('patches_checked', 0)} patches)")
        for r in verification[role].get("patches", []):
            if "max_abs_diff_y" in r:
                print(f"    row {r['manifest_row']}: X diff {r['max_abs_diff_X']:.2e}, y diff "
                      f"{r['max_abs_diff_y']:.2e} (B4/B8 swapped would give "
                      f"{r['max_abs_diff_y_if_B4_B8_swapped']:.3f}); S2 bands {r['s2_bands']}")
        sc = verification[role].get("soft_checks")
        if sc:
            print(f"  soft: median B10/B2 {np.round(sc['median_B10_over_B2'], 3).tolist()}; "
                  f"B8/B4 on vegetation {np.round(sc['median_B8_over_B4_on_ndvi_gt_0.4'], 2).tolist()}")

        preds = L.predictors(ds, device, st)
        rows = []
        with torch.no_grad():
            for p, m in zip(pos, meta):
                x, y = ds.arrays(p)
                xt = torch.from_numpy(np.ascontiguousarray(x[None])).to(device)
                rec = {"x": x, "y": y, "pred": {}, "l1": {}, **m}
                for c in COLUMNS:
                    out = preds[c](xt, [p]).float().cpu().numpy()[0]
                    rec["pred"][c] = out
                    rec["l1"][c] = float(np.abs(out - y).mean())
                rows.append(rec)
                m["l1"] = rec["l1"]
        for view in VIEWS:
            path = os.path.join(PANEL_DIR, f"{role}_{view}.png")
            figure(rows, view, win, lo, hi,
                   f"fold {E.FOLD} {role} ({'never trained on' if role == 'inner_val' else 'seen in training'}), "
                   f"{view.replace('_', ' ')} {'/'.join(VIEWS[view])}, fold-0 training p2-p98 stretch; "
                   f"fixed model-blind selection", path)
            print(f"  wrote {path}")

    with open(os.path.join(PANEL_DIR, "panel_patches.json"), "w") as f:
        json.dump(all_meta, f, indent=2)
    with open(os.path.join(PANEL_DIR, "panel_patches.csv"), "w", newline="") as f:
        keys = [k for k in all_meta[0] if k != "l1"] + [f"l1_{c}" for c in COLUMNS]
        w = csv.writer(f)
        w.writerow(keys)
        for m in all_meta:
            w.writerow([m[k] for k in keys if not k.startswith("l1_")] + [round(m["l1"][c], 5) for c in COLUMNS])
    with open(os.path.join(PANEL_DIR, "verification.json"), "w") as f:
        json.dump(verification, f, indent=2)
    bad = [r for r, v in verification.items() if v["status"] == "MISMATCH"]
    print(f"\nverification: {({r: v['status'] for r, v in verification.items()})}")
    if bad:
        raise SystemExit(f"raw GeoTIFF mismatch in {bad}: do not use these panels")


if __name__ == "__main__":
    main()
