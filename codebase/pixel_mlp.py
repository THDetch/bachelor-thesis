"""Pixelwise SAR baseline: an MLP that sees only VV/VH (and optionally the season) at one pixel.

Settings fixed 2026-12-20 (reframed_paper_plan.md 4.1 and change log); do not tune them:
  architecture   3 hidden layers x 64 units, ReLU, 13 outputs, tanh output (same [-1, 1]
                 range and normalisation as the U-Net's inputs and targets)
  variants       "sar": normalised VV, VH; "sar_season": VV, VH + 4 one-hot season flags
  loss           L1, mean over pixels and the 13 bands
  optimiser      Adam, lr 1e-3, batch 4,096 pixels, training pixels reshuffled every pass
  budget         at most 20 passes over the fold's training-pixel sample
  selection      weights of the pass with the lowest mean inner-validation L1 over all 13
                 bands (first minimum); stop after 3 consecutive passes without a strictly
                 lower value. A fit whose best pass is pass 20 is flagged "still improving at
                 the limit" and is NOT extended.
  seeds          42, 43, 44 (weight init and shuffle order)
  data           geo_folds/pixel_sample_{X,y}.npy (1,000 fixed pixels per patch). Per outer
                 fold k: role "train" pixels for fitting, role "inner_val" pixels for selection.
                 The outer test fold is never loaded. Same pixels for every seed and variant.

Files in OUT_DIR (default codebase/baselines_cv/):
  mlp_<variant>_f<k>_s<seed>.npz   weights (+ settings), small enough to commit
  mlp_fits.csv                     one row per fit: passes, best pass, inner-val L1, flag
  mlp_fits.json                    settings and per-pass train / inner-val curves
plus reports/fit_pixel_mlp.txt.

    python pixel_mlp.py                         # all 5 folds x 2 variants x 3 seeds (30 fits)
    FOLDS=0 SEEDS=42 python pixel_mlp.py        # a subset; results merge into the files

For evaluation: model, meta = load_npz(path); predict(model, meta, x, seasons).
"""

import csv
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import folds  # noqa: E402

PIXEL_DIR = os.environ.get("PIXEL_DIR", os.path.join(HERE, "geo_folds"))
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(HERE, "baselines_cv"))
VARIANTS = ("sar", "sar_season")
SETTINGS = {"hidden": 64, "depth": 3, "activation": "relu", "output": "tanh", "n_out": 13,
            "loss": "l1", "optimizer": "adam", "lr": 1e-3, "batch": 4096, "max_passes": 20,
            "patience": 3, "selection": "lowest mean inner-val L1 over 13 bands, first minimum",
            "seeds": [42, 43, 44]}
EVAL_CHUNK = 1 << 18


def n_inputs(variant):
    return 2 if variant == "sar" else 2 + len(folds.SEASONS)


def build(variant):
    import torch.nn as nn
    layers, d = [], n_inputs(variant)
    for _ in range(SETTINGS["depth"]):
        layers += [nn.Linear(d, SETTINGS["hidden"]), nn.ReLU()]
        d = SETTINGS["hidden"]
    layers += [nn.Linear(d, SETTINGS["n_out"]), nn.Tanh()]
    return nn.Sequential(*layers)


def features(x, season_code, variant):
    """x: (n, 2) tensor of normalised VV, VH; season_code: (n,) int tensor."""
    import torch
    if variant == "sar":
        return x
    onehot = torch.nn.functional.one_hot(season_code.long(), len(folds.SEASONS)).to(x.dtype)
    return torch.cat([x, onehot], 1)


def stop_state(curve, patience=None, max_passes=None):
    """curve: inner-val L1 after passes 1..n. Returns (best pass, stop now, still improving).

    best = first minimum (an equal value is not an improvement); stop when `patience` passes
    have followed the best, or at max_passes; still improving = the limit's last pass is best.
    """
    patience = SETTINGS["patience"] if patience is None else patience
    max_passes = SETTINGS["max_passes"] if max_passes is None else max_passes
    best = int(np.argmin(curve)) + 1
    n = len(curve)
    stop = n - best >= patience or n >= max_passes
    return best, stop, bool(n >= max_passes and best == n)


def mean_l1(model, x, y, s, variant):
    import torch
    tot = 0.0
    with torch.no_grad():
        for i in range(0, len(x), EVAL_CHUNK):
            p = model(features(x[i:i + EVAL_CHUNK], s[i:i + EVAL_CHUNK], variant))
            tot += float((p - y[i:i + EVAL_CHUNK]).abs().sum(dtype=torch.float64))
    return tot / (len(x) * y.shape[1])


def fit(train, val, variant, seed, device, on_pass=None):
    """train / val: (x, y, season_code) tensors on device. Returns weights and curves.

    on_pass(pass, model, inner_val_l1, perm), if given, is called after every pass (tests
    use it to check selection and reshuffling); it must not modify the model."""
    import torch
    torch.manual_seed(seed)
    model = build(variant).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=SETTINGS["lr"])
    gen = torch.Generator().manual_seed(seed)
    xt, yt, st = train
    n, bs = len(xt), SETTINGS["batch"]
    val_curve, train_curve, best_state = [], [], None
    for p in range(1, SETTINGS["max_passes"] + 1):
        perm = torch.randperm(n, generator=gen).to(device)
        model.train()
        run = 0.0
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            loss = (model(features(xt[b], st[b], variant)) - yt[b]).abs().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run += float(loss) * len(b)
        model.eval()
        train_curve.append(run / n)
        val_curve.append(mean_l1(model, *val, variant))
        if on_pass is not None:
            on_pass(p, model, val_curve[-1], perm)
        best, stop, still = stop_state(val_curve)
        if best == p:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if stop:
            break
    model.load_state_dict(best_state)
    return model.cpu(), {"val_curve": val_curve, "train_curve": train_curve, "best_pass": best,
                         "passes_run": len(val_curve), "still_improving_at_limit": still,
                         "best_inner_val_l1": val_curve[best - 1]}


def save_npz(model, path, meta):
    arrays = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    np.savez(path, meta=json.dumps(meta), **{k.replace(".", "__"): v for k, v in arrays.items()})


def load_npz(path):
    """(model on CPU in eval mode, meta dict)."""
    import torch
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    model = build(meta["variant"])
    model.load_state_dict({k.replace("__", "."): torch.from_numpy(z[k]) for k in z.files
                           if k != "meta"})
    return model.eval(), meta


def predict(model, meta, x, seasons, device="cpu"):
    """x: (..., 2) normalised VV/VH (e.g. (N, H, W, 2)); seasons: one name, or one per leading
    item. Returns (..., 13) normalised predictions as float32 numpy."""
    import torch
    x = np.asarray(x, dtype=np.float32)
    flat = x.reshape(-1, x.shape[-1])
    per_item = int(np.prod(x.shape[1:-1])) if x.ndim > 2 else 1
    if isinstance(seasons, str):
        code = np.full(len(flat), folds.SEASONS.index(seasons))
    else:
        code = np.repeat([folds.SEASONS.index(s) for s in seasons], per_item)
    model = model.to(device)
    out = np.empty((len(flat), SETTINGS["n_out"]), np.float32)
    with torch.no_grad():
        for i in range(0, len(flat), EVAL_CHUNK):
            xi = torch.from_numpy(flat[i:i + EVAL_CHUNK]).to(device)
            si = torch.from_numpy(code[i:i + EVAL_CHUNK]).to(device)
            out[i:i + EVAL_CHUNK] = model(features(xi, si, meta["variant"])).cpu().numpy()
    return out.reshape(x.shape[:-1] + (SETTINGS["n_out"],))


def load_role(fold, role, PX, PY, device):
    import torch
    m = folds.manifest()
    keep = folds.mask(fold, role)
    rows = np.flatnonzero(keep)
    px = PX.shape[1]
    x = torch.from_numpy(np.asarray(PX[keep], dtype=np.float32).reshape(-1, PX.shape[2]))
    y = torch.from_numpy(np.asarray(PY[keep], dtype=np.float32).reshape(-1, PY.shape[2]))
    code = np.repeat([folds.SEASONS.index(s) for s in m["season"][keep]], px)
    s = torch.from_numpy(code.astype(np.int64))
    digest = hashlib.sha1(rows.astype(np.int64).tobytes()).hexdigest()
    return (x.to(device), y.to(device), s.to(device)), len(rows), digest


def _merge(path_csv, path_json, rows, curves):
    key = lambda r: (r["variant"], int(r["fold"]), int(r["seed"]))          # noqa: E731
    old_rows, old_curves = [], {}
    if os.path.isfile(path_csv):
        with open(path_csv, newline="") as f:
            old_rows = [r for r in csv.DictReader(f)]
    if os.path.isfile(path_json):
        with open(path_json) as f:
            old_curves = json.load(f).get("fits", {})
    new_keys = {key(r) for r in rows}
    merged = [r for r in old_rows if key(r) not in new_keys] + rows
    merged.sort(key=key)
    with open(path_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(merged)
    old_curves.update(curves)
    with open(path_json, "w") as f:
        json.dump({"settings": SETTINGS, "fits": dict(sorted(old_curves.items()))}, f, indent=2)


def main():
    import torch
    with open(os.path.join(PIXEL_DIR, "pixel_sample.json")) as f:
        meta = json.load(f)
    if meta["manifest_sha256"] != folds.manifest_sha256():
        raise SystemExit("pixel sample was built from another manifest; rebuild it")
    PX = np.load(os.path.join(PIXEL_DIR, "pixel_sample_X.npy"), mmap_mode="r")
    PY = np.load(os.path.join(PIXEL_DIR, "pixel_sample_y.npy"), mmap_mode="r")
    if len(PX) != len(folds.manifest()["fold"]):
        raise SystemExit("pixel sample and manifest differ in length")
    device = torch.device(f"cuda:{os.environ.get('GPU_ID', 0)}" if torch.cuda.is_available()
                          else "cpu")
    fold_list = [int(v) for v in os.environ.get("FOLDS", "0,1,2,3,4").split(",")]
    seeds = [int(v) for v in os.environ.get("SEEDS", "42,43,44").split(",")]
    variants = os.environ.get("VARIANTS", ",".join(VARIANTS)).split(",")
    if not set(seeds) <= set(SETTINGS["seeds"]) or not set(variants) <= set(VARIANTS):
        raise SystemExit(f"seeds must be within {SETTINGS['seeds']}, variants within {VARIANTS}")
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"device {device}; settings {json.dumps(SETTINGS)}")
    print(f"pixel sample: {meta['px_per_patch']} px per patch, seed {meta['seed']}\n")
    rows, curves = [], {}
    for k in fold_list:
        tr, n_tr, h_tr = load_role(k, "train", PX, PY, device)
        va, n_va, h_va = load_role(k, "inner_val", PX, PY, device)
        print(f"outer {k}: train {n_tr} patches / {len(tr[0]):,} px, inner_val {n_va} / "
              f"{len(va[0]):,} px")
        for variant in variants:
            for seed in seeds:
                t0 = time.time()
                model, res = fit(tr, va, variant, seed, device)
                name = f"mlp_{variant}_f{k}_s{seed}"
                fit_meta = {"variant": variant, "fold": k, "seed": seed, "settings": SETTINGS,
                            "train_rows_sha1": h_tr, "inner_val_rows_sha1": h_va,
                            "pixel_seed": meta["seed"], "px_per_patch": meta["px_per_patch"],
                            "manifest_sha256": folds.manifest_sha256(), **res}
                save_npz(model, os.path.join(OUT_DIR, name + ".npz"), fit_meta)
                rows.append({"variant": variant, "fold": k, "seed": seed,
                             "passes_run": res["passes_run"], "best_pass": res["best_pass"],
                             "best_inner_val_l1": round(res["best_inner_val_l1"], 6),
                             "final_train_l1": round(res["train_curve"][-1], 6),
                             "still_improving_at_limit": int(res["still_improving_at_limit"]),
                             "train_pixels": len(tr[0]), "inner_val_pixels": len(va[0]),
                             "seconds": round(time.time() - t0, 1)})
                curves[name] = {k2: res[k2] for k2 in ("val_curve", "train_curve", "best_pass",
                                                       "passes_run", "still_improving_at_limit")}
                flag = (f"  FLAG: still improving at the {SETTINGS['max_passes']}-pass limit "
                        "(not extended)") \
                    if res["still_improving_at_limit"] else ""
                print(f"  {name}: best pass {res['best_pass']} of {res['passes_run']}, inner-val "
                      f"L1 {res['best_inner_val_l1']:.5f}, {time.time() - t0:.0f} s{flag}")
        del tr, va
        if device.type == "cuda":
            torch.cuda.empty_cache()
    _merge(os.path.join(OUT_DIR, "mlp_fits.csv"), os.path.join(OUT_DIR, "mlp_fits.json"),
           rows, curves)
    flagged = [r for r in rows if r["still_improving_at_limit"]]
    print(f"\n{len(rows)} fits; flagged still improving at the limit: {len(flagged)}"
          + "".join(f"\n  {r['variant']} fold {r['fold']} seed {r['seed']}" for r in flagged))


if __name__ == "__main__":
    from report_log import save_output
    save_output("fit_pixel_mlp")
    main()
