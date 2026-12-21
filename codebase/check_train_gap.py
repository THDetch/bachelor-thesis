"""Measurement check of the train / inner-validation L1 gap in the two lr_D pilot runs.

The training curve `train_G_L1_raw` is an online average: computed in train() mode
(BatchNorm uses batch statistics), on each batch before that batch's G update, with weights
changing over the epoch. `val_L1` is computed after the epoch with the epoch-end weights in
eval() mode (BatchNorm running statistics). This script removes those differences: it scores
each run's FINAL generator on
  - a fixed training-patch sample of fold 0 (N_PER_SEASON per season, evenly spaced within
    each season in manifest order; no RNG), and
  - all of fold 0's inner_val patches,
with the training script's own L1 (torch.nn.L1Loss on normalised [-1, 1] values, 13 bands,
batch 16, weighted by batch size), in eval() mode and, for reference, in train() mode
(BatchNorm batch statistics; running statistics are restored afterwards and checked).
Fold 0's outer-test patches are never loaded. No settings or checkpoints are changed.

Outputs: reports/dev_pilot/train_gap.json, reports/dev_pilot/train_gap.csv,
reports/check_train_gap.txt.
"""
import copy
import csv
import json
import os
import sys

import numpy as np
import torch

import eval_dev_pilot as E
import folds

N_PER_SEASON = int(os.environ.get("N_PER_SEASON", 640))   # 2,560 = size of inner_val
BATCH = 16                                                 # training batch size
SEASONS = ("spring", "summer", "fall", "winter")


def train_sample_positions(ds, n_per_season):
    seasons = np.asarray(ds.seasons)
    pos = []
    for s in SEASONS:
        idx = np.flatnonzero(seasons == s)
        if len(idx) == 0:
            continue
        k = min(n_per_season, len(idx))
        pick = np.unique(np.linspace(0, len(idx) - 1, k).round().astype(int))
        pos.extend(idx[pick].tolist())
    return np.asarray(sorted(pos))


def l1_by_patch(net, ds, positions, device):
    """Per-patch mean |pred - target| over all pixels and 13 bands (normalised units), in
    the network's current mode; batches of BATCH in the given order."""
    crit = torch.nn.L1Loss(reduction="none")
    out = np.empty(len(positions))
    with torch.no_grad():
        for a in range(0, len(positions), BATCH):
            idx = positions[a:a + BATCH]
            xs, ys = zip(*(ds.arrays(int(i)) for i in idx))
            x = torch.from_numpy(np.stack(xs)).to(device)
            y = torch.from_numpy(np.stack(ys)).to(device)
            out[a:a + len(idx)] = crit(net(x), y).mean(dim=(1, 2, 3)).double().cpu().numpy()
    return out


def score_both_modes(net, ds, positions, device):
    res = {"eval": l1_by_patch(net.eval(), ds, positions, device)}
    saved = copy.deepcopy(net.state_dict())
    res["train"] = l1_by_patch(net.train(), ds, positions, device)
    net.load_state_dict(saved)
    after = net.state_dict()
    if not all(torch.equal(saved[k], after[k]) for k in saved):
        raise RuntimeError("BatchNorm running statistics were not restored")
    net.eval()
    return res


def main():
    from report_log import save_output
    save_output("check_train_gap")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tr = folds.FoldDataset(E.FOLD, "train", E.DATA_DIR)
    va = folds.FoldDataset(E.FOLD, "inner_val", E.DATA_DIR)
    test_rows = set(np.flatnonzero(folds.mask(E.FOLD, "test")).tolist())
    tr_rows = np.asarray(tr.rows["manifest_row"])
    va_rows = np.asarray(va.rows["manifest_row"])

    pos_tr = train_sample_positions(tr, N_PER_SEASON)
    pos_va = np.arange(len(va))
    sel_tr_rows = set(tr_rows[pos_tr].tolist())
    assert not sel_tr_rows & test_rows, "training sample touches outer test"
    assert not sel_tr_rows & set(va_rows.tolist()), "training sample touches inner_val"
    tr_seasons = np.asarray(tr.seasons)[pos_tr]
    va_seasons = np.asarray(va.seasons)
    print(f"fold {E.FOLD}; device {device}; batch {BATCH}; L1 = torch.nn.L1Loss, normalised [-1, 1], 13 bands")
    print(f"training sample: {len(pos_tr)} of {len(tr)} train patches "
          f"({', '.join(f'{s} {int((tr_seasons == s).sum())}' for s in SEASONS)}), "
          f"{len(set(np.asarray(tr.scenes)[pos_tr]))} of {len(set(tr.scenes))} scenes")
    print(f"inner_val: all {len(va)} patches, {len(set(va.scenes))} scenes\n")

    out = {"fold": E.FOLD, "batch": BATCH, "n_per_season": N_PER_SEASON,
           "train_sample_manifest_rows": sorted(int(r) for r in sel_tr_rows),
           "runs": {}}
    csv_rows = []
    for label, name, _ in E.RUNS:
        run_dir = os.path.join(E.DEV_ROOT, name, "pix2pix")
        net = E.load_generator(run_dir, device)
        h = E.read_history(run_dir)
        hist_val, hist_train = float(h["val_L1"][-1]), float(h["train_G_L1_raw"][-1])
        s_tr = score_both_modes(net, tr, pos_tr, device)
        s_va = score_both_modes(net, va, pos_va, device)
        out.setdefault("per_patch", {})[name] = {
            "train_sample_eval": s_tr["eval"].tolist(), "inner_val_eval": s_va["eval"].tolist()}
        r = {"history_final_val_L1": hist_val, "history_final_train_G_L1_raw_online": hist_train,
             "history_final_step": int(float(h["step"][-1]))}
        for set_name, s, seas in (("train_sample", s_tr, tr_seasons), ("inner_val", s_va, va_seasons)):
            for mode in ("eval", "train"):
                v = s[mode]
                r[f"{set_name}_{mode}"] = float(v.mean())
                r[f"{set_name}_{mode}_by_season"] = {x: float(v[seas == x].mean())
                                                     for x in SEASONS if (seas == x).any()}
        r["reproduces_history_val"] = abs(r["inner_val_eval"] - hist_val) < 1e-4
        r["gap_eval_mode"] = r["inner_val_eval"] - r["train_sample_eval"]
        r["gap_history"] = hist_val - hist_train
        out["runs"][name] = r
        csv_rows.append({"run": name, "label": label,
                         **{k: v for k, v in r.items() if not isinstance(v, dict)}})

        print(f"=== {label}  ({run_dir})")
        print(f"  history, final epoch (step {r['history_final_step']}): online train {hist_train:.5f}, "
              f"val {hist_val:.5f}, gap {r['gap_history']:+.5f}")
        print(f"  final weights, eval():  train sample {r['train_sample_eval']:.5f}, "
              f"inner_val {r['inner_val_eval']:.5f}, gap {r['gap_eval_mode']:+.5f}")
        print(f"  final weights, train(): train sample {r['train_sample_train']:.5f}, "
              f"inner_val {r['inner_val_train']:.5f}")
        print(f"  inner_val eval() reproduces history val_L1 (|diff| < 1e-4): "
              f"{r['reproduces_history_val']} ({r['inner_val_eval'] - hist_val:+.2e})")
        print("  by season, eval(): " + "; ".join(
            f"{x} train {r['train_sample_eval_by_season'].get(x, float('nan')):.4f} / "
            f"val {r['inner_val_eval_by_season'].get(x, float('nan')):.4f}" for x in SEASONS) + "\n")

    os.makedirs(E.OUT_DIR, exist_ok=True)
    with open(os.path.join(E.OUT_DIR, "train_gap.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(E.OUT_DIR, "train_gap.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"wrote {os.path.join(E.OUT_DIR, 'train_gap.json')} and train_gap.csv")


if __name__ == "__main__":
    sys.exit(main())
