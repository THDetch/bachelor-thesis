"""Learning curves of the 30 pixelwise-MLP fits (from baselines_cv/mlp_fits.json).

One panel per outer fold, inner-validation L1 (solid) and training L1 (dashed) after each
pass, both variants, three seeds each; the selected pass is marked. Numpy/matplotlib only.
Writes reports/mlp_curves.png, reports/mlp_curves.csv and reports/plot_mlp_curves.txt.
"""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FITS = os.environ.get("MLP_FITS", os.path.join(HERE, "baselines_cv", "mlp_fits.json"))
COLOURS = {"sar": "#257de0", "sar_season": "#f47230"}
LABELS = {"sar": "VV/VH", "sar_season": "VV/VH + season"}


def parse(name):
    # mlp_<variant>_f<k>_s<seed>
    body = name[len("mlp_"):]
    variant, fold, seed = body.rsplit("_", 2)
    return variant, int(fold[1:]), int(seed[1:])


def main():
    from report_log import REPORTS_DIR, save_output
    save_output("plot_mlp_curves")
    with open(FITS) as f:
        fits = json.load(f)["fits"]

    folds = sorted({parse(n)[1] for n in fits})
    fig, axes = plt.subplots(1, len(folds), figsize=(4.2 * len(folds), 3.8), squeeze=False)
    rows = []
    for ax, k in zip(axes[0], folds):
        for name in sorted(fits):
            variant, fold, seed = parse(name)
            if fold != k:
                continue
            r = fits[name]
            val, tr = r["val_curve"], r["train_curve"]
            x = range(1, len(val) + 1)
            c = COLOURS[variant]
            ax.plot(x, val, color=c, lw=2, label=f"{LABELS[variant]}, inner val" if seed == 42 else None)
            ax.plot(x, tr, color=c, lw=1.2, ls="--", label=f"{LABELS[variant]}, train" if seed == 42 else None)
            b = r["best_pass"]
            ax.plot([b], [val[b - 1]], "o", color=c, ms=8, mec="white", mew=2)
            for p, (v, t) in enumerate(zip(val, tr), 1):
                rows.append(dict(variant=variant, fold=fold, seed=seed, pass_=p,
                                 inner_val_l1=v, train_l1=t, selected=int(p == b)))
            print(f"f{fold} {variant:<10s} s{seed}: best pass {b} of {len(val)}, "
                  f"val {min(val):.4f}, train after pass 1 {tr[0]:.4f} -> last {tr[-1]:.4f}, "
                  f"gap val-train at best {val[b - 1] - tr[b - 1]:+.4f}")
        ax.set_title(f"fold {k}")
        ax.set_xlabel("pass over training pixels")
        ax.grid(alpha=0.3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0][0].set_ylabel("L1 (normalised, 13 bands)")
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle("Pixelwise MLP: L1 after each pass (3 seeds per variant; dot = selected pass)")
    fig.tight_layout()
    png = os.path.join(REPORTS_DIR, "mlp_curves.png")
    fig.savefig(png, dpi=150)
    with open(os.path.join(REPORTS_DIR, "mlp_curves.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {png} and mlp_curves.csv")


if __name__ == "__main__":
    main()
