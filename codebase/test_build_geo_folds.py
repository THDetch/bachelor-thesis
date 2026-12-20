"""Known-answer smoke test of build_geo_folds.py on synthetic SEN12MS GeoTIFFs.

Builds a fake SEN12MS tree (100 scenes, 25 per season, 3x3 patches of 2.56 km with 50% overlap,
like SEN12MS) in a temporary folder, with planted cases whose answer is known:

  A  spring_1 ~ fall_1      shifted 500 m, 500 m          linked, 64 patch pairs, max frac 0.6475
  B  summer_2 ~ winter_2 ~ fall_2   4 km steps          one group of 3; summer_2-fall_2 not linked
  C  spring_3 | summer_3    5 m shared strip              NOT linked (below 10 m), distance 0
  D  winter_4 ~ spring_4    50 m shared strip             linked, thickness 50 m
  E  fall_6 ~ winter_6      UTM 32N vs 33N, same ground   linked across CRS
  F  summer_7 | fall_7      2 km gap                      NOT linked, distance 2000 m
  G  spring_5 ~ fall_5      overlap only on UNselected patches   linked, 0 selected pairs

Runs the builder twice (second run from the header cache) and checks the files it writes.
Nothing is written to codebase/reports except this test's own log.

    python test_build_geo_folds.py
    KEEP=1 python test_build_geo_folds.py     # keep the temporary folder
"""

import csv
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform

HERE = os.path.dirname(os.path.abspath(__file__))
SEASONS = {"spring": "ROIs1158", "summer": "ROIs1868", "fall": "ROIs1970", "winter": "ROIs2017"}
PER_SEASON = 25
PATCH, STRIDE = 2560.0, 1280.0
DEFAULT_ORDER = [1, 2, 4, 5, 7, 8, 3, 6, 9]      # columns 0-1 first: col 2 never selected
results = []


def ok(name, cond, info=""):
    results.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({info})" if info else ""))


def scene_layout():
    """name -> (epsg, x0, y0 top-left, selection order, n selected)."""
    lay = {}
    for si, season in enumerate(SEASONS):
        for k in range(1, PER_SEASON + 1):
            i = si * PER_SEASON + k - 1
            lay[f"{season}_{k}"] = [32632, 200000.0 + (i % 10) * 60000.0,
                                    5000000.0 + (i // 10) * 60000.0, DEFAULT_ORDER, 2 + i % 5]

    def at(name, ref, dx, dy=0.0):
        lay[name][1:3] = [lay[ref][1] + dx, lay[ref][2] + dy]

    at("fall_1", "spring_1", 500, -500)
    at("winter_2", "summer_2", 4000)
    at("fall_2", "summer_2", 8000)
    at("summer_3", "spring_3", 5120 - 5)
    at("spring_4", "winter_4", 5120 - 50)
    at("fall_7", "summer_7", 5120 + 2000)
    at("fall_5", "spring_5", 4120)
    lay["fall_5"][3] = [2, 3, 5, 6, 8, 9]             # columns 1-2: col 0 never selected
    (x32,), (y32,) = transform("EPSG:4326", "EPSG:32632", [11.99], [52.0])
    (x33,), (y33,) = transform("EPSG:4326", "EPSG:32633", [11.99], [52.0])
    lay["fall_6"][:3] = [32632, x32, y32]
    lay["winter_6"][:3] = [32633, x33 + 1000, y33 - 1000]
    return lay


def build(tmp):
    root, data = os.path.join(tmp, "SEN12MS"), os.path.join(tmp, "data")
    os.makedirs(data)
    lay = scene_layout()
    zeros = np.zeros((1, 256, 256), np.uint8)
    rng = np.random.default_rng(0)
    split_rows = {"train": [], "val": [], "test": []}
    for name, (epsg, x0, y0, order, n) in lay.items():
        season, sid = name.split("_")
        roi = SEASONS[season]
        for kind in ("s1", "lc"):
            os.makedirs(os.path.join(root, f"{roi}_{season}_{kind}", f"{kind}_{sid}"), exist_ok=True)
        idx = list(SEASONS).index(season) * PER_SEASON + int(sid) - 1
        split = "val" if idx % 10 == 8 else "test" if idx % 10 == 9 else "train"
        for pid in range(1, 10):
            r, c = divmod(pid - 1, 3)
            tr = from_origin(x0 + c * STRIDE, y0 - r * STRIDE, 10, 10)
            p = os.path.join(root, f"{roi}_{season}_s1", f"s1_{sid}",
                             f"{roi}_{season}_s1_{sid}_p{pid}.tif")
            with rasterio.open(p, "w", driver="GTiff", height=256, width=256, count=1,
                               dtype="uint8", crs=f"EPSG:{epsg}", transform=tr,
                               compress="deflate") as dst:
                dst.write(zeros)
            if pid in order[:n]:
                lc = os.path.join(root, f"{roi}_{season}_lc", f"lc_{sid}",
                                  f"{roi}_{season}_lc_{sid}_p{pid}.tif")
                with rasterio.open(lc, "w", driver="GTiff", height=8, width=8, count=1,
                                   dtype="uint16", crs=f"EPSG:{epsg}", transform=tr) as dst:
                    dst.write(np.full((1, 8, 8), 1 + idx % 17, np.uint16))
                split_rows[split].append([split, roi, season, sid, pid, p,
                                          p.replace("_s1", "_s2")])
    for sp, rows in split_rows.items():
        with open(os.path.join(data, f"{sp}_pairs.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["split", "roi_group", "season", "roi_id", "patch_id", "s1_path",
                        "s2_path"])
            w.writerows(rows)
        np.save(os.path.join(data, f"y_{sp}.npy"),
                rng.uniform(-1, 1, (len(rows), 4, 4, 13)).astype(np.float32))
    shutil.copy(os.path.join(HERE, "dataset_all_seasons_scenesplit", "S2_clip.json"), data)
    return root, data, sum(len(v) for v in split_rows.values())


def run(tmp, root, data):
    env = dict(os.environ, SEN12MS_DIR=root, DATA_DIR=data, OUT_DIR=os.path.join(tmp, "out"),
               REPORTS_DIR=os.path.join(tmp, "reports"), NUM_WORKERS="2")
    p = subprocess.run([sys.executable, os.path.join(HERE, "build_geo_folds.py")], env=env,
                       capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def read_csv(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", newline="") as f:
        return list(csv.DictReader(f))


def main():
    tmp = tempfile.mkdtemp(prefix="geo_folds_test_")
    try:
        print(f"temporary folder: {tmp}")
        root, data, n_sel = build(tmp)
        out = os.path.join(tmp, "out")
        code, log = run(tmp, root, data)
        if code != 0:
            print(log[-4000:])
        ok("builder exits 0", code == 0)
        a = json.load(open(os.path.join(out, "assertions.json")))
        ok("builder assertions all pass", a["all_passed"],
           ", ".join(c["name"] for c in a["checks"] if not c["passed"]))

        expected = {"assertions.json", "summary.json", "patch_footprints.csv.gz",
                    "patch_overlaps.csv.gz", "scene_pairs.csv", "groups.csv",
                    "fold_manifest.csv", "fold_composition.csv", "nearby_pairs.csv"}
        ok("all deliverable files written", expected <= set(os.listdir(out)),
           str(sorted(expected - set(os.listdir(out)))))
        ok("readable report written",
           os.path.isfile(os.path.join(tmp, "reports", "build_geo_folds.txt")))

        fp = read_csv(os.path.join(out, "patch_footprints.csv.gz"))
        ok("footprints cover all patches, selected flag right",
           len(fp) == 900 and sum(int(r["selected"]) for r in fp) == n_sel,
           f"{len(fp)} rows, {n_sel} selected")

        grp = {r["scene"]: r["group"] for r in read_csv(os.path.join(out, "groups.csv"))}
        S = lambda n: f"{SEASONS[n.split('_')[0]]}_{n}"          # noqa: E731
        same = [("spring_1", "fall_1"), ("summer_2", "winter_2"), ("winter_2", "fall_2"),
                ("summer_2", "fall_2"), ("winter_4", "spring_4"), ("fall_6", "winter_6"),
                ("spring_5", "fall_5")]
        diff = [("spring_3", "summer_3"), ("summer_7", "fall_7"), ("spring_1", "summer_2")]
        ok("planted overlaps share a group", all(grp[S(a)] == grp[S(b)] for a, b in same))
        ok("touching / nearby scenes stay separate", all(grp[S(a)] != grp[S(b)] for a, b in diff))
        ok("100 scenes in 94 groups", len(grp) == 100 and len(set(grp.values())) == 94,
           f"{len(set(grp.values()))} groups")

        pairs = {(r["scene_a"], r["scene_b"]): r for r in read_csv(os.path.join(out,
                                                                                "scene_pairs.csv"))}

        def pair(a, b):
            return pairs.get((S(a), S(b))) or pairs.get((S(b), S(a)))

        p = pair("spring_1", "fall_1")
        ok("A: 64 overlapping patch pairs, max fraction 0.6475",
           p["linked"] == "1" and int(p["patch_pairs"]) == 64
           and abs(float(p["max_fraction"]) - (2060 / 2560) ** 2) < 1e-4,
           f"{p['patch_pairs']} pairs, {p['max_fraction']}")
        p = pair("summer_2", "fall_2")
        ok("B: chain ends not linked directly, 2,880 m apart",
           p["linked"] == "0" and abs(float(p["min_distance_m"]) - 2880) < 1, p["min_distance_m"])
        p = pair("spring_3", "summer_3")
        ok("C: 5 m strip below tolerance, distance 0",
           p["linked"] == "0" and abs(float(p["max_thickness_m"]) - 5) < 0.01
           and float(p["min_distance_m"]) == 0, f"thickness {p['max_thickness_m']}")
        p = pair("winter_4", "spring_4")
        ok("D: 50 m strip linked", p["linked"] == "1"
           and abs(float(p["max_thickness_m"]) - 50) < 0.01, f"thickness {p['max_thickness_m']}")
        p = pair("fall_6", "winter_6")
        ok("E: overlap across UTM zones found", p["linked"] == "1"
           and 0.5 < float(p["max_fraction"]) < 0.85, f"max fraction {p['max_fraction']}")
        p = pair("summer_7", "fall_7")
        ok("F: 2 km gap not linked, distance 2000 m",
           p["linked"] == "0" and abs(float(p["min_distance_m"]) - 2000) < 1, p["min_distance_m"])
        p = pair("spring_5", "fall_5")
        ok("G: overlap through unselected patches only", p["linked"] == "1"
           and int(p["patch_pairs_selected"]) == 0 and int(p["selected_a"]) == 0
           and int(p["selected_b"]) == 0, f"{p['patch_pairs']} pairs")

        man = read_csv(os.path.join(out, "fold_manifest.csv"))
        ok("manifest has every selected patch once",
           len(man) == n_sel and len({(r["scene"], r["patch"]) for r in man}) == n_sel)
        folds = {}
        for r in man:
            folds.setdefault(r["group"], set()).add(r["fold"])
        ok("groups whole within folds", all(len(v) == 1 for v in folds.values()))
        ok("each patch is test in exactly its own fold",
           all(r[f"role_f{r['fold']}"] == "test"
               and sum(r[f"role_f{k}"] == "test" for k in range(5)) == 1 for r in man))
        for k in range(5):
            roles = [r[f"role_f{k}"] for r in man]
            share = roles.count("inner_val") / (roles.count("inner_val") + roles.count("train"))
            ok(f"outer {k}: inner_val {share:.1%} of training portion", 0.08 <= share <= 0.12)
        rows = {(int(r["source_split"] == "val"), r["source_split"], int(r["source_row"]))
                for r in man}
        ok("source rows index the pairs CSVs",
           all(0 <= x[2] < len(read_csv(os.path.join(data, f"{x[1]}_pairs.csv"))) for x in rows))

        s = json.load(open(os.path.join(out, "summary.json")))
        o = s["overlap"]
        ok("summary: 11 scenes overlap, 6 pairs, 1 touching",
           o["scenes_with_overlap"] == 11 and o["overlapping_scene_pairs"] == 6
           and o["touching_below_tolerance_pairs"] == 1, json.dumps(o)[:200])
        comp = read_csv(os.path.join(out, "fold_composition.csv"))
        ok("composition has seasons, IGBP and S2 proxy",
           len(comp) == 15 and "igbp_forest" in comp[0] and "proxy_water" in comp[0])

        first = open(os.path.join(out, "fold_manifest.csv")).read()
        code2, log2 = run(tmp, root, data)
        ok("second run uses the header cache", code2 == 0 and "from cache" in log2)
        ok("assignment is deterministic",
           open(os.path.join(out, "fold_manifest.csv")).read() == first)
    finally:
        if os.environ.get("KEEP") == "1":
            print(f"kept {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{'ALL PASS' if all(results) else 'FAILURES'}: {sum(results)}/{len(results)}")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    from report_log import save_output
    save_output("test_build_geo_folds")
    main()
