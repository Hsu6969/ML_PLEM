"""
build_reid_c8_pairs.py
======================
把 AB / CD / EF / GH 四組場景的 8 個車位 (A~H) 拆開，
在「同一個路徑種子 (route_seed)」底下做 C(8,2) = 28 種兩車組合，
產生跨車行人重識別資料表 (f1~f5 + ED / DTW / LCSS + label)。

可行的原因：
  - 同一個 route_seed 在四組場景中行人的真實軌跡相同 (verify_same_routes.py 已驗證)
  - 每輪的 frame 都從 0 開始，所以不同場景的同一 frame = 同一時刻
  → 不用重跑 CARLA，直接拿現有的 inference_GPS_*.csv 重新配對即可

車位命名 (可在 SLOT_NAME 修改)：
  AB 場景: Z → A, Y → B      CD 場景: Z → C, Y → D
  EF 場景: Z → E, Y → F      GH 場景: Z → G, Y → H

用法：
    python build_reid_c8_pairs.py  D:\\CARLA_Experiments\\run_xxxx
    python build_reid_c8_pairs.py  D:\\CARLA_Experiments\\run_xxxx  run_yyyy   (可給多個 run)
    python build_reid_c8_pairs.py  D:\\CARLA_Experiments\\run_xxxx  --random 2  (每個種子隨機抽 2 組車對)
    python build_reid_c8_pairs.py  D:\\CARLA_Experiments\\run_xxxx  --only A-C,B-E  (只做指定車對)

輸出 (放在第一個 run 資料夾底下的 C8_2\\ 子資料夾，避免覆蓋 ALL 的比較結果)：
  reid_features_c8_2.csv      : 所有樣本對 (可直接丟給 evaluate_all_methods_3groups.py)
                                含 f1~f5、ED/DTW/LCSS，以及車輛幾何特徵 rng_* / los_cos / off_* (見 geo_features)
  reid_c8_2_combo_summary.csv : 每種車對的樣本數 / 正負樣本 / 平均距離

前提：本程式要跟 build_reid_dataset_v2.py 放在同一資料夾，
      會直接沿用裡面的 load_track / align_pair / compute_all，確保特徵算法完全一致。
"""
import os
import sys
import glob
import random
import importlib.util
from itertools import combinations, product

import math
import numpy as np
import pandas as pd

# 場景 + 車輛代號 → 車位名稱
SLOT_NAME = {
    ("AB", "Z"): "A", ("AB", "Y"): "B",
    ("CD", "Z"): "C", ("CD", "Y"): "D",
    ("EF", "Z"): "E", ("EF", "Y"): "F",
    ("GH", "Z"): "G", ("GH", "Y"): "H",
}
RANDOM_SEED = 42


# ------------------------------------------------------------
# 載入原本的建資料集程式，沿用相同的對齊與特徵計算
# ------------------------------------------------------------
def load_build_module():
    here = os.path.dirname(os.path.abspath(__file__))
    for name in ["build_reid_dataset_v2.py"]:
        p = os.path.join(here, name)
        if os.path.exists(p):
            spec = importlib.util.spec_from_file_location("build_reid", p)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            print(f"沿用特徵計算: {name}")
            return m
    print("❌ 找不到 build_reid_dataset_v2.py，請放在同一資料夾")
    sys.exit(1)


def read_scenario(round_dir):
    p = os.path.join(round_dir, "scenario.txt")
    if not os.path.exists(p):
        return None, None
    lines = open(p, encoding="utf-8").read().splitlines()
    scene = lines[0].strip() if lines else None
    seed = None
    for ln in lines:
        if ln.startswith("route_seed="):
            seed = int(ln.split("=")[1])
    return scene, seed


# ★ 換地圖/天氣後新增：scenario.txt 會多記 town= / site= / weather=
#   site 不同的兩台車看的是不同路口、不同的行人，不能配對 (P1 對 P1 會被誤標成同一人)
SLOT_SITE = {}
SEEN_ENV = set()


def read_meta(round_dir):
    meta = {"town": "Town05", "site": "main", "weather": "Clear"}   # 舊資料沒寫，預設 Town05 晴天
    for ln in open(os.path.join(round_dir, "scenario.txt"), encoding="utf-8").read().splitlines():
        k, _, v = ln.partition("=")
        if k in meta and v:
            meta[k] = v.strip()
    return meta


def read_ego(csv_path):
    """讀出該車的位置 (ego_lat, ego_lon 的平均；靜止車輛)，供幾何特徵使用。"""
    try:
        d = pd.read_csv(csv_path, usecols=["ego_lat", "ego_lon"]).dropna()
        if len(d):
            return float(d["ego_lat"].mean()), float(d["ego_lon"].mean())
    except (ValueError, KeyError):
        pass
    return None


def geo_features(v_lat, v_lon, u_lat, u_lon, ego_v, ego_u):
    """車輛幾何特徵：PLEM 的誤差主要落在「車 → 行人」的視線方向 (距離估錯)，
    所以把兩條軌跡的偏移量 (V - U) 分解到兩台車各自的視線方向 (rad) 與垂直方向 (tan)。
      rng_v / rng_u     : 兩車到行人的平均距離 (公尺)
      los_cos           : 兩車視線方向夾角的 cos (1 = 同方向看、-1 = 面對面看)
      off_rad_v / _tan_v: 平均偏移量投影到 v 車視線 / 垂直視線 (有正負號)
      off_rad_u / _tan_u: 同上，u 車
      off_std           : 偏移量扣掉平均後的離散程度 (固定偏移 = 小；不同人 = 通常較大)
    """
    keys = ["rng_v", "rng_u", "los_cos", "off_rad_v", "off_tan_v",
            "off_rad_u", "off_tan_u", "off_std"]
    if ego_v is None or ego_u is None:
        return {k: np.nan for k in keys}
    lat0 = float(np.mean(v_lat))
    c = math.cos(math.radians(lat0))

    def xy(lat, lon):
        return np.column_stack([np.asarray(lon) * 111320.0 * c, np.asarray(lat) * 111320.0])

    V, U = xy(v_lat, v_lon), xy(u_lat, u_lon)
    Ev, Eu = xy([ego_v[0]], [ego_v[1]]), xy([ego_u[0]], [ego_u[1]])
    lv, lu = V - Ev, U - Eu
    rv = np.maximum(np.hypot(lv[:, 0], lv[:, 1]), 1e-6)
    ru = np.maximum(np.hypot(lu[:, 0], lu[:, 1]), 1e-6)
    uv, uu = lv / rv[:, None], lu / ru[:, None]
    nv = np.column_stack([-uv[:, 1], uv[:, 0]])          # 垂直視線的單位向量
    nu = np.column_stack([-uu[:, 1], uu[:, 0]])
    d = V - U
    dc = d - d.mean(axis=0)
    return {
        "rng_v": float(rv.mean()), "rng_u": float(ru.mean()),
        "los_cos": float((uv * uu).sum(axis=1).mean()),
        "off_rad_v": float((d * uv).sum(axis=1).mean()), "off_tan_v": float((d * nv).sum(axis=1).mean()),
        "off_rad_u": float((d * uu).sum(axis=1).mean()), "off_tan_u": float((d * nu).sum(axis=1).mean()),
        "off_std": float(np.hypot(dc[:, 0], dc[:, 1]).mean()),
    }


def car_letter(car_id):
    """檔名中的車輛代號 (例如 Z、Y、carZ) → 取最後一個字母 Z / Y。"""
    return car_id.strip()[-1].upper()


# ------------------------------------------------------------
# 收集：tracks[seed][slot][ped] = (frames, lat, lon)
# ------------------------------------------------------------
def collect_tracks(run_folders, build):
    tracks, source, egos = {}, {}, {}
    for run in run_folders:
        for rd in sorted(glob.glob(os.path.join(run, "*", "*"))):
            plem = os.path.join(rd, "inference_feedback_PLEM")
            if not os.path.isdir(plem):
                continue
            scene, seed = read_scenario(rd)
            if scene is None or seed is None:
                continue
            for f in glob.glob(os.path.join(plem, "inference_GPS_*.csv")):
                car_id, ped_id = build.parse_filename(os.path.basename(f))
                cl = car_letter(car_id)
                # Town05 沿用 SLOT_NAME；其他地圖直接用場景代號的字母 (第 1 個 = Z 車，第 2 個 = Y 車)
                slot = SLOT_NAME.get((scene, cl)) or (scene[0] if cl == "Z" else scene[1] if cl == "Y" else None)
                if slot is not None:
                    meta = read_meta(rd)
                    SLOT_SITE[slot] = (meta["town"], meta["site"])
                    SEEN_ENV.add((meta["town"], meta["weather"]))
                if slot is None:
                    print(f"⚠️ 無法對應車位: 場景 {scene} 車 {car_id} ({f})")
                    continue
                t = build.load_track(f)
                if t is None:
                    continue
                if slot in tracks.get(seed, {}) and ped_id in tracks[seed][slot]:
                    # 同一種子同一場景跑了兩次 (重跑) → 保留先找到的那輪
                    continue
                tracks.setdefault(seed, {}).setdefault(slot, {})[ped_id] = t
                source[(seed, slot)] = rd
                if (seed, slot) not in egos:
                    egos[(seed, slot)] = read_ego(f)
    return tracks, source, egos


def main(run_folders, mode="all", n_random=None, only=None):
    build = load_build_module()
    tracks, source, egos = collect_tracks(run_folders, build)
    if not tracks:
        print("❌ 找不到含 scenario.txt (route_seed) 與 inference_feedback_PLEM 的輪次")
        return

    if len(SEEN_ENV) > 1:
        print(f"⚠️ 這些 run 資料夾混了不同的地圖/天氣 {sorted(SEEN_ENV)}；"
              "同一種子同一車位只會保留先找到的那輪，建議每種天氣分開分析")
    all_slots = sorted({s for d in tracks.values() for s in d})
    # 只配同一路口的兩台車 (Town05 八台車都看同一條斑馬線 → 仍是 28 組)
    all_combos = [c for c in combinations(all_slots, 2) if SLOT_SITE.get(c[0]) == SLOT_SITE.get(c[1])]
    if only:
        all_combos = [tuple(sorted(c.split("-"))) for c in only]

    rng = random.Random(RANDOM_SEED)
    rows, missing = [], []
    print("=" * 78)
    print(f"種子數: {len(tracks)}   車對組合: {len(all_combos)}   模式: {mode}")
    print("=" * 78)

    for seed in sorted(tracks):
        have = tracks[seed]
        lack = [s for s in all_slots if s not in have]
        if lack:
            missing.append((seed, lack))
        combos = [c for c in all_combos if c[0] in have and c[1] in have]
        if mode == "random" and n_random:
            combos = rng.sample(combos, min(n_random, len(combos)))

        for sv, su in combos:
            same_scene = os.path.dirname(source[(seed, sv)]) == os.path.dirname(source[(seed, su)])
            for pv, pu in product(have[sv].keys(), have[su].keys()):
                aligned = build.align_pair(have[sv][pv], have[su][pu])
                if aligned is None:
                    continue
                v_lat, v_lon, u_lat, u_lon, ref_frames = aligned
                scores = build.compute_all(v_lat, v_lon, u_lat, u_lon, ref_frames)
                row = {
                    "pair_id": f"s{seed}_{sv}_{pv}__{su}_{pu}",
                    "route_seed": seed, "combo": f"{sv}-{su}",
                    "same_scene": int(same_scene),
                    "car_v": sv, "ped_v": pv, "car_u": su, "ped_u": pu,
                    "n_points": len(ref_frames),
                    "overlap_start": int(ref_frames[0]), "overlap_end": int(ref_frames[-1]),
                }
                row.update(scores)
                row.update(geo_features(v_lat, v_lon, u_lat, u_lon,
                                        egos.get((seed, sv)), egos.get((seed, su))))
                row["label"] = int(pv == pu)
                rows.append(row)

    if not rows:
        print("⚠️ 沒有產生任何樣本對")
        return

    df = pd.DataFrame(rows)
    out_dir = os.path.join(run_folders[0], "C8_2")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "reid_features_c8_2.csv")
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    summ = (df.groupby("combo")
              .agg(samples=("label", "size"), pos=("label", "sum"),
                   same_scene=("same_scene", "first"),
                   pos_mean_dist=("f3_mean_dist", lambda s: s[df.loc[s.index, "label"] == 1].mean()),
                   neg_mean_dist=("f3_mean_dist", lambda s: s[df.loc[s.index, "label"] == 0].mean()))
              .reset_index())
    summ["neg"] = summ["samples"] - summ["pos"]
    summ = summ[["combo", "same_scene", "samples", "pos", "neg", "pos_mean_dist", "neg_mean_dist"]]
    out_sum = os.path.join(out_dir, "reid_c8_2_combo_summary.csv")
    summ.to_csv(out_sum, index=False, encoding="utf-8-sig")

    print(summ.round(2).to_string(index=False))
    print("-" * 78)
    if missing:
        print(f"⚠️ {len(missing)} 個種子缺少部分車位 (該種子只做有資料的車對)，例如:")
        for seed, lack in missing[:5]:
            print(f"   種子 {seed} 缺 {','.join(lack)}")
    print(f"總樣本對: {len(df)}  (正 {int(df['label'].sum())} / 負 {int((df['label'] == 0).sum())})")
    print(f"  同場景車對 (原本 AB/CD/EF/GH): {int(df['same_scene'].sum())} 對")
    print(f"  跨場景車對 (新組合):          {int((df['same_scene'] == 0).sum())} 對")
    print(f"已輸出: {out_csv}")
    print(f"        {out_sum}")
    print("=" * 78)


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(1)
    mode, n_random, only = "all", None, None
    if "--random" in args:
        i = args.index("--random")
        mode, n_random = "random", int(args[i + 1])
        args = args[:i] + args[i + 2:]
    if "--only" in args:
        i = args.index("--only")
        only = args[i + 1].upper().split(",")
        args = args[:i] + args[i + 2:]
    main(args, mode, n_random, only)
