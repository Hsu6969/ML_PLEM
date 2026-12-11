"""
compare_weather.py
==================
把不同天氣的實驗結果放在一起比較，回答三個問題：

  [1] 資料量：天氣變差時，哪些車位「看不到人」？ (偵測到的軌跡數、可用的車對組合)
  [2] 同天氣 vs 跨天氣：
        同天氣  = 用該天氣的資料訓練、測該天氣 (群組交叉驗證，與 evaluate_all_methods_3groups 相同)
        跨天氣  = 只用晴天 (Clear) 的資料訓練，直接測其他天氣  ← 方法對天氣的穩健度
      兩者用「同一批測試種子」計算，數字可以直接相減。
      另外把資料限制在「每種天氣都有資料的車對組合」(共同組合)，避免夜晚少了某台車造成不公平比較。
  [3] 誤差形狀：每種天氣、每台車的 PLEM 推估誤差，拆成「前後 (沿視線)」與「左右 (垂直視線)」，
      看「前後誤差遠大於左右」這個幾何特徵的前提，在雨、霧、夜晚是否還成立。

用法 (放在 D:\\ML_PLEM，與 evaluate_all_methods_3groups.py、build_reid_c8_pairs.py 同資料夾)：
    python compare_weather.py
        → 自動找 D:\\CARLA_Experiments 底下每種天氣「最新」的 run_*_Town05_<天氣> 資料夾
    python compare_weather.py --town Town05 --train Clear --root D:\\CARLA_Experiments
    python compare_weather.py --runs Clear=D:\\...\\run_A HardRain=D:\\...\\run_B ...
    python compare_weather.py --skip-error        # 不掃 PLEM 原始檔 (較快)

  跨地圖 (只用 Town05 訓練，測 Town02；兩張地圖的路線種子互不相關，訓練可用全部 Town05 資料)：
    (跨地圖時會再做「少量新地圖資料」測試：舊地圖全部 + 新地圖 k 輪一起訓練，測新地圖其餘輪次；--fewshot 0 可關閉)
    python compare_weather.py --cross-map --train Town05 --runs Town05=D:\\...\\run_..._Town05_Clear Town02=D:\\...\\run_..._Town02_Clear

輸出：<root>\\weather_compare_<town>\\
    weather_data_volume.csv     各天氣資料量、各車位偵測到的軌跡數
    weather_methods.csv         每種天氣 × 每個方法：同天氣 / 跨天氣 F1、AUC (全部組合、共同組合)
    weather_best_by_class.csv   每類方法的最佳 F1 (論文表格用)
    weather_error_shape.csv     每種天氣 × 每台車：前後/左右誤差
    weather_f1.png              長條圖：同天氣 vs 跨天氣
    weather_error_shape.png     誤差散布圖 (前後 vs 左右)
    weather_detection.png       各車位偵測到的軌跡數熱力圖
    weather_report.txt          重點摘要
"""
import os
import re
import sys
import glob
import math
import argparse
import importlib.util
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
WEATHER_ORDER = ["Clear", "Cloudy", "MidRain", "HardRain", "Fog", "Sunset", "Night"]
THR_METHODS = ["DistOnly1", "DistOnly2", "DistAngle"]
TRAD_METHODS = ["ED", "DTW", "LCSS"]
ML_METHODS = ["SVM", "RandomForest", "XGBoost", "MLP"]
CLASS_ORDER = ["門檻值", "傳統", "ML(原5特徵)", "ML+幾何"]
CLASS_EN = {"門檻值": "Threshold", "傳統": "Traditional", "ML(原5特徵)": "ML (5 base)", "ML+幾何": "ML + geometry"}
N_FOLDS = 5
MIN_PAIRS = 30          # 每種天氣都至少有這麼多對，才算「共同組合」
RANDOM_STATE = 42


def load_module(fname, alias):
    p = os.path.join(HERE, fname)
    if not os.path.exists(p):
        sys.exit(f"❌ 找不到 {p}，請把本程式放在與 {fname} 同一個資料夾")
    spec = importlib.util.spec_from_file_location(alias, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


EV = load_module("evaluate_all_methods_3groups.py", "eval3")
C8 = load_module("build_reid_c8_pairs.py", "c8")
_slow_best_threshold = EV.best_threshold_generic


def _fast_best_threshold(score, y, predict_fn):
    """與 evaluate_all_methods_3groups.best_threshold_generic 結果相同 (逐一試每個門檻、取 F1 最高的第一個)，
    但用累加一次算完所有門檻，快上百倍。判斷方向不是 < 也不是 >= 時，退回原本的寫法。"""
    probe = predict_fn(np.array([0.0, 1.0]), 0.5)
    if list(probe) == [1, 0]:
        mode = "lt"
    elif list(probe) == [0, 1]:
        mode = "ge"
    else:
        return _slow_best_threshold(score, y, predict_fn)
    score = np.asarray(score, dtype=float)
    y = np.asarray(y).astype(int)
    u, inv = np.unique(score, return_inverse=True)
    pos = np.bincount(inv, weights=y, minlength=len(u))
    cnt = np.bincount(inv, minlength=len(u))
    P = y.sum()
    if mode == "lt":     # 預測 1 = score < t  → 嚴格小於 u[k] 的累計
        tp = np.concatenate([[0], np.cumsum(pos)[:-1]])
        pp = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    else:                # 預測 1 = score >= t → 大於等於 u[k] 的累計
        tp = np.cumsum(pos[::-1])[::-1]
        pp = np.cumsum(cnt[::-1])[::-1]
    denom = pp + P
    f1 = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1), 0.0)
    return u[int(np.argmax(f1))]


EV.best_threshold_generic = _fast_best_threshold


# ============================================================
# 找資料夾
# ============================================================
def find_runs(root, town):
    """每種天氣挑最新 (資料夾名稱排序最後) 且已有 C8_2 特徵表的 run。"""
    runs = {}
    for d in sorted(glob.glob(os.path.join(root, f"run_*_{town}_*"))):
        m = re.match(rf"run_\d+_\d+_{town}_(\w+)$", os.path.basename(d))
        if m and os.path.exists(os.path.join(d, "C8_2", "reid_features_c8_2.csv")):
            runs[m.group(1)] = d
    return runs


def order_weathers(ws, train):
    known = [w for w in WEATHER_ORDER if w in ws]
    rest = sorted(w for w in ws if w not in WEATHER_ORDER)
    out = known + rest
    if train in out:
        out.remove(train)
        out.insert(0, train)
    return out


# ============================================================
# [2] 評估：訓練資料與測試資料可來自不同天氣，但用同一批「測試種子」
# ============================================================
def seed_folds(seeds, n_folds=N_FOLDS):
    """把 route_seed 隨機分成 n 份 (固定亂數)；每一份輪流當測試種子。"""
    s = np.array(sorted(seeds))
    rng = np.random.RandomState(RANDOM_STATE)
    rng.shuffle(s)
    return [set(x.tolist()) for x in np.array_split(s, min(n_folds, len(s)))]


def clean(df):
    need = list(dict.fromkeys(EV.FEATURE_SETS["all"] + ["ed_dist", "dtw_dist", "lcss_sim",
                                                        "f3_mean_dist", "f4_dir_consistency", "label"]))
    return df.replace([np.inf, -np.inf], np.nan).dropna(subset=need).reset_index(drop=True)


def fit_predict_all(tr, te):
    """在 tr 上學門檻/訓練模型，回傳 te 的 {方法: (pred, score)}。"""
    out = {}
    ytr = tr["label"].astype(int).values
    d_tr, d_te = tr["f3_mean_dist"].values.astype(float), te["f3_mean_dist"].values.astype(float)
    a_tr, a_te = tr["f4_dir_consistency"].values.astype(float), te["f4_dir_consistency"].values.astype(float)
    out["DistOnly1"] = EV.dist_only1_fit_predict(d_tr, ytr, d_te)
    out["DistOnly2"] = EV.dist_only2_fit_predict(d_tr, ytr, d_te)
    out["DistAngle"] = EV.dist_angle_fit_predict(d_tr, ytr, a_tr, d_te, a_te)
    for disp, col, kind in [("ED", "ed_dist", "d"), ("DTW", "dtw_dist", "d"), ("LCSS", "lcss_sim", "s")]:
        s_tr = tr[col].values.astype(float)
        s_te = te[col].values.astype(float)
        if kind == "d":
            s_tr, s_te = -s_tr, -s_te
        thr = EV.best_threshold_generic(s_tr, ytr, lambda s, t: (s >= t).astype(int))
        out[disp] = ((s_te >= thr).astype(int), s_te)
    for fset, tag in [("base", ""), ("all", "+geo")]:
        feats = EV.FEATURE_SETS[fset]
        for name, pipe in EV.build_ml_models().items():
            pipe.fit(tr[feats].values, ytr)
            out[name + tag] = (pipe.predict(te[feats].values), pipe.predict_proba(te[feats].values)[:, 1])
    return out


def evaluate(train_df, test_dfs, folds, exclude_test_seeds=True):
    """每一折：訓練 = train_df 中「非」測試種子；測試 = 每個 test_dfs[名稱] 中的測試種子。
    同一折訓練好的模型，拿去測所有天氣 (省下重複訓練)。回傳 {名稱: {方法: 平均 F1/AUC}}。"""
    rows = {k: {} for k in test_dfs}
    for test_seeds in folds:
        # 同一張地圖：訓練要排除測試種子 (同種子 = 同一組行人路線)；跨地圖時路線無關，可用全部訓練資料
        tr = train_df[~train_df["route_seed"].isin(test_seeds)] if exclude_test_seeds else train_df
        tes = {k: d[d["route_seed"].isin(test_seeds)] for k, d in test_dfs.items()}
        tes = {k: d for k, d in tes.items() if len(d)}
        if not tes or tr["label"].nunique() < 2:
            continue
        keys = list(tes)
        te_all = pd.concat([tes[k] for k in keys], ignore_index=True)
        cut = np.cumsum([0] + [len(tes[k]) for k in keys])
        pred_all = fit_predict_all(tr, te_all)
        for i, k in enumerate(keys):
            y = tes[k]["label"].astype(int).values
            for m, (pred, score) in pred_all.items():
                p, s = pred[cut[i]:cut[i + 1]], score[cut[i]:cut[i + 1]]
                f1 = f1_score(y, p, zero_division=0)
                auc = roc_auc_score(y, s) if len(np.unique(y)) > 1 else np.nan
                rows[k].setdefault(m, []).append((f1, auc, len(y)))
    out = {}
    for k, r in rows.items():
        out[k] = {}
        for m, v in r.items():
            a = np.array(v, dtype=float)
            out[k][m] = {"f1": a[:, 0].mean(), "f1_std": a[:, 0].std(), "auc": np.nanmean(a[:, 1]),
                         "n_test": int(a[:, 2].sum())}
    return out


def method_class(m):
    if m in THR_METHODS:
        return "門檻值"
    if m in TRAD_METHODS:
        return "傳統"
    return "ML+幾何" if m.endswith("+geo") else "ML(原5特徵)"


# ============================================================
# [3] 誤差形狀：讀每一輪的 PLEM 推估 (predict) 與真值 (target)
# ============================================================
def error_rows(run_dir, weather):
    rows, tracks = [], []
    for sc_txt in glob.glob(os.path.join(run_dir, "*", "*", "scenario.txt")):
        rd = os.path.dirname(sc_txt)
        scene, seed = C8.read_scenario(rd)
        if scene is None:
            continue
        for f in glob.glob(os.path.join(rd, "inference_feedback_PLEM", "inference_GPS_*.csv")):
            parts = os.path.splitext(os.path.basename(f))[0].split("_")
            car, ped = parts[2], parts[-1]
            cl = C8.car_letter(car)
            slot = C8.SLOT_NAME.get((scene, cl)) or (scene[0] if cl == "Z" else scene[1])
            try:
                d = pd.read_csv(f)
            except Exception:
                continue
            if "inside/outside" in d.columns:
                d = d[d["inside/outside"] == 1]
            d = d.dropna(subset=["predict_lat", "predict_lon", "target_lat", "target_lon", "ego_lat", "ego_lon"])
            tracks.append({"weather": weather, "slot": slot, "seed": seed, "ped": ped, "frames": len(d)})
            if len(d) == 0:
                continue
            lat0 = float(d["ego_lat"].mean())
            c = math.cos(math.radians(lat0))
            ex, ey = d["ego_lon"].values * 111320.0 * c, d["ego_lat"].values * 111320.0
            tx, ty = d["target_lon"].values * 111320.0 * c, d["target_lat"].values * 111320.0
            px, py = d["predict_lon"].values * 111320.0 * c, d["predict_lat"].values * 111320.0
            lx, ly = tx - ex, ty - ey
            r = np.maximum(np.hypot(lx, ly), 1e-6)
            ux, uy = lx / r, ly / r
            dx, dy = px - tx, py - ty
            radial = dx * ux + dy * uy           # +：估得比實際遠；−：估得比較近
            lateral = -dx * uy + dy * ux         # 垂直視線 (左右)
            for i in range(len(d)):
                rows.append((weather, slot, r[i], radial[i], lateral[i]))
    err = pd.DataFrame(rows, columns=["weather", "slot", "true_range", "radial", "lateral"])
    return err, pd.DataFrame(tracks)


# ============================================================
def main():
    ap = argparse.ArgumentParser(description="不同天氣的結果比較")
    ap.add_argument("--root", default=r"D:\CARLA_Experiments")
    ap.add_argument("--town", default="Town05")
    ap.add_argument("--train", default="Clear", help="跨天氣測試時用來訓練的天氣")
    ap.add_argument("--runs", nargs="*", default=None, help="手動指定：天氣=資料夾 ...")
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-error", action="store_true", help="不掃 PLEM 原始檔 (略過誤差形狀分析)")
    ap.add_argument("--fewshot", default="1,2,4,8",
                    help="跨地圖時，新地圖每個路口加入幾輪一起訓練 (逗號分隔)；0 = 不做")
    ap.add_argument("--fewshot-reps", type=int, default=5, help="每個 k 隨機抽幾次取平均")
    ap.add_argument("--cross-map", action="store_true",
                    help="比較不同地圖 (搭配 --runs、--train)：不做共同組合，各地圖用自己的種子切分")
    a = ap.parse_args()

    if a.runs:
        runs = dict(s.split("=", 1) for s in a.runs)
    else:
        runs = find_runs(a.root, a.town)
    if a.train not in runs:
        sys.exit(f"❌ 找不到訓練天氣 {a.train} 的資料夾；找到的有: {runs}")
    weathers = order_weathers(list(runs), a.train)
    if a.cross_map and not a.out:
        out_dir = os.path.join(a.root, "map_compare_" + "_".join(weathers))
    else:
        out_dir = a.out or os.path.join(a.root, f"weather_compare_{a.town}")
    os.makedirs(out_dir, exist_ok=True)
    report = []

    def log(s=""):
        print(s)
        report.append(s)

    log("=" * 78)
    if a.cross_map:
        log(f"地圖比較   跨地圖訓練用: {a.train}")
    else:
        log(f"天氣比較  地圖 {a.town}   跨天氣訓練用: {a.train}")
    for w in weathers:
        log(f"   {w:<9} {runs[w]}")
    log("=" * 78)

    # ---------------- [1] 資料量 ----------------
    data = {w: clean(pd.read_csv(os.path.join(runs[w], "C8_2", "reid_features_c8_2.csv"))) for w in weathers}
    combo_cnt = pd.DataFrame({w: d.groupby("combo").size() for w, d in data.items()}).fillna(0).astype(int)
    # 不同地圖的車位字母代表不同位置，沒有「共同組合」可言
    common = [] if a.cross_map else sorted(combo_cnt.index[(combo_cnt >= MIN_PAIRS).all(axis=1)])
    dropped = sorted(set(combo_cnt.index) - set(common))
    vol = []
    for w in weathers:
        d = data[w]
        slots = pd.concat([d[["route_seed", "car_v", "ped_v"]].set_axis(["s", "c", "p"], axis=1),
                           d[["route_seed", "car_u", "ped_u"]].set_axis(["s", "c", "p"], axis=1)]).drop_duplicates()
        per_slot = slots.groupby("c").size()
        row = {"weather": w, "pairs": len(d), "pos_pairs": int((d["label"] == 1).sum()),
               "combos": int((combo_cnt[w] > 0).sum()), "common_combo_pairs": int(d["combo"].isin(common).sum())}
        row.update({f"tracks_{k}": int(v) for k, v in per_slot.items()})
        vol.append(row)
    vol = pd.DataFrame(vol)
    vol.to_csv(os.path.join(out_dir, "weather_data_volume.csv"), index=False, encoding="utf-8-sig")
    log("\n[1] 資料量 (pairs = 車對樣本數；tracks_X = 車位 X 有被拿來配對的行人軌跡數)")
    log(vol.to_string(index=False))
    if not a.cross_map:
        log(f"\n共同組合 (每種天氣都 ≥ {MIN_PAIRS} 對)：{len(common)} 組")
    if dropped and not a.cross_map:
        log("被排除的組合 (某天氣資料太少)：" + ", ".join(
            f"{c}({'/'.join(str(combo_cnt.loc[c, w]) for w in weathers)})" for c in dropped))

    # ---------------- [2] 同天氣 vs 跨天氣 ----------------
    seeds = set.intersection(*[set(d["route_seed"].unique()) for d in data.values()])
    folds = seed_folds(seeds)
    res = []
    if a.cross_map:
        log(f"\n[2] 評估 (跨地圖)：每張地圖用自己的種子分 {N_FOLDS} 折；"
            f"同地圖 = 自己訓練自己測，跨地圖 = 用全部 {a.train} 資料訓練、測同一批測試折")
        for w in weathers:
            fw = seed_folds(set(data[w]["route_seed"].unique()))
            print(f"   ... {w}：同地圖訓練", flush=True)
            same = evaluate(data[w], {w: data[w]}, fw)[w]
            if w == a.train:
                cross = same
            else:
                print(f"   ... {w}：只用 {a.train} 訓練", flush=True)
                cross = evaluate(data[a.train], {w: data[w]}, fw, exclude_test_seeds=False)[w]
            for m in same:
                res.append({"subset": "all", "weather": w, "method": m.replace("+geo", ""),
                            "class": method_class(m),
                            "f1_same": same[m]["f1"], "f1_same_std": same[m]["f1_std"], "auc_same": same[m]["auc"],
                            "f1_cross": cross[m]["f1"], "auc_cross": cross[m]["auc"],
                            "n_test": same[m]["n_test"]})
    else:
        log(f"\n[2] 評估：{len(seeds)} 個共同種子分成 {len(folds)} 折；同天氣與跨天氣用同一批測試種子")
    for subset in ([] if a.cross_map else ["all", "common"]):
        pick = (lambda d: d) if subset == "all" else (lambda d: d[d["combo"].isin(common)].reset_index(drop=True))
        tests = {w: pick(data[w]) for w in weathers}
        print(f"   ... {'全部組合' if subset == 'all' else '共同組合'}：用 {a.train} 訓練，測所有天氣", flush=True)
        cross_all = evaluate(tests[a.train], tests, folds)
        for w in weathers:
            if w == a.train:
                same = cross_all[w]
            else:
                print(f"   ... {'全部組合' if subset == 'all' else '共同組合'}：{w} 同天氣訓練", flush=True)
                same = evaluate(tests[w], {w: tests[w]}, folds)[w]
            cross = cross_all[w]
            for m in same:
                res.append({"subset": subset, "weather": w, "method": m.replace("+geo", ""),
                            "class": method_class(m),
                            "f1_same": same[m]["f1"], "f1_same_std": same[m]["f1_std"], "auc_same": same[m]["auc"],
                            "f1_cross": cross[m]["f1"], "auc_cross": cross[m]["auc"],
                            "n_test": same[m]["n_test"]})
    res = pd.DataFrame(res)
    res["f1_drop_cross"] = res["f1_cross"] - res["f1_same"]
    res.to_csv(os.path.join(out_dir, "weather_methods.csv"), index=False, encoding="utf-8-sig")

    best = []
    for (subset, w, cls), g in res.groupby(["subset", "weather", "class"]):
        bs, bc = g.loc[g["f1_same"].idxmax()], g.loc[g["f1_cross"].idxmax()]
        best.append({"subset": subset, "weather": w, "class": cls,
                     "best_same": bs["method"], "f1_same": bs["f1_same"],
                     "best_cross": bc["method"], "f1_cross": bc["f1_cross"]})
    best = pd.DataFrame(best)
    best["weather"] = pd.Categorical(best["weather"], weathers)
    best["class"] = pd.Categorical(best["class"], CLASS_ORDER)
    best = best.sort_values(["subset", "class", "weather"]).reset_index(drop=True)
    best.to_csv(os.path.join(out_dir, "weather_best_by_class.csv"), index=False, encoding="utf-8-sig")

    for subset, title in ([("all", "全部組合")] if a.cross_map else
                          [("all", "全部組合"), ("common", f"共同組合 ({len(common)} 組)")]):
        b = best[best["subset"] == subset]
        log(f"\n每類最佳 F1 — {title}")
        hdr = f"{'類別':<12}" + "".join(f"{w:>18}" for w in weathers)
        log(hdr)
        for cls in CLASS_ORDER:
            r = b[b["class"] == cls].set_index("weather")
            cells = []
            for w in weathers:
                s, c = r.loc[w, "f1_same"], r.loc[w, "f1_cross"]
                cells.append(f"{s:.3f}" if w == a.train else f"{s:.3f} / {c:.3f}")
            log(f"{cls:<12}" + "".join(f"{x:>18}" for x in cells))
        log(f"   (格式：{'同地圖' if a.cross_map else '同天氣'} / 只用 {a.train} 訓練)")

    # ---------------- [2b] 少量新地圖資料 (只在跨地圖時) ----------------
    few = None
    ks = [int(k) for k in str(a.fewshot).split(",") if k.strip() and int(k) > 0]
    if a.cross_map and ks:
        few_rows = []
        rng = np.random.RandomState(RANDOM_STATE)
        base_df = data[a.train]
        for w in weathers:
            if w == a.train:
                continue
            tgt = data[w]
            seeds_w = sorted(tgt["route_seed"].unique())
            for k in [0] + ks:
                if k >= len(seeds_w):
                    continue
                reps = 1 if k == 0 else a.fewshot_reps
                print(f"   ... 少量資料：{a.train} 全部 + {w} {k} 輪 ({reps} 次)", flush=True)
                for rep in range(reps):
                    pick = set(rng.choice(seeds_w, k, replace=False).tolist()) if k else set()
                    tr = pd.concat([base_df, tgt[tgt["route_seed"].isin(pick)]], ignore_index=True)
                    te = tgt[~tgt["route_seed"].isin(pick)].reset_index(drop=True)
                    y = te["label"].astype(int).values
                    for m, (pred, _) in fit_predict_all(tr, te).items():
                        few_rows.append({"target": w, "k": k, "rep": rep, "method": m.replace("+geo", ""),
                                         "class": method_class(m), "f1": f1_score(y, pred, zero_division=0)})
        few = pd.DataFrame(few_rows)
        fm = few.groupby(["target", "k", "class", "method"])["f1"].agg(["mean", "std"]).reset_index()
        fb = fm.loc[fm.groupby(["target", "k", "class"])["mean"].idxmax()].copy()
        fb["class"] = pd.Categorical(fb["class"], CLASS_ORDER)
        fb = fb.sort_values(["target", "class", "k"])
        fm.to_csv(os.path.join(out_dir, "fewshot_methods.csv"), index=False, encoding="utf-8-sig")
        fb.to_csv(os.path.join(out_dir, "fewshot_best_by_class.csv"), index=False, encoding="utf-8-sig")
        for w in fb["target"].unique():
            log(f"\n[2b] 少量新地圖資料：{a.train} 全部 + {w} 每路口 k 輪一起訓練，測 {w} 其餘輪次 "
                f"(每類最佳 F1，{a.fewshot_reps} 次平均)")
            piv = fb[fb["target"] == w].pivot(index="class", columns="k", values="mean").reindex(CLASS_ORDER)
            piv.columns = [f"k={c}" for c in piv.columns]
            log(piv.round(3).to_string())

    # ---------------- [3] 誤差形狀 ----------------
    err_sum = None
    if not a.skip_error:
        log("\n[3] PLEM 誤差形狀 (前後 = 沿車→行人視線，左右 = 垂直視線；單位公尺)")
        errs, trks = [], []
        for w in weathers:
            print(f"   ... 掃描 {w} 的 PLEM 推估檔", flush=True)
            e, t = error_rows(runs[w], w)
            errs.append(e)
            trks.append(t)
        err = pd.concat(errs, ignore_index=True)
        trk = pd.concat(trks, ignore_index=True)
        if len(err):
            g = err.groupby(["weather", "slot"])
            err_sum = pd.DataFrame({
                "frames": g.size(),
                "radial_bias": g["radial"].mean(), "radial_std": g["radial"].std(),
                "lateral_bias": g["lateral"].mean(), "lateral_std": g["lateral"].std(),
                "true_range": g["true_range"].mean()}).reset_index()
            err_sum["ratio_std"] = err_sum["radial_std"] / err_sum["lateral_std"]
            tk = trk.groupby(["weather", "slot"]).agg(tracks=("frames", "size"),
                                                     tracks_detected=("frames", lambda x: int((x > 0).sum())),
                                                     frames_per_track=("frames", "mean")).reset_index()
            err_sum = tk.merge(err_sum, on=["weather", "slot"], how="left")
            err_sum["weather"] = pd.Categorical(err_sum["weather"], weathers)
            err_sum = err_sum.sort_values(["weather", "slot"]).reset_index(drop=True)
            err_sum.to_csv(os.path.join(out_dir, "weather_error_shape.csv"), index=False, encoding="utf-8-sig")
            pooled = err.groupby("weather").agg(frames=("radial", "size"), radial_std=("radial", "std"),
                                                lateral_std=("lateral", "std")).reindex(weathers)
            pooled["ratio"] = pooled["radial_std"] / pooled["lateral_std"]
            log(pooled.round(2).to_string())
            log("\n各車位 (前後誤差 偏差±標準差 / 左右誤差標準差 / 每條軌跡平均偵測幀數)：")
            piv = err_sum.copy()
            piv["txt"] = piv.apply(lambda r: "  —  " if pd.isna(r["radial_std"]) else
                                   f"{r['radial_bias']:+.1f}±{r['radial_std']:.1f} / {r['lateral_std']:.2f} / "
                                   f"{r['frames_per_track']:.0f}", axis=1)
            log(piv.pivot(index="slot", columns="weather", values="txt")[weathers].to_string())

    # ---------------- 圖 ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        colors = {"門檻值": "#9AA5B1", "傳統": "#C9A66B", "ML(原5特徵)": "#6C8EBF", "ML+幾何": "#D9534F"}

        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
        b = best[best["subset"] == ("all" if a.cross_map else "common")]
        x = np.arange(len(weathers))
        wdt = 0.2
        for ax, col, ttl in [(axes[0], "f1_same", "Trained & tested on the same " + ("map" if a.cross_map else "weather")),
                             (axes[1], "f1_cross", f"Trained on {a.train} only")]:
            for k, cls in enumerate(CLASS_ORDER):
                v = b[b["class"] == cls].set_index("weather").reindex(weathers)[col].values
                bars = ax.bar(x + (k - 1.5) * wdt, v, wdt, color=colors[cls], label=CLASS_EN[cls])
                for xi, vi in zip(x + (k - 1.5) * wdt, v):
                    ax.text(xi, vi + 0.005, f"{vi:.2f}", ha="center", va="bottom", fontsize=7)
            ax.set_xticks(x)
            ax.set_xticklabels(weathers)
            ax.set_title(ttl)
            ax.set_ylim(0.5, 1.0)
            ax.grid(axis="y", alpha=0.3)
        axes[0].set_ylabel("best F1 per class" + ("" if a.cross_map else f" (common combos, n={len(common)})"))
        axes[0].legend(loc="lower left", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "weather_f1.png"), dpi=130)
        plt.close(fig)

        if err_sum is not None and len(err):
            fig, axes = plt.subplots(1, len(weathers), figsize=(3.6 * len(weathers), 4), sharex=True, sharey=True)
            axes = np.atleast_1d(axes)
            for ax, w in zip(axes, weathers):
                e = err[err["weather"] == w]
                if len(e) > 4000:
                    e = e.sample(4000, random_state=0)
                ax.scatter(e["lateral"], e["radial"], s=3, alpha=0.25, color="#6C8EBF")
                ax.axhline(0, color="gray", lw=0.6)
                ax.axvline(0, color="gray", lw=0.6)
                if len(e):
                    ax.set_title(f"{w}\nradial sd {e['radial'].std():.2f} / lateral sd {e['lateral'].std():.2f}",
                                 fontsize=9)
                ax.set_xlim(-4, 4)
                ax.set_ylim(-9, 6)
                ax.set_xlabel("lateral error (m)")
            axes[0].set_ylabel("radial error (m)  (+ = farther)")
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, "weather_error_shape.png"), dpi=130)
            plt.close(fig)

            M = err_sum.pivot(index="slot", columns="weather", values="frames_per_track")[weathers]
            fig, ax = plt.subplots(figsize=(1.4 * len(weathers) + 2, 4.5))
            im = ax.imshow(M.values, cmap="YlGnBu", aspect="auto")
            ax.set_xticks(range(len(weathers)))
            ax.set_xticklabels(weathers)
            ax.set_yticks(range(len(M.index)))
            ax.set_yticklabels(M.index)
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    v = M.values[i, j]
                    ax.text(j, i, "-" if np.isnan(v) else f"{v:.0f}", ha="center", va="center", fontsize=9)
            ax.set_title("Detected frames per pedestrian track")
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, "weather_detection.png"), dpi=130)
            plt.close(fig)

        if few is not None and len(few):
            for w in fb["target"].unique():
                fig, ax = plt.subplots(figsize=(7, 4.5))
                sub = fb[fb["target"] == w]
                for cls in CLASS_ORDER:
                    s = sub[sub["class"] == cls].sort_values("k")
                    ax.errorbar(s["k"], s["mean"], yerr=s["std"].fillna(0), marker="o", capsize=3,
                                color=colors[cls], label=CLASS_EN[cls])
                same_best = best[(best["weather"] == w)].set_index("class")["f1_same"]
                ax.axhline(same_best.get("ML+幾何", np.nan), color=colors["ML+幾何"], ls="--", lw=1,
                           label=f"ML + geometry, trained on {w} only")
                ax.set_xticks(sorted(sub["k"].unique()))
                ax.set_xlabel(f"rounds of {w} data added per site")
                ax.set_ylabel(f"best F1 on remaining {w} rounds")
                ax.set_title(f"Train: all {a.train} + k rounds of {w}")
                ax.grid(alpha=0.3)
                ax.legend(fontsize=8, loc="lower right")
                fig.tight_layout()
                fig.savefig(os.path.join(out_dir, f"fewshot_{w}.png"), dpi=130)
                plt.close(fig)
    except ImportError:
        log("⚠️ 未安裝 matplotlib，略過圖片。")

    with open(os.path.join(out_dir, "weather_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    print(f"\n✅ 結果已存到 {out_dir}")


if __name__ == "__main__":
    main()
