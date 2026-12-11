"""
evaluate_localization_noise.py
==============================
定位誤差測試：CARLA 裡車輛的位置與朝向完全準確，真實車輛不是。
這支程式在「已經跑完的資料」上，人為加入車輛定位誤差，看各方法的 F1 會掉多少。

誤差模型 (每一輪、每台車各抽一次，整輪固定 —— 真實的 GPS / 航向誤差通常是緩慢變化的偏差)：
  - 航向誤差 δ (度)：車子以為自己朝向偏了 δ，所以它回報的每個行人位置都繞著車子轉 δ
                    → 行人越遠，偏得越多 (25 m 外偏 2° ≈ 0.9 m，而且是「左右」方向)
  - 位置誤差 e (公尺)：車子以為自己在 e 之外，回報的行人位置與車子自己的位置一起平移 e
  不同等級使用同一組隨機數 (只放大倍數)，所以曲線是平滑可比較的。

兩種情境：
  (a) 用無誤差資料訓練、在有誤差的資料上測試  → 模型沒預期到誤差 (最壞情況)
  (b) 用同樣等級誤差的資料訓練與測試          → 模型知道會有誤差
  兩者都依 route_seed 分 5 折 (與 compare_weather.py 相同)，測試種子不會出現在訓練裡。

用法 (放在 D:\\ML_PLEM，與 build_reid_c8_pairs.py、build_reid_dataset_v2.py、compare_weather.py 同資料夾)：
    python evaluate_localization_noise.py D:\\CARLA_Experiments\\run_20261119_191422_Town05_Clear
    python evaluate_localization_noise.py <run> --heading 0,0.5,1,2,5 --position 0,0.5,1,2

輸出：<run>\\C8_2\\localization_noise\\
    loc_noise_methods.csv        每個誤差等級 × 每個方法：F1 (情境 a、b)
    loc_noise_best_by_class.csv  每類最佳 F1 (論文表格用)
    loc_noise_f1.png             F1 隨誤差變化的曲線
    loc_noise_report.txt         重點摘要

參考：RTK GNSS + IMU 的航向誤差約 0.1~0.5°、位置約 0.02~0.1 m；一般車用 GPS 位置誤差約 2~5 m。
"""
import os
import sys
import math
import argparse
import importlib.util
import warnings
from itertools import combinations, product

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))


def load_module(fname, alias):
    p = os.path.join(HERE, fname)
    if not os.path.exists(p):
        sys.exit(f"❌ 找不到 {p}")
    spec = importlib.util.spec_from_file_location(alias, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


CW = load_module("compare_weather.py", "cw")       # 評估方法、交叉驗證與天氣比較完全相同
C8 = CW.C8                                          # build_reid_c8_pairs：收集軌跡、幾何特徵
M_PER_DEG = 111320.0


# ------------------------------------------------------------
def draw_errors(tracks):
    """每 (種子, 車位) 抽一組標準化亂數；各等級只是乘上不同倍數。"""
    rng = np.random.RandomState(2026)
    z = {}
    for s in sorted(tracks):
        for slot in sorted(tracks[s]):
            z[(s, slot)] = rng.normal(0.0, 1.0, 3)       # 航向、位置 x、位置 y
    return z


def perturb(tracks, egos, z, sig_h, sig_p):
    """回傳加入定位誤差後的 (tracks, egos)。"""
    if sig_h == 0 and sig_p == 0:
        return tracks, egos
    new_t, new_e = {}, dict(egos)
    for s in tracks:
        for slot, peds in tracks[s].items():
            ego = egos.get((s, slot))
            if ego is None:
                new_t.setdefault(s, {})[slot] = peds
                continue
            zh, zx, zy = z[(s, slot)]
            dh = math.radians(sig_h * zh)
            ex, ey = sig_p * zx, sig_p * zy
            lat_e, lon_e = ego
            c = math.cos(math.radians(lat_e))
            ca, sa = math.cos(dh), math.sin(dh)
            out = {}
            for ped, (fr, lat, lon) in peds.items():
                x = (np.asarray(lon) - lon_e) * M_PER_DEG * c
                y = (np.asarray(lat) - lat_e) * M_PER_DEG
                x2, y2 = ca * x - sa * y + ex, sa * x + ca * y + ey
                out[ped] = (fr, lat_e + y2 / M_PER_DEG, lon_e + x2 / (M_PER_DEG * c))
            new_t.setdefault(s, {})[slot] = out
            new_e[(s, slot)] = (lat_e + ey / M_PER_DEG, lon_e + ex / (M_PER_DEG * c))
    return new_t, new_e


def build_pairs(tracks, source, egos, build):
    """與 build_reid_c8_pairs.main() 相同的配對與特徵計算 (同一路口的兩車、所有行人組合)。"""
    all_slots = sorted({s for d in tracks.values() for s in d})
    combos = [c for c in combinations(all_slots, 2) if C8.SLOT_SITE.get(c[0]) == C8.SLOT_SITE.get(c[1])]
    rows = []
    for seed in sorted(tracks):
        have = tracks[seed]
        for sv, su in combos:
            if sv not in have or su not in have:
                continue
            for pv, pu in product(have[sv].keys(), have[su].keys()):
                aligned = build.align_pair(have[sv][pv], have[su][pu])
                if aligned is None:
                    continue
                v_lat, v_lon, u_lat, u_lon, ref_frames = aligned
                row = {"route_seed": seed, "combo": f"{sv}-{su}", "car_v": sv, "ped_v": pv,
                       "car_u": su, "ped_u": pu}
                row.update(build.compute_all(v_lat, v_lon, u_lat, u_lon, ref_frames))
                row.update(C8.geo_features(v_lat, v_lon, u_lat, u_lon, egos.get((seed, sv)), egos.get((seed, su))))
                row["label"] = int(pv == pu)
                rows.append(row)
    return CW.clean(pd.DataFrame(rows))


# ------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="定位誤差對各方法的影響")
    ap.add_argument("runs", nargs="+", help="run 資料夾 (同一地圖、同一天氣)")
    ap.add_argument("--heading", default="0,0.5,1,2,5", help="航向誤差標準差 (度)，逗號分隔")
    ap.add_argument("--position", default="0.5,1,2", help="位置誤差標準差 (公尺)，逗號分隔")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    out_dir = a.out or os.path.join(a.runs[0], "C8_2", "localization_noise")
    os.makedirs(out_dir, exist_ok=True)
    report = []

    def log(s=""):
        print(s)
        report.append(s)

    build = C8.load_build_module()
    tracks, source, egos = C8.collect_tracks(a.runs, build)
    if not tracks:
        sys.exit("❌ 找不到可用的輪次 (需要 scenario.txt 與 inference_feedback_PLEM)")
    z = draw_errors(tracks)
    levels = [(float(h), 0.0) for h in a.heading.split(",") if h.strip()]
    levels += [(0.0, float(p)) for p in a.position.split(",") if p.strip() and float(p) > 0]
    if (0.0, 0.0) not in levels:
        levels.insert(0, (0.0, 0.0))

    log("=" * 78)
    log(f"定位誤差測試   資料: {', '.join(a.runs)}")
    log(f"種子 {len(tracks)} 個；誤差等級 (航向°, 位置 m): {levels}")
    log("=" * 78)

    data = {}
    for lv in levels:
        print(f"   ... 建立特徵：航向 {lv[0]}°、位置 {lv[1]} m", flush=True)
        t2, e2 = perturb(tracks, egos, z, *lv)
        data[lv] = build_pairs(t2, source, e2, build)
    clean = data[(0.0, 0.0)]
    folds = CW.seed_folds(set(clean["route_seed"].unique()))

    rows = []
    for lv in levels:
        print(f"   ... 評估：航向 {lv[0]}°、位置 {lv[1]} m", flush=True)
        noisy = data[lv]
        res_a = CW.evaluate(clean, {"t": noisy}, folds)["t"]           # (a) 無誤差訓練
        res_b = res_a if lv == (0.0, 0.0) else CW.evaluate(noisy, {"t": noisy}, folds)["t"]   # (b) 同等級誤差訓練
        for m in res_a:
            rows.append({"heading_deg": lv[0], "position_m": lv[1], "method": m.replace("+geo", ""),
                         "class": CW.method_class(m),
                         "f1_train_clean": res_a[m]["f1"], "f1_train_noisy": res_b[m]["f1"],
                         "auc_train_clean": res_a[m]["auc"], "auc_train_noisy": res_b[m]["auc"]})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, "loc_noise_methods.csv"), index=False, encoding="utf-8-sig")

    best = []
    for (h, p, cls), g in res.groupby(["heading_deg", "position_m", "class"]):
        best.append({"heading_deg": h, "position_m": p, "class": cls,
                     "f1_train_clean": g["f1_train_clean"].max(),
                     "best_clean": g.loc[g["f1_train_clean"].idxmax(), "method"],
                     "f1_train_noisy": g["f1_train_noisy"].max(),
                     "best_noisy": g.loc[g["f1_train_noisy"].idxmax(), "method"]})
    best = pd.DataFrame(best)
    best["class"] = pd.Categorical(best["class"], CW.CLASS_ORDER)
    best = best.sort_values(["class", "position_m", "heading_deg"]).reset_index(drop=True)
    best.to_csv(os.path.join(out_dir, "loc_noise_best_by_class.csv"), index=False, encoding="utf-8-sig")

    def lab(h, p):
        return "無誤差" if h == 0 and p == 0 else (f"航向{h:g}°" if p == 0 else f"位置{p:g}m")

    for col, title in [("f1_train_clean", "(a) 用無誤差資料訓練，測有誤差的資料"),
                       ("f1_train_noisy", "(b) 用同等級誤差的資料訓練與測試")]:
        log(f"\n每類最佳 F1 — {title}")
        hdr = f"{'類別':<12}" + "".join(f"{lab(h, p):>10}" for h, p in levels)
        log(hdr)
        for cls in CW.CLASS_ORDER:
            r = best[best["class"] == cls].set_index(["heading_deg", "position_m"])
            log(f"{cls:<12}" + "".join(f"{r.loc[(h, p), col]:>10.3f}" for h, p in levels))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        colors = {"門檻值": "#9AA5B1", "傳統": "#C9A66B", "ML(原5特徵)": "#6C8EBF", "ML+幾何": "#D9534F"}
        hs = sorted({h for h, p in levels if p == 0})
        ps = [0.0] + sorted({p for h, p in levels if h == 0 and p > 0})
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
        for ax, xs, key, xlabel in [(axes[0], hs, "heading_deg", "heading error sd (deg)"),
                                    (axes[1], ps, "position_m", "position error sd (m)")]:
            other = "position_m" if key == "heading_deg" else "heading_deg"
            for cls in CW.CLASS_ORDER:
                b = best[(best["class"] == cls) & (best[other] == 0)].set_index(key).reindex(xs)
                ax.plot(xs, b["f1_train_noisy"], "-o", color=colors[cls], label=f"{CW.CLASS_EN[cls]} (trained with noise)")
                ax.plot(xs, b["f1_train_clean"], "--", color=colors[cls], alpha=0.7)
            ax.set_xlabel(xlabel)
            ax.set_xticks(xs)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("best F1 per class")
        axes[0].set_title("Heading error  (dashed = trained on clean data)")
        axes[1].set_title("Position error  (dashed = trained on clean data)")
        axes[0].legend(fontsize=8, loc="lower left")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "loc_noise_f1.png"), dpi=130)
        plt.close(fig)
    except ImportError:
        log("⚠️ 未安裝 matplotlib，略過圖片。")

    with open(os.path.join(out_dir, "loc_noise_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    print(f"\n✅ 結果已存到 {out_dir}")


if __name__ == "__main__":
    main()
