"""
evaluate_unseen_slot.py
=======================
「沒看過的車位」測試 (leave-one-slot-out)：
  對每個車位 X (A~H)：
    訓練資料 = 所有「不包含 X」的車對 (21 組)
    測試資料 = 所有「包含 X」的車對 (7 組)
  門檻值 / 傳統方法的門檻、ML 模型都只用訓練資料學，再套到 X 的車對上。
回答的問題：方法換到一個從沒見過的停車位置，還能不能用？

用法：
    python evaluate_unseen_slot.py  D:\\...\\C8_2\\reid_features_c8_2.csv
    python evaluate_unseen_slot.py  D:\\...\\C8_2\\reid_features_c8_2.csv  --features all

輸出 (C8_2 資料夾)：
  unseen_slot_results[_<特徵組>].csv   8 個車位 x 10 種方法的 F1 / Acc
  unseen_slot_f1[_<特徵組>].png        熱圖

前提：與 evaluate_all_methods_3groups.py (新版) 放在同一資料夾。
"""
import os
import sys
import importlib.util
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score

warnings.filterwarnings("ignore")

METHODS = ["DistOnly1", "DistOnly2", "DistAngle", "ED", "DTW", "LCSS",
           "SVM", "RandomForest", "XGBoost", "MLP"]


def load_eval_module():
    here = os.path.dirname(os.path.abspath(__file__))
    p = os.path.join(here, "evaluate_all_methods_3groups.py")
    spec = importlib.util.spec_from_file_location("eval3", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    if not hasattr(m, "FEATURE_SETS"):
        print("❌ 請先換成新版 evaluate_all_methods_3groups.py (含 FEATURE_SETS)")
        sys.exit(1)
    return m


def predict_all(ev, df, tr, te, feats):
    """回傳 {方法: 測試資料的預測 0/1}。"""
    y = df["label"].astype(int).values
    dist = df["f3_mean_dist"].values.astype(float)
    direc = df["f4_dir_consistency"].values.astype(float)
    out = {}
    out["DistOnly1"], _ = ev.dist_only1_fit_predict(dist[tr], y[tr], dist[te])
    out["DistOnly2"], _ = ev.dist_only2_fit_predict(dist[tr], y[tr], dist[te])
    out["DistAngle"], _ = ev.dist_angle_fit_predict(dist[tr], y[tr], direc[tr], dist[te], direc[te])
    for disp, col, kind in [("ED", "ed_dist", "d"), ("DTW", "dtw_dist", "d"), ("LCSS", "lcss_sim", "s")]:
        s = df[col].values.astype(float)
        s = s if kind == "s" else -s
        thr = ev.best_threshold_generic(s[tr], y[tr], lambda a, t: (a >= t).astype(int))
        out[disp] = (s[te] >= thr).astype(int)
    X = df[feats].values
    for name, pipe in ev.build_ml_models().items():
        pipe.fit(X[tr], y[tr])
        out[name] = pipe.predict(X[te])
    return out


def main(csv_path, fset="base"):
    ev = load_eval_module()
    feats = ev.FEATURE_SETS[fset]
    suffix = "" if fset == "base" else f"_{fset}"
    df = pd.read_csv(csv_path).replace([np.inf, -np.inf], np.nan)
    need = list(dict.fromkeys(feats + ["ed_dist", "dtw_dist", "lcss_sim",
                                       "f3_mean_dist", "f4_dir_consistency", "label"]))
    df = df.dropna(subset=need).reset_index(drop=True)
    y = df["label"].astype(int).values
    slots = sorted(set(df["car_v"]) | set(df["car_u"]))
    print("=" * 78)
    print(f"沒看過的車位測試 (leave-one-slot-out)   ML 特徵: {fset}   樣本 {len(df)}")
    print("=" * 78)

    rows = []
    for x in slots:
        has_x = ((df["car_v"] == x) | (df["car_u"] == x)).values
        tr, te = np.where(~has_x)[0], np.where(has_x)[0]
        preds = predict_all(ev, df, tr, te, feats)
        row = {"slot": x, "test_pairs": len(te), "train_pairs": len(tr)}
        for m in METHODS:
            if m in preds:
                row[f"{m}_f1"] = f1_score(y[te], preds[m], zero_division=0)
                row[f"{m}_acc"] = accuracy_score(y[te], preds[m])
        rows.append(row)
        best = max((m for m in METHODS if f"{m}_f1" in row), key=lambda m: row[f"{m}_f1"])
        print(f"車位 {x}: 測試 {len(te):>4} 對   "
              + "  ".join(f"{m} {row[f'{m}_f1']:.3f}" for m in ["DistOnly1", "DistAngle", "DTW"])
              + "  |  " + "  ".join(f"{m} {row[f'{m}_f1']:.3f}" for m in ["SVM", "RandomForest", "XGBoost", "MLP"]
                                    if f"{m}_f1" in row)
              + f"   最佳 {best}")

    res = pd.DataFrame(rows)
    mean_row = {"slot": "平均", "test_pairs": res["test_pairs"].sum(), "train_pairs": np.nan}
    for c in res.columns:
        if c.endswith("_f1") or c.endswith("_acc"):
            mean_row[c] = res[c].mean()
    res = pd.concat([res, pd.DataFrame([mean_row])], ignore_index=True)
    base = os.path.dirname(os.path.abspath(csv_path))
    out_csv = os.path.join(base, f"unseen_slot_results{suffix}.csv")
    res.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print("-" * 78)
    m = res.iloc[-1]
    groups = {"門檻值": ["DistOnly1", "DistOnly2", "DistAngle"], "傳統": ["ED", "DTW", "LCSS"],
              "ML": ["SVM", "RandomForest", "XGBoost", "MLP"]}
    for g, ms in groups.items():
        ms = [k for k in ms if f"{k}_f1" in res.columns]
        b = max(ms, key=lambda k: m[f"{k}_f1"])
        print(f"8 個車位平均  {g:<4} 最佳: {b} F1 {m[f'{b}_f1']:.3f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ms = [k for k in METHODS if f"{k}_f1" in res.columns]
        M = res[[f"{k}_f1" for k in ms]].values.astype(float)
        fig, ax = plt.subplots(figsize=(12, 0.5 * len(res) + 1.5))
        im = ax.imshow(M, cmap="viridis", vmin=np.nanmin(M), vmax=1.0, aspect="auto")
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels(ms, rotation=30, ha="right")
        ax.set_yticks(range(len(res)))
        ax.set_yticklabels([f"unseen {s}" if s != "平均" else "mean" for s in res["slot"]])
        mid = (np.nanmin(M) + 1) / 2
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=8,
                        color="white" if M[i, j] < mid else "black")
        ax.axvline(2.5, color="white", lw=2)
        ax.axvline(5.5, color="white", lw=2)
        ax.axhline(len(res) - 1.5, color="white", lw=2)
        ax.set_title(f"F1 on an unseen vehicle position (leave-one-slot-out), ML features: {fset}")
        fig.colorbar(im, ax=ax, fraction=0.03)
        fig.tight_layout()
        fig.savefig(os.path.join(base, f"unseen_slot_f1{suffix}.png"), dpi=130)
        plt.close(fig)
    except ImportError:
        pass
    print(f"✅ 已存: {out_csv}")
    print("=" * 78)


if __name__ == "__main__":
    args = sys.argv[1:]
    fset = "base"
    if "--features" in args:
        i = args.index("--features")
        fset = args[i + 1]
        args = args[:i] + args[i + 2:]
    if not args:
        print("用法: python evaluate_unseen_slot.py <C8_2\\reid_features_c8_2.csv> [--features base|trad|geo|all]")
        sys.exit(1)
    main(args[0], fset)
