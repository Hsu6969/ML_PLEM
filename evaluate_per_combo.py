"""
evaluate_per_combo.py
=====================
把 reid_features_c8_2.csv 依車對 (combo，例如 A-B、A-C ... G-H) 拆開，
每一種車對各自跑一次 evaluate_all_methods_3groups.py 的三類方法比較，
再把 28 種車對整理成排序過的總表與圖。

排序規則：
  - 每種車對內：10 種方法依分數由高到低，從左到右排
  - 28 種車對：依「門檻值最佳 + 傳統最佳 + ML最佳」三者平均，由高到低，從上到下排
分數預設用 F1；想改用 Accuracy，把下面 METRIC 改成 "acc"。

用法：
    python evaluate_per_combo.py  D:\\...\\C8_2\\reid_features_c8_2.csv
    python evaluate_per_combo.py  D:\\...\\C8_2\\reid_features_c8_2.csv  --plot-only
        (--plot-only：不重跑評估，直接讀已經跑好的 combos\\*\\method_comparison_3groups.csv 重新排序畫圖)
    python evaluate_per_combo.py  D:\\...\\C8_2\\reid_features_c8_2.csv  --pooled [base|trad|geo|all]
        (--pooled：「合併訓練、逐車對報告」。不重新訓練，直接讀 evaluate_all_methods_3groups.py
         對整份 C8_2 資料做交叉驗證時存下的 oof_predictions*.csv，依車對拆開計算分數。
         所有車對用的是同一套門檻 / 同一個模型，最接近實際應用。輸出檔名前面加 pooled_)

輸出 (都在 C8_2 資料夾)：
  combos\\A-B\\method_ranking.png     該車對 10 種方法由高到低排列 (共 28 張)
  combos\\A-B\\method_comparison_3groups.csv / .png / eval_log.txt   原本的評估輸出
  per_combo_scores.csv        28 種車對總表 (已依三類最佳平均排序，含名次)
  per_combo_ranking.png       一張總覽：每列一種車對 (由上到下排名)，每列方法由左到右排名
  per_combo_heatmap.png       28 x 10 熱圖 (列依排名排序)
  per_combo_best3.png         每種車對三類最佳的長條圖 (依排名排序)

前提：與 evaluate_all_methods_3groups.py 放在同一資料夾。
"""
import os
import sys
import io
import contextlib
import importlib.util

import numpy as np
import pandas as pd

METRIC = "f1"            # "f1" 或 "acc"
METRIC_NAME = {"f1": "F1", "acc": "Accuracy"}[METRIC]

TYPE_EN = {"門檻值": "Threshold", "傳統": "Traditional", "ML": "ML"}
TYPE_COLOR = {"Threshold": "#F58518", "Traditional": "#E45756", "ML": "#4C78A8"}
METHOD_ORDER = ["DistOnly1", "DistOnly2", "DistAngle", "ED", "DTW", "LCSS",
                "SVM", "RandomForest", "XGBoost", "MLP"]


def load_eval_module():
    here = os.path.dirname(os.path.abspath(__file__))
    p = os.path.join(here, "evaluate_all_methods_3groups.py")
    if not os.path.exists(p):
        print("❌ 找不到 evaluate_all_methods_3groups.py，請放在同一資料夾")
        sys.exit(1)
    spec = importlib.util.spec_from_file_location("eval3", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run_one(ev, sub_csv, folder):
    """跑一種車對的三類方法評估，輸出存在 folder。"""
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            ev.main(sub_csv)
    finally:
        open(os.path.join(folder, "eval_log.txt"), "w", encoding="utf-8").write(buf.getvalue())
        try:
            import matplotlib.pyplot as plt
            plt.close("all")
        except ImportError:
            pass


def plot_method_ranking(res, combo, out_png, plt):
    """單一車對：10 種方法依分數由高到低，從左到右。"""
    r = res.sort_values(METRIC, ascending=False).reset_index(drop=True)
    colors = [TYPE_COLOR[TYPE_EN[t]] for t in r["type"]]
    err = r["f1_std"] if METRIC == "f1" and "f1_std" in r else None
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar(r["method"], r[METRIC], yerr=err, color=colors, capsize=4)
    lo = max(0, r[METRIC].min() - 0.1)
    ax.set_ylim(lo, 1.03)
    for i, v in enumerate(r[METRIC]):          # 數值寫在長條底部，不會被誤差線擋住
        ax.text(i, lo + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=9,
                color="white", fontweight="bold")
    ax.set_ylabel(f"{METRIC_NAME} (5-fold CV mean)")
    ax.set_title(f"{combo}: methods ranked by {METRIC_NAME} "
                 "(orange=Threshold, red=Traditional, blue=ML)")
    plt.xticks(rotation=20)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


METHOD_TYPE = {"DistOnly1": "門檻值", "DistOnly2": "門檻值", "DistAngle": "門檻值",
               "ED": "傳統", "DTW": "傳統", "LCSS": "傳統",
               "SVM": "ML", "RandomForest": "ML", "XGBoost": "ML", "MLP": "ML"}


def pooled_results(oof):
    """由 oof_predictions 依車對算出各方法的 acc / prec / recall / f1 (+ 各折 f1 的 std)。"""
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    methods = [c[5:] for c in oof.columns if c.startswith("pred_")]
    out = {}
    for c, sub in oof.groupby("combo"):
        y = sub["label"].astype(int).values
        rows = []
        for m in methods:
            pr = sub[f"pred_{m}"].astype(int).values
            fold_f1 = [f1_score(g["label"], g[f"pred_{m}"].astype(int), zero_division=0)
                       for _, g in sub.groupby("fold") if g["label"].sum() > 0]
            rows.append({"method": m, "type": METHOD_TYPE.get(m, "ML"),
                         "acc": accuracy_score(y, pr),
                         "prec": precision_score(y, pr, zero_division=0),
                         "recall": recall_score(y, pr, zero_division=0),
                         "f1": f1_score(y, pr, zero_division=0),
                         "f1_std": float(np.std(fold_f1)) if fold_f1 else np.nan})
        out[c] = pd.DataFrame(rows).sort_values(METRIC, ascending=False).reset_index(drop=True)
    return out


def main(csv_path, plot_only=False, pooled=None):
    df = pd.read_csv(csv_path)
    base = os.path.dirname(os.path.abspath(csv_path))
    combos = sorted(df["combo"].unique())
    prefix = "" if pooled is None else ("pooled_" if pooled == "base" else f"pooled_{pooled}_")
    pooled_res = None
    if pooled is not None:
        suffix = "" if pooled == "base" else f"_{pooled}"
        oof_csv = os.path.join(base, f"oof_predictions{suffix}.csv")
        if not os.path.exists(oof_csv):
            print(f"❌ 找不到 {oof_csv}")
            print(f"   請先跑: python evaluate_all_methods_3groups.py {csv_path}"
                  + ("" if pooled == "base" else f" --features {pooled}"))
            return
        pooled_res = pooled_results(pd.read_csv(oof_csv))
        plot_only = True
    ev = None if plot_only else load_eval_module()
    print("=" * 78)
    print(f"逐車對評估：{len(combos)} 種車對   指標: {METRIC_NAME}"
          + ("   (只重畫，不重跑評估)" if plot_only and pooled is None else "")
          + (f"   (合併訓練、逐車對報告，ML 特徵: {pooled})" if pooled is not None else ""))
    print("=" * 78)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None
        print("⚠️ 未安裝 matplotlib，只輸出表格")

    rows, per_combo_res = [], {}
    for i, c in enumerate(combos, 1):
        sub = df[df["combo"] == c]
        folder = os.path.join(base, "combos", c)
        os.makedirs(folder, exist_ok=True)
        res_csv = os.path.join(folder, "method_comparison_3groups.csv")

        if pooled_res is not None:
            if c not in pooled_res:
                continue
            res = pooled_res[c]
            res.to_csv(os.path.join(folder, f"{prefix}method_comparison.csv"),
                       index=False, encoding="utf-8-sig")
        elif not plot_only:
            sub_csv = os.path.join(folder, "reid_features.csv")
            sub.to_csv(sub_csv, index=False, encoding="utf-8-sig")
            try:
                run_one(ev, sub_csv, folder)
            except Exception as e:
                print(f"[{i:>2}/{len(combos)}] {c}: ❌ 失敗 {e}")
                continue
        if pooled_res is None:
            if not os.path.exists(res_csv):
                print(f"[{i:>2}/{len(combos)}] {c}: ⚠️ 找不到 {res_csv}")
                continue
            res = pd.read_csv(res_csv)
        per_combo_res[c] = res
        if plt is not None:
            plot_method_ranking(res, c, os.path.join(folder, f"{prefix}method_ranking.png"), plt)

        row = {"combo": c, "same_scene": int(sub["same_scene"].iloc[0]),
               "samples": len(sub), "pos": int(sub["label"].sum()),
               "n_seeds": sub["route_seed"].nunique()}
        for _, r in res.iterrows():
            row[r["method"]] = r[METRIC]
        for t, en in TYPE_EN.items():
            s = res[res["type"] == t].sort_values(METRIC, ascending=False)
            if len(s):
                row[f"best_{en}"] = s.iloc[0]["method"]
                row[f"best_{en}_score"] = s.iloc[0][METRIC]
        rows.append(row)
        print(f"[{i:>2}/{len(combos)}] {c}  樣本 {len(sub):>4}   "
              f"門檻 {row.get('best_Threshold_score', np.nan):.3f}  "
              f"傳統 {row.get('best_Traditional_score', np.nan):.3f}  "
              f"ML {row.get('best_ML_score', np.nan):.3f}")

    if not rows:
        print("❌ 沒有任何車對有結果")
        return

    # ---------- 總表：依三類最佳平均排序 ----------
    tab = pd.DataFrame(rows)
    methods = [m for m in METHOD_ORDER if m in tab.columns]
    best_cols = ["best_Threshold_score", "best_Traditional_score", "best_ML_score"]
    tab["avg_best3"] = tab[best_cols].mean(axis=1)
    tab["ML_minus_best_other"] = tab["best_ML_score"] - tab[best_cols[:2]].max(axis=1)
    tab = tab.sort_values("avg_best3", ascending=False).reset_index(drop=True)
    tab.insert(0, "rank", np.arange(1, len(tab) + 1))
    # 每種車對內方法名次 (1 = 最高)
    tab["method_order_high_to_low"] = [
        " > ".join(per_combo_res[c].sort_values(METRIC, ascending=False)["method"])
        for c in tab["combo"]]
    out_csv = os.path.join(base, prefix + "per_combo_scores.csv")
    tab.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # ---------- 文字摘要 ----------
    print("-" * 78)
    print(f"28 種車對排名 (依三類最佳 {METRIC_NAME} 平均，由高到低)：")
    print(f"{'名次':<5}{'車對':<7}{'平均':>7}{'門檻':>8}{'傳統':>8}{'ML':>8}   最高的方法")
    for r in tab.itertuples():
        star = "*" if r.same_scene else " "
        top = per_combo_res[r.combo].sort_values(METRIC, ascending=False).iloc[0]["method"]
        print(f"{r.rank:<5}{r.combo + star:<7}{r.avg_best3:>7.3f}{r.best_Threshold_score:>8.3f}"
              f"{r.best_Traditional_score:>8.3f}{r.best_ML_score:>8.3f}   {top}")
    print("  (* = 同場景車對)")
    for flag, name in [(1, "同場景車對"), (0, "跨場景車對")]:
        s = tab[tab["same_scene"] == flag]
        if len(s):
            print(f"{name}: 門檻 {s['best_Threshold_score'].mean():.3f}  "
                  f"傳統 {s['best_Traditional_score'].mean():.3f}  ML {s['best_ML_score'].mean():.3f}")
    print(f"ML 最佳贏過其他兩類最佳的車對: {(tab['ML_minus_best_other'] > 0).sum()} / {len(tab)}")

    # ---------- 圖 ----------
    if plt is not None:
        labels = [f"{r.rank}. {r.combo}{' *' if r.same_scene else ''}" for r in tab.itertuples()]
        n = len(tab)

        # (1) 排名總覽：列 = 車對 (上→下)，欄 = 該車對第 1~10 名的方法 (左→右)
        k = max(len(per_combo_res[c]) for c in tab["combo"])
        fig, ax = plt.subplots(figsize=(1.25 * k + 3.2, 0.42 * n + 1.6))
        allv = np.concatenate([per_combo_res[c][METRIC].values for c in tab["combo"]])
        vmin = np.nanmin(allv)
        for i, c in enumerate(tab["combo"]):
            r = per_combo_res[c].sort_values(METRIC, ascending=False).reset_index(drop=True)
            for j, rr in r.iterrows():
                col = TYPE_COLOR[TYPE_EN[rr["type"]]]
                alpha = 0.25 + 0.75 * (rr[METRIC] - vmin) / max(1e-9, 1.0 - vmin)
                ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=col, alpha=alpha,
                                           edgecolor="white", lw=1.5))
                ax.text(j + 0.5, i + 0.5, f"{rr['method']}\n{rr[METRIC]:.3f}",
                        ha="center", va="center", fontsize=6.5)
            ax.text(k + 0.15, i + 0.5, f"{tab.loc[i, 'avg_best3']:.3f}",
                    ha="left", va="center", fontsize=8, fontweight="bold")
        ax.set_xlim(0, k + 1)
        ax.set_ylim(n, 0)
        ax.set_xticks(np.arange(k) + 0.5)
        ax.set_xticklabels([f"#{j + 1}" for j in range(k)])
        ax.set_yticks(np.arange(n) + 0.5)
        ax.set_yticklabels(labels)
        ax.xaxis.tick_top()
        ax.text(k + 0.15, -0.3, "avg of\n3 best", fontsize=8, va="bottom")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"Vehicle pairs ranked by mean of 3 group-best {METRIC_NAME} (top→bottom); "
                     f"methods ranked high→low (left→right)\n"
                     "orange=Threshold  red=Traditional  blue=ML   (* = same scene)",
                     fontsize=10, pad=28)
        fig.tight_layout()
        fig.savefig(os.path.join(base, prefix + "per_combo_ranking.png"), dpi=140)
        plt.close(fig)

        # (2) 熱圖：列依排名，欄依固定方法順序
        M = tab[methods].values.astype(float)
        fig, ax = plt.subplots(figsize=(12, 0.38 * n + 1.5))
        im = ax.imshow(M, cmap="viridis", vmin=np.nanmin(M), vmax=1.0, aspect="auto")
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=30, ha="right")
        ax.set_yticks(range(n))
        ax.set_yticklabels(labels)
        mid = (np.nanmin(M) + 1) / 2
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if M[i, j] < mid else "black")
        ax.axvline(2.5, color="white", lw=2)
        ax.axvline(5.5, color="white", lw=2)
        ax.set_title(f"{METRIC_NAME} per vehicle pair (rows ranked, * = same scene)")
        fig.colorbar(im, ax=ax, fraction=0.03)
        fig.tight_layout()
        fig.savefig(os.path.join(base, prefix + "per_combo_heatmap.png"), dpi=130)
        plt.close(fig)

        # (3) 三類最佳長條：依排名由左到右
        x = np.arange(n)
        w = 0.27
        fig, ax = plt.subplots(figsize=(max(12, 0.55 * n), 5))
        for kk, en in enumerate(["Threshold", "Traditional", "ML"]):
            ax.bar(x + (kk - 1) * w, tab[f"best_{en}_score"], w, label=f"Best {en}",
                   color=TYPE_COLOR[en])
        ax.plot(x, tab["avg_best3"], "k.-", lw=1, label="Mean of 3")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{c}{'*' if s else ''}" for c, s in zip(tab["combo"], tab["same_scene"])],
                           rotation=45)
        lo = np.nanmin(tab[best_cols].values)
        ax.set_ylim(max(0, lo - 0.05), 1.0)
        ax.set_ylabel(f"{METRIC_NAME} (5-fold CV mean)")
        ax.set_title("Best of each group per vehicle pair, ranked by mean (* = same scene)")
        ax.legend(ncol=4)
        fig.tight_layout()
        fig.savefig(os.path.join(base, prefix + "per_combo_best3.png"), dpi=130)
        plt.close(fig)
        print(f"✅ 圖已存: {prefix}per_combo_ranking.png、{prefix}per_combo_heatmap.png、"
              f"{prefix}per_combo_best3.png、combos\\*\\{prefix}method_ranking.png")

    print(f"✅ 總表已存: {out_csv}")
    print("=" * 78)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--plot-only"]
    pooled = None
    if "--pooled" in args:
        i = args.index("--pooled")
        nxt = args[i + 1] if i + 1 < len(args) else ""
        if nxt in ("base", "trad", "geo", "all"):
            pooled = nxt
            args = args[:i] + args[i + 2:]
        else:
            pooled = "base"
            args = args[:i] + args[i + 1:]
    if not args:
        print("用法: python evaluate_per_combo.py <C8_2\\reid_features_c8_2.csv> "
              "[--plot-only | --pooled [base|trad|geo|all]]")
        sys.exit(1)
    main(args[0], plot_only="--plot-only" in sys.argv, pooled=pooled)
