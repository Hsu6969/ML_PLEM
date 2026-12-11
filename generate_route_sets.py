"""
generate_route_sets.py
======================
產生「行人軌跡設定集」：把每個路徑種子 (1 ~ N) 對應的三位行人路線寫成檔案，
讓每一輪用哪一組路線變成看得見、可以放進論文附錄的固定清單。

- 路線設定 (行人路線、JITTER) 從 map_configs.py 讀取，與採集程式用的是同一份。
- Town05 產生的結果與舊版完全相同 (已驗證 30 組一致)，已經跑完的輪次不受影響。

輸出：
  Town05      : route_sets.json / route_sets.csv (與舊版同一個檔案)
  其他地圖路口 : route_sets\\<town>_<site>.json / .csv

用法：
    python generate_route_sets.py                          # Town05，產生 30 組
    python generate_route_sets.py 40                       # Town05，產生 40 組
    python generate_route_sets.py 30 --town Town02         # Town02 所有已填好路線的路口
    python generate_route_sets.py 30 --town Town02 --site navy
"""
import os
import sys
import json
import csv
import argparse

import map_configs as MC

HERE = os.path.dirname(os.path.abspath(__file__))


def make_sets(n, town, site):
    cfg = MC.TOWNS[town]["sites"][site]
    sets = {}
    for seed in range(1, n + 1):
        rs = MC.make_routes(cfg["routes"], seed)
        for r in rs:
            r["waypoints"] = [[round(x, 4), round(y, 4)] for x, y in r["waypoints"]]
        sets[str(seed)] = rs
    return sets


def main(n, town="Town05", site="main"):
    if not MC.TOWNS[town]["sites"][site]["routes"]:
        print(f"⚠️ {town}/{site} 還沒有行人路線 (map_configs.py)，略過")
        return
    sets = make_sets(n, town, site)
    json_path = MC.route_set_path(town, site, HERE)
    csv_path = json_path[:-5] + ".csv"
    os.makedirs(os.path.dirname(json_path), exist_ok=True)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(sets, f, ensure_ascii=False, indent=1)

    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["route_set", "pedestrian", "start_x", "start_y", "end_x", "end_y",
                    "length_m", "speed_mps", "delay_s"])
        for seed, routes in sets.items():
            for r in routes:
                (x0, y0), (x1, y1) = r["waypoints"][0], r["waypoints"][-1]
                L = sum(((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
                        for a, b in zip(r["waypoints"][:-1], r["waypoints"][1:]))
                w.writerow([seed, r["id"], x0, y0, x1, y1, round(L, 2), r["speed"], r["delay"]])

    print(f"✅ {town}/{site}：已產生 {n} 組行人軌跡設定：")
    print(f"   {json_path}  (採集程式讀取用)")
    print(f"   {csv_path}   (可放進論文附錄)")
    print("\n前 3 組預覽：")
    for seed in list(sets)[:3]:
        print(f" 第 {seed} 組:")
        for r in sets[seed]:
            print(f"   {r['id']}: {r['waypoints'][0]} → {r['waypoints'][-1]}  "
                  f"speed={r['speed']}  delay={r['delay']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("n", nargs="?", type=int, default=30)
    ap.add_argument("--town", default="Town05")
    ap.add_argument("--site", default=None, help="不給 = 該地圖所有路口")
    a = ap.parse_args()
    for s in ([a.site] if a.site else list(MC.TOWNS[a.town]["sites"])):
        main(a.n, a.town, s)
