"""
preview_site.py
===============
批次採集前，先檢查 map_configs.py 裡的車位與行人路線在 CARLA 裡能不能用。
（PPT 上的座標是手量的，車子可能卡到路緣、行人可能被欄杆擋住）

每個場景會做 4 件事：
  1. 生成兩台車：是否成功？是否要抬高才放得下？
  2. 路線經過的地面類型：人行道 / 車道 / 都不是 (可能是建築、欄杆、草地)
  3. 讓三位行人實際照路線走一次 (與採集程式相同的直接控制)：有沒有走到終點、卡在哪
  4. 拍照：俯視圖 (疊上車位、計畫路線、實際軌跡) + 兩台車各自的鏡頭畫面
     並統計每位行人「在每台車鏡頭視野內」的時間比例與距離

用法：
    python preview_site.py --town Town02 --site navy
    python preview_site.py --town Town02 --site navy --weather Night
    python preview_site.py --town Town02                  # 該地圖所有路口
    python preview_site.py --town Town05 --site main      # 舊場景，可用來確認這支程式本身正確

輸出：preview/<town>_<site>_<weather>/  (圖片 + report.txt)
"""
import argparse
import math
import os
import queue
import sys

import numpy as np
import cv2
import carla

import map_configs as MC

FIXED_DELTA = 0.05
CAM_FOV = 90.0           # 與採集程式相同 (RGB 相機預設)
CAM_Z = 1.5
CAR_IMG = 1280
TOP_IMG = 1600
VISIBLE_DIST = 45.0      # 超過這個距離，YOLO 框通常太小，視為看不到
ARRIVE_DIST = 0.4
STUCK_SECONDS = 4.0
STEP_CHECK_SEC, STEP_MIN_RATIO, JUMP_COOLDOWN = 0.4, 0.35, 1.0
STEP_UP_HEIGHT, STEP_UP_FORWARD = 0.25, 0.35
PED_COLORS = {"P1": (0, 200, 0), "P2": (0, 140, 255), "P3": (255, 0, 200)}   # BGR


# ------------------------------------------------------------
def get_world(client, map_name):
    world = client.get_world()
    if not world.get_map().name.endswith(map_name):
        print(f"🗺️ 載入地圖 {map_name} ...")
        world = client.load_world(map_name)
    s = world.get_settings()
    if s.synchronous_mode:
        s.synchronous_mode, s.fixed_delta_seconds = False, None
        world.apply_settings(s)
    leftovers = [a for a in world.get_actors()
                 if a.type_id.split(".")[0] in ("sensor", "walker", "vehicle", "controller")]
    if leftovers:
        client.apply_batch_sync([carla.command.DestroyActor(a) for a in leftovers])
    world.wait_for_tick()
    try:
        world.unload_map_layer(carla.MapLayer.ParkedVehicles)
    except Exception:
        pass
    return world


def spawn_vehicle(world, bp, x, y, yaw):
    """與採集程式用同一個函式 (map_configs.spawn_vehicle)，結果一致。"""
    return MC.spawn_vehicle(world, bp, x, y, yaw, carla)


def ground_types(carla_map, wps, step=0.5):
    """沿路線每 step 公尺查一次地面類型。"""
    counts = {}
    bad = []
    for (x0, y0), (x1, y1) in zip(wps[:-1], wps[1:]):
        L = math.hypot(x1 - x0, y1 - y0)
        n = max(1, int(L / step))
        for i in range(n + 1):
            x, y = x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n
            wp = carla_map.get_waypoint(carla.Location(x=x, y=y, z=0.5), project_to_road=False,
                                        lane_type=carla.LaneType.Any)
            name = str(wp.lane_type) if wp is not None else "None"
            counts[name] = counts.get(name, 0) + 1
            if wp is None:
                bad.append((round(x, 1), round(y, 1)))
    return counts, bad


def spawn_walkers(world, bpl, routes):
    active = []
    for r in routes:
        bp = bpl.find(r["bp"])
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "true")
        (x0, y0), (x1, y1) = r["waypoints"][0], r["waypoints"][1]
        L = math.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        yaw = math.degrees(math.atan2(uy, ux))
        actor, used = None, None
        for fwd in [i * 0.5 for i in range(9)]:
            for lat in (0.0, 0.3, -0.3):
                sx, sy = x0 + ux * fwd - uy * lat, y0 + uy * fwd + ux * lat
                for z in (1.0, 1.5):
                    actor = world.try_spawn_actor(bp, carla.Transform(carla.Location(x=sx, y=sy, z=z),
                                                                      carla.Rotation(yaw=yaw)))
                    if actor is not None:
                        used = (sx, sy)
                        break
                if actor: break
            if actor: break
        wps = [tuple(p) for p in r["waypoints"]]
        shift = None
        if actor is not None and math.hypot(used[0] - x0, used[1] - y0) > 0.01:
            shift = math.hypot(used[0] - x0, used[1] - y0)
            wps[0] = used
        active.append({"name": r["id"], "actor": actor, "waypoints": wps, "wp_idx": 1,
                       "speed": r["speed"], "delay": r["delay"], "is_finished": actor is None,
                       "spawn_shift": shift, "result": "生成失敗" if actor is None else "",
                       "last_pos": None, "still_since": None, "chk_pos": None, "chk_time": None,
                       "last_jump": -99.0, "n_jumps": 0, "trace": []})
    return active


def stop(p):
    p["actor"].apply_control(carla.WalkerControl(direction=carla.Vector3D(0, 0, 0), speed=0.0))


def update_walkers(active, t):
    """與採集程式 update_walkers 相同的邏輯 (直線直接控制 + 跨台階輔助 + 卡住偵測)。"""
    for p in active:
        if p["is_finished"]:
            continue
        loc = p["actor"].get_location()
        p["trace"].append((loc.x, loc.y))
        if t < p["delay"]:
            stop(p); continue
        tx, ty = p["waypoints"][p["wp_idx"]]
        dx, dy = tx - loc.x, ty - loc.y
        dist = math.hypot(dx, dy)
        if dist < ARRIVE_DIST:
            if p["wp_idx"] < len(p["waypoints"]) - 1:
                p["wp_idx"] += 1; continue
            stop(p); p["is_finished"] = True; p["result"] = f"到達終點 ({t:.1f}s)"
            continue
        if p["chk_pos"] is None:
            p["chk_pos"], p["chk_time"] = (loc.x, loc.y), t
        elif t - p["chk_time"] >= STEP_CHECK_SEC:
            moved = math.hypot(loc.x - p["chk_pos"][0], loc.y - p["chk_pos"][1])
            if moved < STEP_MIN_RATIO * p["speed"] * (t - p["chk_time"]) and t - p["last_jump"] >= JUMP_COOLDOWN:
                p["actor"].set_location(carla.Location(x=loc.x + dx / dist * STEP_UP_FORWARD,
                                                       y=loc.y + dy / dist * STEP_UP_FORWARD,
                                                       z=loc.z + STEP_UP_HEIGHT))
                p["last_jump"] = t; p["n_jumps"] += 1
            p["chk_pos"], p["chk_time"] = (loc.x, loc.y), t
        p["actor"].apply_control(carla.WalkerControl(direction=carla.Vector3D(dx / dist, dy / dist, 0.0),
                                                     speed=p["speed"]))
        if p["last_pos"] is None or math.hypot(loc.x - p["last_pos"][0], loc.y - p["last_pos"][1]) > 0.3:
            p["last_pos"], p["still_since"] = (loc.x, loc.y), t
        elif t - p["still_since"] > STUCK_SECONDS:
            stop(p); p["is_finished"] = True
            p["result"] = f"卡住 於 ({loc.x:.1f},{loc.y:.1f})"


def in_view(car_tf, x, y):
    """行人是否在這台車鏡頭的水平視野內；回傳 (是否在視野, 距離, 偏角)。"""
    cl = car_tf.location
    dx, dy = x - cl.x, y - cl.y
    d = math.hypot(dx, dy)
    ang = math.degrees(math.atan2(dy, dx)) - car_tf.rotation.yaw
    ang = (ang + 180) % 360 - 180
    return abs(ang) < CAM_FOV / 2 and d < VISIBLE_DIST, d, ang


def snap(world, bp, tf, attach=None, n_ticks=3):
    """在同步模式下拍一張照片，回傳 BGR 影像。"""
    q = queue.Queue()
    cam = world.spawn_actor(bp, tf, attach_to=attach) if attach else world.spawn_actor(bp, tf)
    cam.listen(q.put)
    img = None
    for _ in range(n_ticks):
        world.tick()
        try:
            while True:
                img = q.get(timeout=2.0 if img is None else 0.05)
        except queue.Empty:
            pass
    cam.stop(); cam.destroy()
    if img is None:
        return None
    return np.frombuffer(img.raw_data, dtype=np.uint8).reshape(img.height, img.width, 4)[:, :, :3].copy()


def top_projector(cx, cy, cam_h, ground_z):
    """俯視相機 (pitch=-90, yaw=0)：畫面上方 = 世界 +x (與 PPT 的 ▲ yaw=0 相同)，右方 = 世界 +y。"""
    f = TOP_IMG / (2 * math.tan(math.radians(CAM_FOV / 2)))
    h = cam_h - ground_z

    def P(x, y):
        return int(round(TOP_IMG / 2 + (y - cy) * f / h)), int(round(TOP_IMG / 2 - (x - cx) * f / h))
    return P


def draw_overlay(img, P, cars, routes, walkers):
    for p in routes:
        pts = [P(x, y) for x, y in p["waypoints"]]
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.arrowedLine(img, a, b, (255, 255, 255), 2, tipLength=0.04)
    for w in walkers:
        c = PED_COLORS.get(w["name"], (0, 255, 255))
        if len(w["trace"]) > 1:
            cv2.polylines(img, [np.array([P(x, y) for x, y in w["trace"]], np.int32)], False, c, 4)
        if w["trace"]:
            q = P(*w["trace"][-1])
            cv2.putText(img, w["name"], (q[0] + 8, q[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0, c, 3)
    for letter, (x, y, yaw), ok in cars:
        q = P(x, y)
        col = (0, 255, 0) if ok else (0, 0, 255)
        r = math.radians(yaw)   # 世界 (cos, sin) → 畫面 (右 = sin, 上 = cos)
        tip = (int(q[0] + 30 * math.sin(r)), int(q[1] - 30 * math.cos(r)))
        cv2.arrowedLine(img, q, tip, col, 4, tipLength=0.4)
        # 鏡頭視野 (±45°, VISIBLE_DIST)
        for s in (-1, 1):
            rr = math.radians(yaw + s * CAM_FOV / 2)
            e = P(x + VISIBLE_DIST * math.cos(rr), y + VISIBLE_DIST * math.sin(rr))
            cv2.line(img, q, e, (0, 255, 255), 1)
        cv2.putText(img, letter, (q[0] + 10, q[1] + 30), cv2.FONT_HERSHEY_SIMPLEX, 1.3, col, 4)
    return img


# ------------------------------------------------------------
def preview_site(client, town, site, weather, seed, out_root, max_sec):
    tcfg = MC.TOWNS[town]
    scfg = tcfg["sites"][site]
    out = os.path.join(out_root, f"{town}_{site}_{weather}")
    os.makedirs(out, exist_ok=True)
    rep = []

    def log(s=""):
        print(s); rep.append(s)

    log(f"===== {town} / {site}  (status={scfg['status']})  天氣={weather}  route_seed={seed} =====")
    world = get_world(client, tcfg["map"])
    carla_map = world.get_map()
    bpl = world.get_blueprint_library()
    origin = world.get_settings()
    w = MC.make_weather(carla, weather)
    world.set_weather(w)
    s = world.get_settings()
    s.synchronous_mode, s.fixed_delta_seconds = True, FIXED_DELTA
    world.apply_settings(s)

    actors = []
    try:
        # ---- 1. 車輛 ----
        cars = []   # (letter, (x,y,yaw), vehicle or None)
        colors = {"Z": "0,0,255", "Y": "255,0,0"}
        for sc, poses in scfg["scenarios"].items():
            for k, letter in (("Z", sc[0]), ("Y", sc[1])):
                x, y, yaw = poses[k]
                if x is None or y is None or yaw is None:
                    log(f"🚗 {letter} ({k}): 座標不完整 {poses[k]} → 略過")
                    continue
                bp = bpl.find("vehicle.tesla.model3")
                bp.set_attribute("color", colors[k])
                v, z = spawn_vehicle(world, bp, x, y, yaw)
                if v is None:
                    log(f"🚗 {letter} ({x},{y},yaw={yaw}): ❌ 生成失敗 (撞到路緣/建築/其他車？請微調座標)")
                elif z > 0.1:
                    log(f"🚗 {letter} ({x},{y},yaw={yaw}): ✓ (路面較高，自動抬到 z={z} 生成，車子會自己落地)")
                else:
                    log(f"🚗 {letter} ({x},{y},yaw={yaw}): ✓")
                if v is not None:
                    actors.append(v)
                cars.append((letter, (x, y, yaw), v))
        if MC.is_night(weather):
            MC.set_headlights(carla, [c[2] for c in cars if c[2] is not None])
        for _ in range(10):
            world.tick()
        for letter, (x, y, yaw), v in cars:
            if v is not None:
                tf = v.get_transform()
                moved = math.hypot(tf.location.x - x, tf.location.y - y)
                if moved > 0.3 or abs(((tf.rotation.yaw - yaw) + 180) % 360 - 180) > 3:
                    log(f"   ⚠️ {letter} 落地後位置偏了 {moved:.2f} m / yaw={tf.rotation.yaw:.1f}")

        # ---- 2. 路線地面 + 3. 實際走一次 ----
        routes = MC.make_routes(scfg["routes"], seed) if scfg["routes"] else []
        walkers = []
        if not routes:
            log("🚶 這個路口還沒有行人路線 → 只檢查車位與拍照")
        else:
            for r in routes:
                cnt, bad = ground_types(carla_map, r["waypoints"])
                txt = ", ".join(f"{k}:{v}" for k, v in sorted(cnt.items(), key=lambda kv: -kv[1]))
                log(f"🛣️ {r['id']} {r['waypoints'][0]} → {r['waypoints'][-1]}  地面 [{txt}]"
                    + (f"  (None = 不在 OpenDRIVE 車道/人行道內，例如路口轉角的鋪面；"
                       f"僅供參考，能不能走以下面實際行走結果為準) {bad[:3]}{'…' if len(bad) > 3 else ''}"
                       if bad else ""))
            walkers = spawn_walkers(world, bpl, routes)
            actors += [p["actor"] for p in walkers if p["actor"] is not None]
            for _ in range(10):
                world.tick()

        vis = {(c[0], p["name"]): [0, 0, 1e9, 0] for c in cars if c[2] for p in walkers}   # in, total, dmin, dmax
        n_ticks = int(max_sec / FIXED_DELTA)
        snap_tick = None
        if walkers:
            durs = [p["delay"] + sum(math.hypot(b[0] - a[0], b[1] - a[1])
                                     for a, b in zip(p["waypoints"][:-1], p["waypoints"][1:])) / p["speed"]
                    for p in walkers]
            snap_tick = int(0.45 * max(durs) / FIXED_DELTA)
        cam_imgs = {}
        car_bp = bpl.find("sensor.camera.rgb")
        car_bp.set_attribute("image_size_x", str(CAR_IMG)); car_bp.set_attribute("image_size_y", str(CAR_IMG))
        car_bp.set_attribute("fov", str(CAM_FOV))
        for k in ("bloom_intensity", "lens_flare_intensity", "motion_blur_intensity"):
            if car_bp.has_attribute(k):
                car_bp.set_attribute(k, "0.0")

        def take_car_snaps():
            for letter, _, v in cars:
                if v is not None:
                    cam_imgs[letter] = snap(world, car_bp, carla.Transform(carla.Location(z=CAM_Z)), attach=v)

        for i in range(n_ticks if walkers else 0):
            t = i * FIXED_DELTA
            update_walkers(walkers, t)
            world.tick()
            for letter, _, v in cars:
                if v is None:
                    continue
                tf = v.get_transform()
                for p in walkers:
                    if p["actor"] is None or t < p["delay"] or (p["is_finished"] and "到達" in p["result"]):
                        continue
                    loc = p["actor"].get_location()
                    ok, d, _ = in_view(tf, loc.x, loc.y)
                    st = vis[(letter, p["name"])]
                    st[1] += 1; st[0] += ok
                    if ok:
                        st[2], st[3] = min(st[2], d), max(st[3], d)
            if i == snap_tick:
                take_car_snaps()
            if all(p["is_finished"] for p in walkers):
                break
        for p in walkers:
            if not p["result"]:
                p["result"] = f"時間到 ({max_sec}s) 仍未到終點"
            extra = []
            if p["spawn_shift"]:
                extra.append(f"起點被擋，往前挪 {p['spawn_shift']:.1f} m 才生成")
            if p["n_jumps"]:
                extra.append(f"跨台階 {p['n_jumps']} 次")
            mark = "✓" if "到達" in p["result"] else "❌"
            log(f"🚶 {p['name']}: {mark} {p['result']}" + (f"  ({'；'.join(extra)})" if extra else ""))

        if walkers:
            log("👀 行人在鏡頭視野內的時間比例 (水平 ±45°、距離 < %.0f m；未計算遮擋)" % VISIBLE_DIST)
            for letter, _, v in cars:
                if v is None:
                    continue
                parts = []
                for p in walkers:
                    a, n, dmin, dmax = vis[(letter, p["name"])]
                    pct = 100 * a / n if n else 0
                    parts.append(f"{p['name']} {pct:3.0f}%" + (f" ({dmin:.0f}~{dmax:.0f} m)" if a else ""))
                log(f"   {letter}: " + " | ".join(parts))
        if not cam_imgs:
            take_car_snaps()

        # ---- 4. 俯視圖 ----
        xs = [c[1][0] for c in cars] + [x for r in routes for x, _ in r["waypoints"]]
        ys = [c[1][1] for c in cars] + [y for r in routes for _, y in r["waypoints"]]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        half = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 + 8
        gz = np.mean([c[2].get_location().z for c in cars if c[2] is not None]) if any(c[2] for c in cars) else 0.0
        cam_h = gz + half / math.tan(math.radians(CAM_FOV / 2))
        top_bp = bpl.find("sensor.camera.rgb")
        top_bp.set_attribute("image_size_x", str(TOP_IMG)); top_bp.set_attribute("image_size_y", str(TOP_IMG))
        top_bp.set_attribute("fov", str(CAM_FOV))
        top = snap(world, top_bp, carla.Transform(carla.Location(x=cx, y=cy, z=cam_h), carla.Rotation(pitch=-90, yaw=0)))
        if top is not None:
            cv2.imwrite(os.path.join(out, "top_raw.png"), top)
            P = top_projector(cx, cy, cam_h, gz)
            ov = draw_overlay(top.copy(), P, [(c[0], c[1], c[2] is not None) for c in cars], routes, walkers)
            cv2.imwrite(os.path.join(out, "top_overlay.png"), ov)
        for letter, im in cam_imgs.items():
            if im is not None:
                cv2.imwrite(os.path.join(out, f"cam_{letter}.png"), im)
        log(f"🖼️ 圖片已存到 {out}")
        log(f"   天氣參數: {MC.weather_text(w)}")
    finally:
        try:
            client.apply_batch_sync([carla.command.DestroyActor(a) for a in actors])
        except Exception:
            pass
        world.apply_settings(origin)
        with open(os.path.join(out, "report.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(rep) + "\n")


def main():
    ap = argparse.ArgumentParser(description="檢查 map_configs.py 的車位與行人路線")
    ap.add_argument("--town", required=True, help=f"{', '.join(MC.TOWNS)}")
    ap.add_argument("--site", default=None, help="路口名稱；不給 = 該地圖全部")
    ap.add_argument("--weather", default="Clear", help=f"{', '.join(MC.WEATHERS)}")
    ap.add_argument("--seed", type=int, default=0, help="route seed (0 = 基準路線)")
    ap.add_argument("--max-sec", type=float, default=40.0, help="最多模擬幾秒 (與採集程式相同)")
    ap.add_argument("--out", default="preview")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    a = ap.parse_args()
    if a.town not in MC.TOWNS:
        sys.exit(f"未知的地圖 {a.town}")
    if a.weather not in MC.WEATHERS:
        sys.exit(f"未知的天氣 {a.weather}")
    sites = [a.site] if a.site else list(MC.TOWNS[a.town]["sites"])
    client = carla.Client(a.host, a.port)
    client.set_timeout(60.0)
    for s in sites:
        preview_site(client, a.town, s, a.weather, a.seed, a.out, a.max_sec)
        print()


if __name__ == "__main__":
    main()
