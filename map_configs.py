"""
map_configs.py
==============
所有「地圖、車位、行人路線、天氣」設定集中在這一個檔案。
採集程式、route set 產生器、預覽工具、自動化程式都從這裡讀，不用在多個檔案各改一份。

座標一律是 CARLA 世界座標 (x, y)，單位公尺；yaw 單位度。
TownMap.pptx 的三角形方向對應 yaw：
    ▲ 朝上 = 0　　▶ 朝右 = 90　　▼ 朝下 = 180　　◀ 朝左 = -90
（括號內有寫角度的，例如 129, 238.5(-45)，以括號為準）

場景代號 = 兩個英文字母：第 1 個字母 = Z 車（藍），第 2 個字母 = Y 車（紅）。
同一張地圖內字母不可重複（C8_2 分析靠字母區分車位）。

status：
    "ok"      已實際跑過、確認可用
    "check"   座標來自 TownMap.pptx，尚未在 CARLA 驗證 → 先用 preview_site.py 檢查
    "todo"    PPT 缺資料（例如缺座標或沒寫行人路線），補齊前不能跑
"""
import math
import random

# ============================================================
# 天氣
# ============================================================
# 參數名稱與 carla.WeatherParameters 相同；舊版 CARLA 沒有的欄位會自動略過
WEATHERS = {
    "Clear":    dict(),   # 空的 = 原封不動用 ClearNoon，與目前 Town05 已採集的資料完全相同
    "Cloudy":   dict(cloudiness=80,  precipitation=0,   precipitation_deposits=0,  wind_intensity=20,
                     sun_altitude_angle=60, fog_density=0,  wetness=0),
    "MidRain":  dict(cloudiness=80,  precipitation=50,  precipitation_deposits=50, wind_intensity=40,
                     sun_altitude_angle=45, fog_density=0,  wetness=50),
    "HardRain": dict(cloudiness=100, precipitation=100, precipitation_deposits=90, wind_intensity=100,
                     sun_altitude_angle=45, fog_density=7,  wetness=100),
    "Fog":      dict(cloudiness=60,  precipitation=0,   precipitation_deposits=0,  wind_intensity=10,
                     sun_altitude_angle=45, fog_density=40, fog_distance=10, fog_falloff=1.0, wetness=0),
    "Sunset":   dict(cloudiness=10,  precipitation=0,   precipitation_deposits=0,  wind_intensity=10,
                     sun_altitude_angle=5,  fog_density=0,  wetness=0),       # 低角度陽光、逆光
    "Night":    dict(cloudiness=10,  precipitation=0,   precipitation_deposits=0,  wind_intensity=10,
                     sun_altitude_angle=-40, fog_density=0, wetness=0),      # 搭配車頭燈，見 NIGHT_HEADLIGHTS
}
# 夜晚時是否打開兩台車的近光燈（車子靜止停在路口，開燈比較接近真實情況）
NIGHT_HEADLIGHTS = True
# 論文建議先做這 4 種：基準、雨、能見度差、光線差
RECOMMENDED_WEATHERS = ["Clear", "HardRain", "Fog", "Night"]


_WEATHER_FIELDS = ["cloudiness", "precipitation", "precipitation_deposits", "wind_intensity",
                   "sun_azimuth_angle", "sun_altitude_angle", "fog_density", "fog_distance",
                   "fog_falloff", "wetness", "scattering_intensity", "mie_scattering_scale",
                   "rayleigh_scattering_scale", "dust_storm"]


def make_weather(carla, name):
    """以 ClearNoon 為底，只改 WEATHERS[name] 列出的欄位；回傳新的 carla.WeatherParameters。"""
    if name not in WEATHERS:
        raise ValueError(f"未知的天氣 '{name}'，可用: {', '.join(WEATHERS)}")
    base = carla.WeatherParameters.ClearNoon
    w = carla.WeatherParameters()
    for k in _WEATHER_FIELDS:                 # 複製一份，不去動到內建的 ClearNoon
        if hasattr(base, k):
            setattr(w, k, getattr(base, k))
    for k, v in WEATHERS[name].items():
        if hasattr(w, k):
            setattr(w, k, v)
        else:
            print(f"   (此版 CARLA 沒有天氣參數 {k}，略過)")
    return w


def weather_text(w):
    return ", ".join(f"{k}={getattr(w, k):g}" for k in _WEATHER_FIELDS if hasattr(w, k))


def is_night(name):
    return WEATHERS.get(name, {}).get("sun_altitude_angle", 90) < 0


def set_headlights(carla, vehicles, on=True):
    """夜晚打開近光燈 + 位置燈 (CARLA 0.9.10 以後才有)。"""
    if not hasattr(carla, "VehicleLightState"):
        return
    st = (carla.VehicleLightState.Position | carla.VehicleLightState.LowBeam) if on \
        else carla.VehicleLightState.NONE
    for v in vehicles:
        v.set_light_state(carla.VehicleLightState(st))


SPAWN_Z = (0.1, 0.3, 0.6)


def spawn_vehicle(world, bp, x, y, yaw, carla):
    """先試 z=0.1 (Town05 原本的高度，結果不變)；放不下就逐步抬高 (Town02 的路面較高，要 z=0.3)。
    車輛有物理效果，生成後會自己落到地面。回傳 (actor, 使用的 z)；全部失敗回傳 (None, None)。"""
    for z in SPAWN_Z:
        v = world.try_spawn_actor(bp, carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(yaw=yaw)))
        if v is not None:
            return v, z
    return None, None


# ============================================================
# 行人路線 (與原本 FIXED_ROUTES 格式相同)
# ============================================================
def _routes(p1, p2, p3, speeds=(1.30, 1.20, 1.35), delays=(0.0, 0.0, 0.5)):
    """p1/p2/p3 = [(x, y), (x, y), ...]；P1、P3 同方向並排 (困難案例)，P2 反方向。"""
    return [
        {"id": "P1", "bp": "walker.pedestrian.0001", "waypoints": p1, "speed": speeds[0], "delay": delays[0]},
        {"id": "P2", "bp": "walker.pedestrian.0002", "waypoints": p2, "speed": speeds[1], "delay": delays[1]},
        {"id": "P3", "bp": "walker.pedestrian.0003", "waypoints": p3, "speed": speeds[2], "delay": delays[2]},
    ]

# 隨機擾動 (與原本相同)：
#   lane = 整條路線往「垂直行走方向」平移；end = 起點、終點沿「行走方向」伸縮
JITTER = {"lane_x": 0.1, "end_y": 0.5, "speed": 0.1, "delay": 1.0}


# ============================================================
# 地圖設定
# ============================================================
TOWNS = {
    # ------------------------------------------------------------------
    "Town05": {
        "map": "Town05_Opt",
        "sites": {
            "main": {
                "status": "ok",
                "routes": _routes([(-61.4, -10.5), (-61.4, 12.5)],
                                  [(-60.4, 15.0), (-60.4, -8.5)],
                                  [(-59.4, -10.5), (-59.4, 11.5)]),
                "scenarios": {
                    "AB": {"Z": (-67.5, 2.75, 0),    "Y": (-67.5, 6.1, 0)},
                    "CD": {"Z": (-43.5, 19.1, -90),  "Y": (-47.0, 19.1, -90)},
                    "EF": {"Z": (-33.25, -4.2, 180), "Y": (-33.25, -1.0, 180)},
                    "GH": {"Z": (-51.0, -14.8, 90),  "Y": (-54.75, -14.8, 90)},
                },
            },
        },
    },
    # ------------------------------------------------------------------
    # Town01：PPT 只有車位座標，沒有行人路線座標 → 全部 todo
    "Town01": {
        "map": "Town01_Opt",
        "sites": {
            "yellow": {"status": "todo",   # ▲、▼ 兩台缺座標；行人路線未寫
                       "routes": None,
                       "scenarios": {"AB": {"Z": (92.25, 147.5, -90), "Y": (88.25, 116.5, 90)}}},
            "navy":   {"status": "todo", "routes": None,
                       "scenarios": {"CD": {"Z": (173.0, 55.5, 180), "Y": (154.0, 40.5, 90)}}},
            "red":    {"status": "todo", "routes": None,
                       "scenarios": {"EF": {"Z": (105.0, 195.0, 180), "Y": (92.25, 213.0, -90)}}},
            "white":  {"status": "todo", "routes": None,
                       "scenarios": {"GH": {"Z": (334.75, 182.0, 90), "Y": (338.0, 212.0, -90)}}},
            "black":  {"status": "todo", "routes": None,
                       "scenarios": {"IJ": {"Z": (353.0, -2.0, 180), "Y": (322.0, 2.0, 0)}}},
        },
    },
    # ------------------------------------------------------------------
    "Town02": {
        "map": "Town02_Opt",
        "sites": {
            # PPT：X:55,54,53｜Y:183.5~195.5,197 → 三條沿 y 走的路線，P2 由 197 往回走
            "yellow": {"status": "todo",   # ▲ 那台缺 x 座標 (,191.5)
                       "routes": _routes([(55.0, 183.5), (55.0, 195.5)],
                                         [(54.0, 197.0), (54.0, 185.5)],
                                         [(53.0, 183.5), (53.0, 194.5)]),
                       "scenarios": {"AB": {"Z": (59.0, 187.5, 180), "Y": (None, 191.5, 0)}}},
            # PPT：X:53,50,38｜Y:233~245,230,231 → L 形：P1 過支路 (x=53)，P2、P3 過主幹道 (y=230、231)
            # 2026-11-20 preview_site 確認：兩車可生成、三人都走到終點、都在鏡頭視野內
            "red":    {"status": "ok",
                       "routes": _routes([(53.0, 233.0), (53.0, 245.0)],
                                         [(50.0, 230.0), (38.0, 230.0)],
                                         [(38.0, 231.0), (50.0, 231.0)]),
                       "scenarios": {"CD": {"Z": (59.0, 237.0, 180), "Y": (46.0, 225.0, 90)}}},
            # PPT：X:128~140｜Y:229,230,231 → 三條沿 x 走的路線 (2026-11-20 preview 確認)
            "navy":   {"status": "ok",
                       "routes": _routes([(128.0, 229.0), (140.0, 229.0)],
                                         [(141.5, 230.0), (130.0, 230.0)],
                                         [(128.0, 231.0), (139.0, 231.0)]),
                       "scenarios": {"EF": {"Z": (132.0, 224.0, 90), "Y": (129.0, 238.5, -45)}}},
            # PPT：X:186.5~197｜Y:180,199,200 → 180 視為 198 的筆誤 (2026-11-20 preview 確認)
            "white":  {"status": "ok",
                       "routes": _routes([(186.5, 198.0), (197.0, 198.0)],
                                         [(198.5, 199.0), (188.5, 199.0)],
                                         [(186.5, 200.0), (196.0, 200.0)]),
                       "scenarios": {"GH": {"Z": (190.0, 175.0, 90), "Y": (194.0, 205.0, -90)}}},
        },
    },
    # ------------------------------------------------------------------
    "Town03": {
        "map": "Town03_Opt",
        "sites": {
            # PPT 的行人路線 (X:55,54,53 Y:183.5~195.5) 與 Town02 相同，看起來是複製未改 → todo
            "yellow": {"status": "todo", "routes": None,
                       "scenarios": {"AB": {"Z": (9.5, -121.25, -85), "Y": (6.0, -121.25, -85)}}},
        },
    },
}


# ============================================================
# 工具函式
# ============================================================
def find_scenario(town, scenario):
    """回傳 (site_name, site_cfg, poses)；poses = {"Z": (x,y,yaw), "Y": (x,y,yaw)}。"""
    if town not in TOWNS:
        raise ValueError(f"未知的地圖 '{town}'，可用: {', '.join(TOWNS)}")
    for site, cfg in TOWNS[town]["sites"].items():
        if scenario in cfg["scenarios"]:
            return site, cfg, cfg["scenarios"][scenario]
    all_sc = [s for c in TOWNS[town]["sites"].values() for s in c["scenarios"]]
    raise ValueError(f"{town} 沒有場景 '{scenario}'，可用: {', '.join(all_sc)}")


def check_ready(town, scenario, allow_check=True):
    """缺資料就丟出清楚的錯誤；status=check 只提醒。"""
    site, cfg, poses = find_scenario(town, scenario)
    problems = []
    if cfg["routes"] is None:
        problems.append("行人路線 (routes) 尚未填寫")
    for k in ("Z", "Y"):
        if any(v is None for v in poses[k]):
            problems.append(f"{k} 車座標有缺 {poses[k]}")
    if problems or cfg["status"] == "todo":
        raise ValueError(f"{town}/{site}/{scenario} 尚不能採集：" + ("；".join(problems) or "status=todo"))
    if cfg["status"] == "check" and not allow_check:
        raise ValueError(f"{town}/{site} 還沒驗證，請先執行 preview_site.py")
    return site, cfg, poses


def scenarios_of(town, ready_only=True):
    out = []
    for site, cfg in TOWNS[town]["sites"].items():
        for sc in cfg["scenarios"]:
            try:
                if ready_only:
                    check_ready(town, sc)
                out.append(sc)
            except ValueError:
                pass
    return out


def route_set_path(town, site, base_dir):
    """各地圖/路口各自一份 route set；Town05 沿用原本的 route_sets.json，舊資料不受影響。"""
    import os
    if town == "Town05" and site == "main":
        return os.path.join(base_dir, "route_sets.json")
    return os.path.join(base_dir, "route_sets", f"{town}_{site}.json")


def make_routes(fixed_routes, seed, jitter=JITTER):
    """依 seed 產生本輪路線。
    - 沿 y 走的路線：與原本 make_fixed_routes 的結果「完全相同」(Town05 舊 route set 不變)
    - 沿 x 走的路線：同樣的亂數順序，只是把「平移」改在 y、「伸縮」改在 x
    - 斜向路線：平移沿垂直方向、伸縮沿行走方向
    """
    rng = random.Random(seed)
    routes = []
    for r in fixed_routes:
        wps = [tuple(p) for p in r["waypoints"]]
        speed, delay = r["speed"], r["delay"]
        if seed > 0:
            lane = rng.uniform(-jitter["lane_x"], jitter["lane_x"])
            e0 = rng.uniform(-jitter["end_y"], jitter["end_y"])
            e1 = rng.uniform(-jitter["end_y"], jitter["end_y"])
            (x0, y0), (x1, y1) = wps[0], wps[-1]
            dx, dy = x1 - x0, y1 - y0
            if abs(dx) <= 1e-9:                       # 沿 y：與舊版完全一致
                lane_v, along_v = (1.0, 0.0), (0.0, 1.0)
            elif abs(dy) <= 1e-9:                     # 沿 x
                lane_v, along_v = (0.0, 1.0), (1.0, 0.0)
            else:                                     # 斜向
                L = math.hypot(dx, dy)
                along_v = (dx / L, dy / L)
                lane_v = (-along_v[1], along_v[0])
            wps = [(x + lane * lane_v[0], y + lane * lane_v[1]) for x, y in wps]
            wps[0] = (wps[0][0] + e0 * along_v[0], wps[0][1] + e0 * along_v[1])
            wps[-1] = (wps[-1][0] + e1 * along_v[0], wps[-1][1] + e1 * along_v[1])
            speed = round(speed + rng.uniform(-jitter["speed"], jitter["speed"]), 2)
            delay = max(0.0, round(delay + rng.uniform(-jitter["delay"], jitter["delay"]), 2))
        routes.append({"id": r["id"], "bp": r["bp"], "waypoints": list(wps),   # list of (x, y)
                       "speed": speed, "delay": delay})
    return routes


def summary():
    print("=" * 70)
    for town, t in TOWNS.items():
        print(f"{town} ({t['map']})")
        for site, cfg in t["sites"].items():
            scs = ", ".join(cfg["scenarios"])
            print(f"   {site:<7} status={cfg['status']:<6} 場景 {scs:<6} "
                  f"路線 {'有' if cfg['routes'] else '缺'}")
    print("天氣:", ", ".join(WEATHERS), "  (建議:", ", ".join(RECOMMENDED_WEATHERS) + ")")
    print("=" * 70)


if __name__ == "__main__":
    summary()
