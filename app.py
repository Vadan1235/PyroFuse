import base64
import io
import json
import math
import random
from datetime import datetime
from pathlib import Path

import folium
import streamlit as st
from PIL import Image
from streamlit_folium import st_folium

from wildfire_fusion import WildfireFusionEngine

st.set_page_config(
    page_title="PyroFuse — Drone Wildfire Early-Warning",
    page_icon="🔥",
    layout="wide",
)

DRONE_SVG = """
<div style="
    width:36px;height:36px;border-radius:50%;
    background:#0f172a;border:2px solid #38bdf8;
    display:flex;align-items:center;justify-content:center;
    box-shadow:0 0 10px rgba(56,189,248,0.85);">
  <svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="#38bdf8" stroke-width="2">
    <circle cx="6" cy="6" r="3"/>
    <circle cx="18" cy="6" r="3"/>
    <circle cx="6" cy="18" r="3"/>
    <circle cx="18" cy="18" r="3"/>
    <line x1="8.2" y1="8.2" x2="15.8" y2="15.8"/>
    <line x1="15.8" y1="8.2" x2="8.2" y2="15.8"/>
    <circle cx="12" cy="12" r="2.2" fill="#f8fafc" stroke="none"/>
  </svg>
</div>
"""

PRESET_LOCATIONS = {
    "Palangkaraya, Central Kalimantan": (-2.21, 113.92),
    "Pekanbaru, Riau (Sumatra)": (0.51, 101.45),
    "Montesinho Park, Portugal (Dataset Origin)": (41.80, -6.75),
    "Paradise, California": (39.76, -121.62),
    "Custom Coordinates": (0.0, 0.0),
}

PATROL_RADIUS_DEG = 0.015  # ~1.67 km latitude radius around base coordinates
PATROL_STEPS = 8
SIGHTINGS_FILE = Path("sightings.json")

# --- Custom Components v2: Auto-Capturing Browser Camera ---
CAM_HTML = """
<div class="pf-cam-wrap">
  <video class="pf-video" autoplay playsinline muted></video>
  <canvas class="pf-canvas" hidden></canvas>
  <div class="pf-bar">
    <span class="pf-status">Camera paused — enable toggle to start.</span>
    <button type="button" class="pf-snap-btn">Snap Now</button>
  </div>
</div>
"""

CAM_CSS = """
.pf-cam-wrap {
  background: rgba(15, 23, 42, 0.9);
  border: 1px solid rgba(56, 189, 248, 0.35);
  border-radius: 10px;
  overflow: hidden;
  font-family: var(--st-font, sans-serif);
}
.pf-video {
  width: 100%;
  display: block;
  background: #020617;
  max-height: 360px;
  object-fit: cover;
}
.pf-bar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  padding: 8px 12px;
  font-size: 0.85rem;
  color: #e2e8f0;
}
.pf-snap-btn {
  background: #0284c7;
  color: #ffffff;
  border: none;
  border-radius: 6px;
  padding: 5px 12px;
  cursor: pointer;
  font-weight: 600;
}
.pf-snap-btn:hover { background: #0369a1; }
"""

CAM_JS = """
const INSTANCES = new WeakMap();

export default function (component) {
  const { data, setTriggerValue, parentElement } = component;
  const intervalMs = Math.max(1000, Number(data?.interval_sec ?? 5) * 1000);
  const active = Boolean(data?.active);
  const jpegQuality = Number(data?.jpeg_quality ?? 0.72);
  const maxWidth = Number(data?.max_width ?? 640);

  let state = INSTANCES.get(parentElement);

  if (!state) {
    const video = parentElement.querySelector(".pf-video");
    const canvas = parentElement.querySelector(".pf-canvas");
    const status = parentElement.querySelector(".pf-status");
    const snapBtn = parentElement.querySelector(".pf-snap-btn");

    state = {
      video,
      canvas,
      status,
      snapBtn,
      stream: null,
      timerId: null,
      countdownId: null,
      warmupId: null,
      nextCaptureAt: 0,
      intervalMs,
      active,
      jpegQuality,
      maxWidth,
      setTriggerValue,
      starting: false,
      disposed: false,
      captureNow: () => {
        if (state.disposed || !state.stream || video.readyState < 2 || !video.videoWidth) return;
        const scale = Math.min(1, state.maxWidth / video.videoWidth);
        const w = Math.round(video.videoWidth * scale);
        const h = Math.round(video.videoHeight * scale);
        canvas.width = w;
        canvas.height = h;
        canvas.getContext("2d").drawImage(video, 0, 0, w, h);
        const dataUrl = canvas.toDataURL("image/jpeg", state.jpegQuality);
        state.setTriggerValue("frame", { data_url: dataUrl, ts: Date.now() });
        state.nextCaptureAt = Date.now() + state.intervalMs;
      },
      stopTimers: () => {
        if (state.warmupId !== null) { clearTimeout(state.warmupId); state.warmupId = null; }
        if (state.timerId !== null) { clearInterval(state.timerId); state.timerId = null; }
        if (state.countdownId !== null) { clearInterval(state.countdownId); state.countdownId = null; }
      },
      stopStream: () => {
        state.stopTimers();
        if (state.stream) {
          state.stream.getTracks().forEach((t) => t.stop());
          state.stream = null;
        }
        video.srcObject = null;
      },
      restartTimers: () => {
        state.stopTimers();
        if (!state.active || !state.stream) return;
        state.nextCaptureAt = Date.now() + state.intervalMs;
        state.timerId = setInterval(() => {
          if (state.active) state.captureNow();
        }, state.intervalMs);
        state.countdownId = setInterval(() => {
          if (!state.stream || !state.active) return;
          const secs = Math.max(0, Math.ceil((state.nextCaptureAt - Date.now()) / 1000));
          status.textContent = `LIVE • Next snapshot in ${secs}s`;
        }, 250);
      },
      startStream: async () => {
        if (state.stream || state.starting || state.disposed) return;
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          status.textContent = "Camera API unavailable (use HTTPS or localhost).";
          return;
        }
        state.starting = true;
        status.textContent = "Requesting camera permission...";
        try {
          const stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: "environment", width: { ideal: 640 }, height: { ideal: 480 } },
            audio: false,
          });
          if (state.disposed || !state.active) {
            stream.getTracks().forEach((t) => t.stop());
            return;
          }
          state.stream = stream;
          video.srcObject = stream;
          await video.play();
          state.warmupId = setTimeout(() => {
            if (state.active) state.captureNow();
          }, 600);
          state.restartTimers();
        } catch (err) {
          status.textContent = `Camera error: ${err?.message || err}`;
        } finally {
          state.starting = false;
        }
      },
    };

    snapBtn.addEventListener("click", () => state.captureNow());
    INSTANCES.set(parentElement, state);
  }

  const intervalChanged = state.intervalMs !== intervalMs;
  const activeChanged = state.active !== active;
  state.intervalMs = intervalMs;
  state.active = active;
  state.jpegQuality = jpegQuality;
  state.maxWidth = maxWidth;
  state.setTriggerValue = setTriggerValue;

  if (active) {
    if (!state.stream) state.startStream();
    else if (intervalChanged || activeChanged) state.restartTimers();
  } else {
    state.stopStream();
    state.status.textContent = "Camera paused — enable toggle to start.";
  }

  return () => {
    state.disposed = true;
    state.stopStream();
    INSTANCES.delete(parentElement);
  };
}
"""

auto_camera_component = st.components.v2.component(
    "pyrofuse_auto_camera",
    html=CAM_HTML,
    css=CAM_CSS,
    js=CAM_JS,
)


# --- Cached Resources & Helpers ---
@st.cache_resource
def load_engine() -> WildfireFusionEngine:
    return WildfireFusionEngine(
        vision_path="wildfire_vision_model.pt",
        weather_path="weather_risk_model.joblib",
    )


@st.cache_data(ttl=600)
def fetch_weather_cached(lat_rounded: float, lon_rounded: float) -> dict:
    return WildfireFusionEngine.fetch_live_weather(lat_rounded, lon_rounded)


def get_sample_images() -> list[Path]:
    sample_dir = Path("demo_samples") if Path("demo_samples").exists() else Path("archive")
    if not sample_dir.exists():
        return []
    return sorted(
        p for p in sample_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )


def patrol_coords(center_lat: float, center_lon: float, step: int) -> tuple[float, float]:
    angle = (2 * math.pi * (step % PATROL_STEPS)) / PATROL_STEPS
    return (
        round(center_lat + PATROL_RADIUS_DEG * math.sin(angle), 5),
        round(center_lon + PATROL_RADIUS_DEG * math.cos(angle), 5),
    )


def evaluate_frame(
    engine: WildfireFusionEngine,
    image_source,
    lat: float,
    lon: float,
    weather_mode: str,
    manual_weather: dict | None,
) -> dict:
    if weather_mode == "Manual Weather Simulator" and manual_weather is not None:
        return engine.assess(image_source, weather_override=manual_weather)

    wx = fetch_weather_cached(round(lat, 2), round(lon, 2))
    result = engine.assess(image_source, weather_override=wx)
    result["weather_source"] = f"open_meteo ({lat:.4f}, {lon:.4f}) [cached]"
    return result


def build_drone_map(
    center_lat: float,
    center_lon: float,
    drone_lat: float,
    drone_lon: float,
    sightings: list[dict],
    show_loop: bool,
) -> folium.Map:
    fmap = folium.Map(location=[center_lat, center_lon], zoom_start=13, tiles="OpenStreetMap")

    if show_loop:
        ring = [patrol_coords(center_lat, center_lon, i) for i in range(PATROL_STEPS + 1)]
        folium.PolyLine(
            ring, color="#38bdf8", weight=2, dash_array="6,6", tooltip="Patrol Route"
        ).add_to(fmap)

    folium.Marker(
        location=[drone_lat, drone_lon],
        tooltip=f"PyroFuse Drone ({drone_lat:.4f}, {drone_lon:.4f})",
        popup=f"<b>PyroFuse Drone Unit</b><br>Lat: {drone_lat:.4f}<br>Lon: {drone_lon:.4f}",
        icon=folium.DivIcon(html=DRONE_SVG, icon_size=(36, 36), icon_anchor=(18, 18)),
    ).add_to(fmap)

    for idx, ping in enumerate(sightings, start=1):
        is_crit = ping["status"] == "CRITICAL ALERT"
        color = "red" if is_crit else "orange"
        popup_html = (
            f"<b>Sighting #{idx}: {ping['status']}</b><br>"
            f"Time: {ping['timestamp']}<br>"
            f"Coords: {ping['lat']:.4f}, {ping['lon']:.4f}<br>"
            f"P_vis: {ping['p_vision']:.1%} | P_wx: {ping['p_weather']:.1%}<br>"
            f"Fused Risk: <b>{ping['final_risk']:.1%}</b><br>"
            f"Source: {ping['source']}"
        )
        folium.Marker(
            location=[ping["lat"], ping["lon"]],
            tooltip=f"🔥 {ping['status']} ({ping['final_risk']:.0%})",
            popup=folium.Popup(popup_html, max_width=240),
            icon=folium.Icon(color=color, icon="fire", prefix="fa"),
        ).add_to(fmap)

    return fmap


def record_sighting(result: dict, lat: float, lon: float, source_label: str) -> bool:
    if result["status"] not in {"CRITICAL ALERT", "EARLY WARNING"}:
        return False
    st.session_state["sightings"].append({
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "lat": lat,
        "lon": lon,
        "status": result["status"],
        "p_vision": result["p_vision"],
        "p_weather": result["p_weather"],
        "final_risk": result["final_risk"],
        "source": source_label,
    })
    return True


def render_metrics_panel(result: dict) -> None:
    status, reason = result["status"], result["reason"]
    if status == "CRITICAL ALERT":
        st.error(f"### {status}\n{reason}")
    elif status in {"EARLY WARNING", "STANDBY WATCH"}:
        st.warning(f"### {status}\n{reason}")
    elif status.startswith("SUPPRESSED"):
        st.info(f"### {status}\n{reason}")
    else:
        st.success(f"### {status}\n{reason}")

    m1, m2, m3 = st.columns(3)
    m1.metric("Vision Score (P_vis)", f"{result['p_vision']:.1%}")
    m2.metric("Weather Risk (P_wx)", f"{result['p_weather']:.1%}")
    m3.metric("Fused Risk Score", f"{result['final_risk']:.1%}")

    wx = result["weather"]
    st.caption(f"Telemetry: `{result['weather_source']}`")
    r1_c1, r1_c2 = st.columns(2)
    r1_c1.metric("Temperature", f"{wx['temp']:.1f} °C")
    r1_c2.metric("Humidity", f"{wx['RH']:.0f} %")
    r2_c1, r2_c2 = st.columns(2)
    r2_c1.metric("Wind Speed", f"{wx['wind']:.1f} km/h")
    r2_c2.metric("Rain", f"{wx['rain']:.1f} mm")


def reset_frame_state() -> None:
    st.session_state["last_result"] = None
    st.session_state["last_image_path"] = None
    st.session_state["last_cam_bytes"] = None


# --- Init Session State ---
st.session_state.setdefault("sightings", [])
st.session_state.setdefault("patrol_step", 0)
st.session_state.setdefault("last_result", None)
st.session_state.setdefault("last_image_path", None)
st.session_state.setdefault("last_cam_bytes", None)

engine = load_engine()

# --- Header ---
st.title("PyroFuse — Ultra-Lightweight Drone Wildfire Monitor")
st.caption(
    "Designed for mass-affordable RGB drones: MobileNetV2 (~14 MB FP32) "
    "fused with live Open-Meteo fire-weather risk."
)

# --- Sidebar Controls ---
st.sidebar.header("1. Drone Coordinates & Weather")
weather_mode = st.sidebar.radio(
    "Weather Input Source",
    ["Live Open-Meteo API", "Manual Weather Simulator"],
)

preset = st.sidebar.selectbox("Location Preset", list(PRESET_LOCATIONS.keys()))
default_lat, default_lon = PRESET_LOCATIONS[preset]
lat = st.sidebar.number_input("Latitude", value=float(default_lat), format="%.4f")
lon = st.sidebar.number_input("Longitude", value=float(default_lon), format="%.4f")

manual_weather = None
if weather_mode == "Manual Weather Simulator":
    manual_weather = {
        "temp": float(st.sidebar.slider("Temperature (°C)", -5.0, 45.0, 32.0, 0.5)),
        "RH": float(st.sidebar.slider("Relative Humidity (%)", 10, 100, 25, 1)),
        "wind": float(st.sidebar.slider("Wind Speed (km/h)", 0.0, 40.0, 12.0, 0.5)),
        "rain": float(st.sidebar.slider("Rain (mm)", 0.0, 10.0, 0.0, 0.2)),
    }

st.sidebar.divider()
st.sidebar.header("2. Fusion Weights")
vis_weight = st.sidebar.slider("Vision Weight", 0.0, 1.0, 0.65, 0.05)
engine.vision_weight = vis_weight
engine.weather_weight = round(1.0 - vis_weight, 2)
st.sidebar.caption(f"Weather Weight: **{engine.weather_weight:.2f}**")

st.sidebar.divider()
st.sidebar.header("3. Patrol & Capture Mode")
capture_mode = st.sidebar.radio(
    "Frame Source",
    ["Auto-Patrol (Demo Loop)", "Upload Image", "Live Browser Camera"],
    on_change=reset_frame_state,
)
patrol_interval = st.sidebar.slider("Snapshot Interval (sec)", 2, 15, 5, 1)

patrol_active = False
cam_active = False
if capture_mode == "Auto-Patrol (Demo Loop)":
    patrol_active = st.sidebar.toggle("Start Auto-Patrol Simulation", value=False)
elif capture_mode == "Live Browser Camera":
    cam_active = st.sidebar.toggle("Start Live Camera Auto-Capture", value=True)

if st.sidebar.button("Clear Sighting Pings"):
    st.session_state["sightings"] = []
    st.session_state["patrol_step"] = 0

if SIGHTINGS_FILE.exists():
    if st.sidebar.button("Load Local Edge Sightings (sightings.json)"):
        try:
            loaded = json.loads(SIGHTINGS_FILE.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                st.session_state["sightings"] = loaded
                st.sidebar.success(f"Loaded {len(loaded)} edge sighting(s).")
        except Exception as exc:
            st.sidebar.error(f"Could not read sightings.json: {exc}")


# --- Main Workspace ---
def render_live_workspace(tick_patrol: bool) -> None:
    samples = get_sample_images()
    active_lat, active_lon = lat, lon
    frame_to_show = None
    result = st.session_state["last_result"] if capture_mode == "Auto-Patrol (Demo Loop)" else None

    if tick_patrol:
        if samples:
            step = st.session_state["patrol_step"]
            active_lat, active_lon = patrol_coords(lat, lon, step)
            chosen = random.choice(samples)
            st.session_state["last_image_path"] = str(chosen)
            result = evaluate_frame(engine, chosen, active_lat, active_lon, weather_mode, manual_weather)
            st.session_state["last_result"] = result
            record_sighting(result, active_lat, active_lon, "auto_patrol")
            st.session_state["patrol_step"] = step + 1
            frame_to_show = chosen
        else:
            st.warning("No sample images found in `demo_samples/` or `archive/`.")
    elif capture_mode == "Auto-Patrol (Demo Loop)":
        if st.session_state["last_image_path"]:
            frame_to_show = Path(st.session_state["last_image_path"])
        active_lat, active_lon = patrol_coords(lat, lon, st.session_state["patrol_step"])

    # Reserve the map slot above the columns so uploads/pins appear on the same rerun
    map_slot = st.container()
    col_left, col_right = st.columns([1, 1.15], gap="large")

    with col_left:
        st.subheader("Latest Captured Frame")

        if capture_mode == "Upload Image":
            up = st.file_uploader("Upload aerial or drone frame", type=["jpg", "jpeg", "png", "webp"])
            if up is not None:
                up_bytes = up.getvalue()
                frame_to_show = io.BytesIO(up_bytes)
                result = evaluate_frame(
                    engine, io.BytesIO(up_bytes), lat, lon, weather_mode, manual_weather
                )
                st.session_state["last_result"] = result
                if st.button("Pin Current Sighting on Map"):
                    if record_sighting(result, lat, lon, "manual_upload"):
                        st.rerun()
                    else:
                        st.info("Only `EARLY WARNING` or `CRITICAL ALERT` frames are pinned as fire sightings.")

        elif capture_mode == "Live Browser Camera":
            cam_res = auto_camera_component(
                key="pyrofuse_auto_cam",
                data={
                    "active": cam_active,
                    "interval_sec": patrol_interval,
                    "jpeg_quality": 0.72,
                    "max_width": 640,
                },
                on_frame_change=lambda: None,
            )
            if cam_res.frame and "data_url" in cam_res.frame:
                _, b64_data = cam_res.frame["data_url"].split(",", 1)
                frame_bytes = base64.b64decode(b64_data)
                st.session_state["last_cam_bytes"] = frame_bytes
                result = evaluate_frame(
                    engine, io.BytesIO(frame_bytes), lat, lon, weather_mode, manual_weather
                )
                st.session_state["last_result"] = result
                record_sighting(result, lat, lon, "browser_camera_auto")
            elif st.session_state["last_cam_bytes"] is not None:
                result = st.session_state["last_result"]

            if st.session_state["last_cam_bytes"] is not None:
                st.image(
                    Image.open(io.BytesIO(st.session_state["last_cam_bytes"])),
                    caption=f"Last evaluated snapshot • Drone position: {active_lat:.4f}, {active_lon:.4f}",
                    use_container_width=True,
                )

        if capture_mode != "Live Browser Camera":
            if frame_to_show is not None:
                st.image(Image.open(frame_to_show), use_container_width=True)
                st.caption(f"Drone position: `{active_lat:.4f}, {active_lon:.4f}`")
            else:
                st.info("Toggle **Start Auto-Patrol Simulation** or upload an image above.")

    with map_slot:
        st.subheader("Live Patrol Map & Wildfire Sightings")
        fmap = build_drone_map(
            center_lat=lat,
            center_lon=lon,
            drone_lat=active_lat,
            drone_lon=active_lon,
            sightings=st.session_state["sightings"],
            show_loop=(capture_mode == "Auto-Patrol (Demo Loop)"),
        )
        st_folium(fmap, height=400, use_container_width=True, returned_objects=[], key="pyrofuse_map")

    with col_right:
        st.subheader("Fused Risk Assessment")
        if result is not None:
            render_metrics_panel(result)
        else:
            st.write("Waiting for first drone frame...")

    if st.session_state["sightings"]:
        st.subheader(f"Confirmed Wildfire Sighting Log ({len(st.session_state['sightings'])})")
        st.dataframe(st.session_state["sightings"][::-1], use_container_width=True)


if capture_mode == "Auto-Patrol (Demo Loop)" and patrol_active:
    @st.fragment(run_every=patrol_interval)
    def auto_patrol_loop() -> None:
        render_live_workspace(tick_patrol=True)

    auto_patrol_loop()
else:
    render_live_workspace(tick_patrol=False)
