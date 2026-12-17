import random
from pathlib import Path

import streamlit as st
from PIL import Image

from wildfire_fusion import WildfireFusionEngine

st.set_page_config(
    page_title="Hybrid Wildfire Early-Warning System",
    page_icon="🔥",
    layout="wide",
)

# Cache the engine so PyTorch & XGBoost load only once across UI interactions
@st.cache_resource
def load_engine() -> WildfireFusionEngine:
    return WildfireFusionEngine(
        vision_path="wildfire_vision_model.pt",
        weather_path="weather_risk_model.joblib",
    )


engine = load_engine()

# --- Header ---
st.title("Hybrid Wildfire Detection & Risk Fusion System")
st.caption(
    "Late-fusion pipeline combining MobileNetV2 visual smoke/flame detection "
    "with calibrated meteorological ignition risk."
)

# --- Sidebar: Weather Source & Threshold Controls ---
st.sidebar.header("1. Meteorological Context")
weather_mode = st.sidebar.radio(
    "Weather Input Source",
    ["Live Open-Meteo API", "Manual Weather Simulator"],
)

PRESET_LOCATIONS = {
    "Montesinho Park, Portugal (Dataset Origin)": (41.80, -6.75),
    "Palangkaraya, Central Kalimantan": (-2.21, 113.92),
    "Pekanbaru, Riau (Sumatra)": (0.51, 101.45),
    "Paradise, California": (39.76, -121.62),
    "Custom Coordinates": (0.0, 0.0),
}

lat, lon, weather_override = None, None, None

if weather_mode == "Live Open-Meteo API":
    preset = st.sidebar.selectbox("Location Preset", list(PRESET_LOCATIONS.keys()))
    default_lat, default_lon = PRESET_LOCATIONS[preset]
    lat = st.sidebar.number_input("Latitude", value=float(default_lat), format="%.4f")
    lon = st.sidebar.number_input("Longitude", value=float(default_lon), format="%.4f")
else:
    st.sidebar.caption("Simulate conditions to test false-alarm suppression vs. escalation:")
    sim_temp = st.sidebar.slider("Temperature (°C)", min_value=-5.0, max_value=45.0, value=32.0, step=0.5)
    sim_rh = st.sidebar.slider("Relative Humidity (%)", min_value=10, max_value=100, value=25, step=1)
    sim_wind = st.sidebar.slider("Wind Speed (km/h)", min_value=0.0, max_value=40.0, value=12.0, step=0.5)
    sim_rain = st.sidebar.slider("Rain (mm)", min_value=0.0, max_value=10.0, value=0.0, step=0.2)
    weather_override = {
        "temp": float(sim_temp),
        "RH": float(sim_rh),
        "wind": float(sim_wind),
        "rain": float(sim_rain),
    }

st.sidebar.divider()
st.sidebar.header("2. Fusion Weights")
vis_weight = st.sidebar.slider("Vision Weight", min_value=0.0, max_value=1.0, value=0.65, step=0.05)
engine.vision_weight = vis_weight
engine.weather_weight = round(1.0 - vis_weight, 2)
st.sidebar.caption(f"Weather Weight: **{engine.weather_weight:.2f}**")

# --- Main Workspace: Image Input & Fusion Output ---
col_left, col_right = st.columns([1, 1.15], gap="large")

with col_left:
    st.subheader("Camera / Aerial Frame")
    uploaded_file = st.file_uploader(
        "Upload a forest or horizon image",
        type=["jpg", "jpeg", "png", "webp"],
    )

    # Optional convenience button to pull a random validation/test image if archive/ exists
    sample_source = None
    if uploaded_file is not None:
        sample_source = uploaded_file
        st.session_state.pop("random_sample_path", None)
    else:
        sample_dir = Path("demo_samples") if Path("demo_samples").exists() else Path("archive")
        if sample_dir.exists():
            if st.button("Pick Random Demo Image"):
                candidates = [
                    p for p in sample_dir.rglob("*")
                    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
                ]
                if candidates:
                    st.session_state["random_sample_path"] = str(random.choice(candidates))

        if "random_sample_path" in st.session_state:
            sample_source = Path(st.session_state["random_sample_path"])
            st.caption(f"Loaded sample: `{sample_source}`")

    if sample_source is not None:
        preview_img = Image.open(sample_source)
        st.image(preview_img, use_container_width=True)
    else:
        st.info("Upload an image above (or click **Pick Random Image**) to run fusion inference.")

with col_right:
    st.subheader("Fused Risk Assessment")

    if sample_source is None:
        st.write("Waiting for an input image...")
    else:
        try:
            with st.spinner("Running vision + meteorological fusion..."):
                result = engine.assess(
                    sample_source,
                    lat=lat,
                    lon=lon,
                    weather_override=weather_override,
                )

            status = result["status"]
            reason = result["reason"]

            # Status Banner
            if status == "CRITICAL ALERT":
                st.error(f"### {status}\n{reason}")
            elif status in {"EARLY WARNING", "STANDBY WATCH"}:
                st.warning(f"### {status}\n{reason}")
            elif status.startswith("SUPPRESSED"):
                st.info(f"### {status}\n{reason}")
            else:
                st.success(f"### {status}\n{reason}")

            # Score Breakdown Metrics
            m1, m2, m3 = st.columns(3)
            m1.metric("Vision Score (P_vis)", f"{result['p_vision']:.1%}")
            m2.metric("Weather Risk (P_wx)", f"{result['p_weather']:.1%}")
            m3.metric("Fused Risk Score", f"{result['final_risk']:.1%}")

            st.divider()

            # Active Weather Telemetry Table
            wx = result["weather"]
            st.markdown(f"**Active Weather Telemetry** (`{result['weather_source']}`)")
            r1_c1, r1_c2 = st.columns(2)
            r1_c1.metric("Temperature", f"{wx['temp']:.1f} °C")
            r1_c2.metric("Humidity", f"{wx['RH']:.0f} %")

            r2_c1, r2_c2 = st.columns(2)
            r2_c1.metric("Wind Speed", f"{wx['wind']:.1f} km/h")
            r2_c2.metric("Rain", f"{wx['rain']:.1f} mm")
            with st.expander("View Raw Inference Payload"):
                st.json(result)

        except Exception as exc:
            st.error(f"Inference failed: {exc}")