from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
import requests
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


class WildfireFusionEngine:
    def __init__(
        self,
        vision_path: str | Path = "wildfire_vision_model.pt",
        weather_path: str | Path = "weather_risk_model.joblib",
        vision_weight: float = 0.65,
        weather_weight: float = 0.35,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vision_weight = vision_weight
        self.weather_weight = weather_weight

        # 1. Load Vision Model (MobileNetV2)
        ckpt = torch.load(vision_path, map_location=self.device, weights_only=True)
        self.vision_model = models.mobilenet_v2(weights=None)
        in_features = self.vision_model.classifier[1].in_features
        self.vision_model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, 1),
        )
        self.vision_model.load_state_dict(ckpt["state_dict"])
        self.vision_model.to(self.device).eval()

        img_size = ckpt.get("img_size", 224)
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(ckpt["mean"], ckpt["std"]),
        ])

        # 2. Load Weather Model (Calibrated XGBoost)
        artifact = joblib.load(weather_path)
        if isinstance(artifact, dict):
            self.weather_model = artifact["model"]
            self.weather_features = artifact["features"]
        else:
            self.weather_model = artifact
            self.weather_features = ["temp", "RH", "wind", "rain"]

    @staticmethod
    def fetch_live_weather(lat: float, lon: float, timeout: int = 10) -> dict:
        """Fetch real-time weather from Open-Meteo in exact model units (C, %, km/h, mm)."""
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,rain",
            "temperature_unit": "celsius",
            "wind_speed_unit": "kmh",
            "precipitation_unit": "mm",
        }
        resp = requests.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        current = resp.json()["current"]

        return {
            "temp": float(current["temperature_2m"]),
            "RH": float(current["relative_humidity_2m"]),
            "wind": float(current["wind_speed_10m"]),
            "rain": float(current["rain"]),
        }

    def predict_vision(self, image_path: str | Path) -> float:
        with Image.open(image_path) as img:
            tensor = self.transform(img.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logit = self.vision_model(tensor).squeeze()
            prob = torch.sigmoid(logit).item()
        return round(prob, 4)

    def predict_weather(self, weather: dict) -> float:
        row = pd.DataFrame([{col: weather[col] for col in self.weather_features}])
        ml_prob = float(self.weather_model.predict_proba(row)[0, 1])

        # Physical fire-weather danger index (0.0 to 1.0) from Open-Meteo variables
        temp_score = min(max((weather["temp"] - 5.0) / 30.0, 0.0), 1.0)      # 5°C -> 0, 35°C -> 1
        dry_score = min(max((100.0 - weather["RH"]) / 85.0, 0.0), 1.0)      # 100% RH -> 0, 15% RH -> 1
        wind_score = min(max(weather["wind"] / 25.0, 0.0), 1.0)             # 0 km/h -> 0, 25+ km/h -> 1
        rain_dampening = 0.25 if weather["rain"] > 0.2 else 1.0             # Active rain suppresses ignition

        physical_risk = rain_dampening * (
            (0.40 * dry_score) + (0.35 * temp_score) + (0.25 * wind_score)
        )

        # Combine learned XGBoost prior with physical meteorological scaling
        combined = (0.35 * ml_prob) + (0.65 * physical_risk)
        return round(min(max(combined, 0.0), 1.0), 4)

    def assess(
        self,
        image_path: str | Path,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        weather_override: Optional[dict] = None,
    ) -> dict:
        if weather_override is not None:
            weather = weather_override
            source = "manual_override"
        elif lat is not None and lon is not None:
            weather = self.fetch_live_weather(lat, lon)
            source = f"open_meteo ({lat}, {lon})"
        else:
            raise ValueError("Provide either (lat, lon) or weather_override.")

        p_vision = self.predict_vision(image_path)
        p_weather = self.predict_weather(weather)
        final_risk = round(
            (self.vision_weight * p_vision) + (self.weather_weight * p_weather), 4
        )

        # 1. Suppress likely fog/mist/glare only when visual confidence is not overwhelming AND weather is cool/wet
        if p_vision < 0.85 and p_weather < 0.35:
            if p_vision >= 0.45:
                status = "SUPPRESSED (LOW PRIORITY)"
                reason = "Visual plume detected, but cool/humid conditions suggest fog, mist, or glare."
            else:
                status = "NORMAL"
                reason = "No significant visual or meteorological wildfire indicators."

        # 2. Critical Alert: unmistakable visual smoke/flame OR high combined risk
        elif p_vision >= 0.85 or final_risk >= 0.72 or (p_vision >= 0.65 and p_weather >= 0.60):
            status = "CRITICAL ALERT"
            reason = "High-confidence visual smoke/flame confirmed under supportive fire conditions."

        # 3. Early Warning: moderate visual plume OR elevated fused risk
        elif p_vision >= 0.45 or final_risk >= 0.55:
            status = "EARLY WARNING"
            reason = "Potential smoke signature detected; verify camera feed and monitor spread risk."

        # 4. Standby Watch: no active smoke yet, but hot/dry/windy conditions favor ignition
        elif p_weather >= 0.65:
            status = "STANDBY WATCH"
            reason = "No active smoke detected, but local weather supports rapid ignition."

        else:
            status = "NORMAL"
            reason = "No significant visual or meteorological wildfire indicators."

        return {
            "status": status,
            "reason": reason,
            "p_vision": p_vision,
            "p_weather": p_weather,
            "final_risk": final_risk,
            "weather_source": source,
            "weather": weather,
        }


if __name__ == "__main__":
    # Switch your VS Code notebook/terminal back to your local Python environment first
    engine = WildfireFusionEngine(
        vision_path="wildfire_vision_model.pt",
        weather_path="weather_risk_model.joblib",
    )

    # Pick any test image from your local dataset folder
    sample_img = next(Path("archive").rglob("*.jpg"))
    print(f"Testing image: {sample_img}\n")

    # 1. Live API test (example coordinates: Montesinho Natural Park, Portugal)
    live_result = engine.assess(sample_img, lat=41.80, lon=-6.75)
    print("=== Live Open-Meteo Fusion ===")
    for k, v in live_result.items():
        print(f"  {k:15s}: {v}")

    # 2. Edge-case stress test: same image under cool/humid vs. hot/dry/windy weather
    print("\n=== Weather Stress Test (Same Image) ===")
    for label, sim_weather in [
        ("Foggy Morning", {"temp": 13.0, "RH": 88, "wind": 2.0, "rain": 1.2}),
        ("Dry Heatwave", {"temp": 34.0, "RH": 20, "wind": 8.0, "rain": 0.0}),
    ]:
        res = engine.assess(sample_img, weather_override=sim_weather)
        print(
            f"  {label:14s} -> Status: {res['status']} | "
            f"P_vis={res['p_vision']:.3f}, P_wx={res['p_weather']:.3f}, Fused={res['final_risk']:.3f}"
        )