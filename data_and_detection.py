import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from config import Z_SCORE_THRESHOLD, ISO_CONTAMINATION

def simulate_initial_data(n=200, seed=42):
    np.random.seed(seed)
    df = pd.DataFrame({
        "timestamp": pd.date_range(start=pd.Timestamp.now(), periods=n, freq="s"),
        "temperature": np.random.normal(loc=50, scale=2.5, size=n),
        "pressure": np.random.normal(loc=2.5, scale=0.15, size=n),
        "vibration": np.random.normal(loc=0.2, scale=0.03, size=n),
    })
    return df

def generate_next_reading(last_row, inject_anomaly=True):
    temp = np.random.normal(loc=last_row["temperature"], scale=0.5)
    pres = np.random.normal(loc=last_row["pressure"], scale=0.02)
    vib = np.random.normal(loc=last_row["vibration"], scale=0.01)
    if inject_anomaly and np.random.rand() < 0.05:
        choice = np.random.choice(["temperature", "pressure", "vibration"])
        if choice == "temperature":
            temp = np.random.choice([np.random.uniform(80, 100), np.random.uniform(20, 30)])
        elif choice == "pressure":
            pres = np.random.choice([np.random.uniform(1.0, 1.4), np.random.uniform(3.6, 4.0)])
        else:
            vib = np.random.uniform(0.5, 0.8)
    return {"timestamp": pd.Timestamp.now(), "temperature": temp, "pressure": pres, "vibration": vib}

def train_detector(history_df, contamination=ISO_CONTAMINATION):
    model = IsolationForest(contamination=contamination, random_state=42)
    model.fit(history_df[["temperature", "pressure", "vibration"]])
    return model

def detect(latest, history, model, z_threshold):
    # Compute z-scores from entire history
    z_temp = (latest["temperature"] - history["temperature"].mean()) / history["temperature"].std()
    z_pressure = (latest["pressure"] - history["pressure"].mean()) / history["pressure"].std()
    z_vibration = (latest["vibration"] - history["vibration"].mean()) / history["vibration"].std()

    # Flags: these must be plain bools
    sensor_flags = {
        "temperature": abs(z_temp) > z_threshold,
        "pressure": abs(z_pressure) > z_threshold,
        "vibration": abs(z_vibration) > z_threshold
    }

    # ISO Forest detection: 1 = normal, -1 = anomaly
    iso_pred = model.predict([[
        latest["temperature"],
        latest["pressure"],
        latest["vibration"]
    ]])[0]
    iso_anomaly = iso_pred == -1

    z_scores = {
        "z_temp": round(z_temp, 3),
        "z_pressure": round(z_pressure, 3),
        "z_vibration": round(z_vibration, 3),
    }

    return sensor_flags, iso_anomaly, z_scores
