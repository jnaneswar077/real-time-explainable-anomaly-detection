import pandas as pd
from data_and_detection import simulate_initial_data, train_detector, detect

def test_detect_no_anomaly():
    df = simulate_initial_data(n=100)
    model = train_detector(df)
    latest = df.iloc[-1]
    sensor_flags, iso_anomaly, z_scores = detect(latest, df, model)
    assert not any(sensor_flags.values()) or iso_anomaly is False
