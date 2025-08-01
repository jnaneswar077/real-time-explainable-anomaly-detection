import streamlit as st
import pandas as pd
from data_and_detection import simulate_initial_data, generate_next_reading, train_detector, detect
from explain import rule_based_explanation
from config import Z_SCORE_THRESHOLD, ISO_CONTAMINATION, HISTORY_MAX_LEN
from utils import append_row

st.set_page_config(page_title="Anomaly Detection MVP", layout="wide")

# Initialization
if "history" not in st.session_state:
    st.session_state.history = simulate_initial_data()
    st.session_state.model = train_detector(st.session_state.history, contamination=ISO_CONTAMINATION)
    st.session_state.log = []
    st.session_state.current_contamination = ISO_CONTAMINATION  # track what was used

# Sidebar
st.sidebar.header("Settings")
inject_anomaly = st.sidebar.checkbox("Inject random anomaly", value=True)
z_threshold = st.sidebar.slider("Z-score threshold", 1.0, 5.0, Z_SCORE_THRESHOLD, 0.1)
contamination = st.sidebar.slider("IsolationForest contamination", 0.001, 0.1, ISO_CONTAMINATION, 0.001)

# Update model if contamination changed (user adjusted slider)
if st.session_state.current_contamination != contamination:
    st.session_state.model = train_detector(st.session_state.history, contamination=contamination)
    st.session_state.current_contamination = contamination

# Simulate new reading
new_row = generate_next_reading(st.session_state.history.iloc[-1], inject_anomaly=inject_anomaly)
st.session_state.history = append_row(st.session_state.history, new_row, max_len=HISTORY_MAX_LEN)

# Retrain occasionally (and sync current_contamination)
if len(st.session_state.history) % 50 == 0:
    st.session_state.model = train_detector(st.session_state.history, contamination=contamination)
    st.session_state.current_contamination = contamination

# Detection
latest = st.session_state.history.iloc[-1]
sensor_flags, iso_anomaly, z_scores = detect(latest, st.session_state.history, st.session_state.model, z_threshold=z_threshold)
explanation = rule_based_explanation(sensor_flags, iso_anomaly, z_scores)

# UI
st.title("Real-Time Explainable Anomaly Detection")
col1, col2 = st.columns([2,1])
with col1:
    st.subheader("Sensor Streams")
    chart_df = st.session_state.history.set_index("timestamp")[["temperature", "pressure", "vibration"]]
    st.line_chart(chart_df)
with col2:
    st.subheader("Latest Alert")
    if any(sensor_flags.values()) or iso_anomaly:
        st.error("Anomaly Detected")
    else:
        st.success("Normal")
    st.write(explanation)

st.subheader("Recent Anomalies Log")
if any(sensor_flags.values()) or iso_anomaly:
    st.session_state.log.append({
        "timestamp": latest["timestamp"],
        "temperature": latest["temperature"],
        "pressure": latest["pressure"],
        "vibration": latest["vibration"],
        "explanation": explanation
    })
st.session_state.log = st.session_state.log[-20:]
log_df = pd.DataFrame(st.session_state.log)
st.data_editor(log_df, disabled=True)

st.caption("Unsupervised detection + rule-based explanation. No paid external API.")

if st.button("Download anomalies CSV"):
    st.download_button("Download", data=log_df.to_csv(index=False), file_name="anomalies.csv")
