
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import tensorflow as tf
import joblib

from data_generator import FEATURES

st.set_page_config(
    page_title="MachineGuard AI",
    page_icon="⚙️",
    layout="wide"
)

st.title("MachineGuard AI")
st.subheader("LSTM-Based Predictive Maintenance")
st.write("Simulated industrial machine monitoring")

# Load the saved model and scaler
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("machine_lstm.keras")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

try:
    model, scaler = load_model()
except Exception as e:
    st.error(f"Could not load model files: {e}")
    st.info("Run python train_model.py first.")
    st.stop()

# Initialize 30 readings
if "history" not in st.session_state:
    rng = np.random.default_rng(42)

    base = np.array([55.0, 2.0, 5.0, 8.0])
    noise = np.array([1.0, 0.15, 0.12, 0.35])

    readings = base + rng.normal(0, noise, (30, 4))

    st.session_state.history = [
        dict(zip(FEATURES, row))
        for row in readings
    ]

    st.session_state.step = 0

# Controls
st.sidebar.header("Machine controls")

mode = st.sidebar.selectbox(
    "Operating condition",
    ["Normal", "Anomaly", "Failure-risk trend"]
)

if st.sidebar.button("Generate next reading"):
    st.session_state.step += 1
    step = st.session_state.step

    rng = np.random.default_rng()

    reading = np.array([55.0, 2.0, 5.0, 8.0])
    noise = np.array([1.0, 0.15, 0.12, 0.35])

    reading += rng.normal(0, noise)

    if mode == "Anomaly" and step >= 5:
        reading += np.array([12.0, 3.0, 0.0, 3.0])

    elif mode == "Failure-risk trend":
        trend = min(step / 30, 1.0)
        reading += np.array([
            15 * trend,
            5 * trend,
            -1.2 * trend,
            4 * trend
        ])

    st.session_state.history.append(
        dict(zip(FEATURES, reading))
    )

    st.session_state.history = (
        st.session_state.history[-100:]
    )

if st.sidebar.button("Reset simulation"):
    del st.session_state.history
    del st.session_state.step
    st.rerun()

# Read sensor history
df = pd.DataFrame(st.session_state.history)

# Latest readings
latest = df.iloc[-1]

st.subheader("Current sensor readings")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Temperature", f"{latest['temperature']:.1f} °C")
c2.metric("Vibration", f"{latest['vibration']:.2f} mm/s")
c3.metric("Pressure", f"{latest['pressure']:.2f} bar")
c4.metric("Motor current", f"{latest['current']:.2f} A")

# Prepare the last 30 readings for the LSTM
window = df[FEATURES].tail(30).to_numpy(dtype=np.float32)

scaled = scaler.transform(window)

probabilities = model.predict(
    scaled[np.newaxis, :, :],
    verbose=0
)[0]

labels = ["Normal", "Anomaly", "Failure risk"]
predicted = int(np.argmax(probabilities))

st.subheader("Machine condition")

if predicted == 0:
    st.success("Predicted condition: Normal")
elif predicted == 1:
    st.warning("Predicted condition: Anomaly detected")
else:
    st.error("Predicted condition: Failure-risk pattern detected")

st.caption(
    "These classifications use synthetic training data "
    "and are not validated real-world failure probabilities."
)

# Show model scores
score_df = pd.DataFrame({
    "Condition": labels,
    "Score": probabilities
})

fig = px.bar(
    score_df,
    x="Condition",
    y="Score",
    range_y=[0, 1],
    title="LSTM Classification Scores"
)

st.plotly_chart(fig, use_container_width=True)

# Sensor graphs
st.subheader("Sensor readings over time")

st.line_chart(df[FEATURES])

# Display recent readings
st.subheader("Recent sensor data")
st.dataframe(df.tail(10), use_container_width=True)
