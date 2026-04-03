from __future__ import annotations
import queue
from collections import deque
from datetime import datetime
import av
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration

from src.landmarks import FaceLandmarkDetector
from src.drowsiness import DrowsinessAnalyzer
from src.emotion import EmotionAnalyzer
from src.scoring import RiskScorer
from src.alerts import AlertManager
from src.logger import SessionLogger


RTC_CONFIGURATION = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})


class SharedState:
    def __init__(self):
        self.metrics_queue = queue.Queue(maxsize=50)
        self.history = deque(maxlen=200)


shared_state = SharedState()


class DriverMonitorProcessor(VideoProcessorBase):
    def __init__(self):
        self.detector = FaceLandmarkDetector()
        self.drowsiness = DrowsinessAnalyzer()
        self.emotion = EmotionAnalyzer()
        self.scorer = RiskScorer()
        self.alerts = AlertManager()
        self.logger = SessionLogger()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        points, bbox = self.detector.detect(img)

        if points is not None:
            drowsy_metrics = self.drowsiness.update(points)
            emotion_metrics = self.emotion.predict(img, bbox)
            score_metrics = self.scorer.update(drowsy_metrics, emotion_metrics)
            self.logger.log(drowsy_metrics, emotion_metrics, score_metrics)

            if self.alerts.should_alert(score_metrics["alert_level"]):
                self.alerts.play_alert()

            x1, y1, x2, y2 = bbox
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f"EAR: {drowsy_metrics['ear']:.2f}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(img, f"MAR: {drowsy_metrics['mar']:.2f}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(img, f"Emotion: {emotion_metrics['emotion']}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)
            cv2.putText(img, f"Fatigue Score: {score_metrics['fatigue_score']:.1f}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            cv2.putText(img, f"Alert: {score_metrics['alert_level']}", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            if drowsy_metrics["drowsy"]:
                cv2.putText(img, "DROWSY", (20, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            if drowsy_metrics["distracted"]:
                cv2.putText(img, "DISTRACTED", (20, 225), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

            packet = {
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "ear": drowsy_metrics["ear"],
                "mar": drowsy_metrics["mar"],
                "blink_count": drowsy_metrics["blink_count"],
                "yawn_count": drowsy_metrics["yawn_count"],
                "emotion": emotion_metrics["emotion"],
                "negative_score": emotion_metrics["negative_score"],
                "fatigue_score": score_metrics["fatigue_score"],
                "alert_level": score_metrics["alert_level"],
                "drowsy": drowsy_metrics["drowsy"],
                "distracted": drowsy_metrics["distracted"],
            }
            try:
                shared_state.metrics_queue.put_nowait(packet)
            except queue.Full:
                pass

        else:
            cv2.putText(img, "No face detected", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")


st.set_page_config(page_title="Driver Drowsiness + Emotion Monitor", layout="wide")
st_autorefresh(interval=2000, key="dashboard_refresh")
st.title("Real-Time Driver Drowsiness + Emotion Monitoring System")
st.caption("OpenCV + MediaPipe + CNN Emotion Model + Fatigue Scoring + Alerts")

with st.sidebar:
    st.header("How to use")
    st.write("1. Train the emotion model first if you want real emotion predictions.")
    st.write("2. Start webcam monitoring below.")
    st.write("3. Allow browser camera permissions.")
    st.write("4. Check logs in data/logs.csv.")

left, right = st.columns([1.4, 1])

with left:
    st.subheader("Live webcam")
    ctx = webrtc_streamer(
        key="driver-monitor",
        video_processor_factory=DriverMonitorProcessor,
        rtc_configuration=RTC_CONFIGURATION,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

with right:
    st.subheader("Live dashboard")
    metric_placeholder = st.empty()
    chart_placeholder = st.empty()
    table_placeholder = st.empty()

    packets_added = 0
    while not shared_state.metrics_queue.empty():
        shared_state.history.append(shared_state.metrics_queue.get())
        packets_added += 1

    if shared_state.history:
        latest = shared_state.history[-1]
        c1, c2 = st.columns(2)
        c1.metric("Fatigue Score", latest["fatigue_score"])
        c2.metric("Emotion", latest["emotion"])
        c3, c4 = st.columns(2)
        c3.metric("Yawns", latest["yawn_count"])
        c4.metric("Blinks", latest["blink_count"])

        df = pd.DataFrame(shared_state.history)
        chart_placeholder.line_chart(df.set_index("timestamp")[["fatigue_score", "ear", "mar", "negative_score"]])
        table_placeholder.dataframe(df.tail(10), use_container_width=True)
    else:
        st.info("Start the webcam to see live metrics.")

st.subheader("Notes")
st.write(
    "If model/emotion_model.h5 is missing, the app falls back to neutral emotion so the rest of the drowsiness pipeline still works."
)
st.write("For best results, sit in good lighting and keep your face visible to the camera.")
