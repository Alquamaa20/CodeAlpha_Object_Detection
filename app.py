import streamlit as st
from ultralytics import YOLO
import cv2

st.set_page_config(page_title="Object Detection & Tracking", page_icon="🎯")

st.title("🎯 Real-Time Object Detection & Tracking using YOLOv8")
st.subheader("CodeAlpha Artificial Intelligence Internship")

st.sidebar.title("About")
st.sidebar.info(
    "Object Detection and Tracking System developed by Alquama Arsalan Khan using YOLOv8."
)

st.sidebar.markdown("""
### Features
✅ Real-time Detection

✅ Object Tracking

✅ YOLOv8 AI Model

✅ Confidence Scores

✅ Webcam Integration
""")

model = YOLO("yolov8n.pt")

run = st.button("Start Detection")

if run:
    cap = cv2.VideoCapture(0)

    frame_placeholder = st.empty()

    while cap.isOpened():
        success, frame = cap.read()

        if not success:
            st.error("Unable to access webcam.")
            break

        results = model.track(frame, persist=True)

        annotated_frame = results[0].plot()

        frame_placeholder.image(
            annotated_frame,
            channels="BGR",
            use_container_width=True
        )

    cap.release()