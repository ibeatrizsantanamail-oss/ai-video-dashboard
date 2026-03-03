import streamlit as st
import cv2
import tempfile
from ultralytics import YOLO
import pandas as pd

st.title("AI Video Analytics Dashboard")

uploaded_file = st.file_uploader("Upload a Video", type=["mp4", "mov", "avi"])

if uploaded_file is not None:

    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())

    cap = cv2.VideoCapture(tfile.name)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    st.subheader("Video Metadata")
    st.write(f"Resolution: {width} x {height}")
    st.write(f"FPS: {fps}")
    st.write(f"Total Frames: {total_frames}")

    ret, frame = cap.read()
    if ret:
        st.subheader("First Frame Preview")
        st.image(frame, channels="BGR")

    if st.button("Detect Objects with AI"):
        st.subheader("Running YOLO Detection...")

        model = YOLO("yolov8n.pt")

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        results_data = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame)

            for r in results:
                for box in r.boxes:
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    results_data.append({
                        "Object": model.names[cls],
                        "Confidence": conf
                    })

        df = pd.DataFrame(results_data)
        st.dataframe(df)

        df.to_csv("results.csv", index=False)
        st.success("Results exported as results.csv")

    cap.release()