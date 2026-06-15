import streamlit as st
import cv2
import face_recognition
import pickle
import os
import pandas as pd
from datetime import datetime
import numpy as np

# --- Functions from the original notebook ---
def mark_attendance(name):
    file_name = 'attendance.csv'
    initial_columns = ['Name', 'Date', 'Time', 'Timestamp']

    if not os.path.exists(file_name):
        pd.DataFrame(columns=initial_columns).to_csv(file_name, index=False)

    df = pd.read_csv(file_name)

    # Add 'Timestamp' column if it doesn't exist in an older CSV, filling with NaT
    if 'Timestamp' not in df.columns:
        df['Timestamp'] = pd.NaT

    now = datetime.now()
    today_date_str = now.strftime('%Y-%m-%d')
    current_time_str = now.strftime('%H:%M:%S')
    # Full timestamp format
    current_timestamp_str = now.strftime('%Y-%m-%d %H:%M:%S')

    # Check for attendance only by Name and Date to avoid duplicate entries for the same day
    if not ((df['Name']==name) & (df['Date']==today_date_str)).any():
        new_record=pd.DataFrame({
            'Name':[name],
            'Date':[today_date_str],
            'Time':[current_time_str],
            'Timestamp':[current_timestamp_str]
        })
        df=pd.concat([df,new_record],ignore_index=True)
        df.to_csv(file_name,index=False)
        # Using st.rerun to refresh the attendance display after a new entry
        st.rerun()

# --- Load Encodings ---
known_encodings = []
known_names = []
try:
    # Ensure 'face_encodings.pkl' is in the same directory as this script
    with open('face_encodings.pkl', 'rb') as f:
        known_encodings, known_names = pickle.load(f)
    st.sidebar.success("Face encodings loaded successfully.")
except FileNotFoundError:
    st.sidebar.error("Error: 'face_encodings.pkl' not found. Please ensure it's in the same directory as `streamlit_app.py`.")
    st.sidebar.info("You might need to download it from the Colab notebook.")
    st.stop() # Stop the app if encodings are not found

# --- Streamlit App Layout ---
st.title("AI Attendance System Using Face Recognition")

st.sidebar.header("Upload Video for Attendance")
uploaded_file = st.sidebar.file_uploader("Choose a video file...", type=["mp4", "avi", "mov", "mkv"])

# Placeholder for attendance DataFrame
attendance_placeholder = st.empty()

# --- Video Processing Logic ---
if uploaded_file is not None:
    st.write("Processing video... This may take a moment. The processed video will appear below.")

    # Create a temporary file path for the uploaded video
    temp_video_path = os.path.join("temp_videos", f"uploaded_video_{uploaded_file.name}")
    os.makedirs(os.path.dirname(temp_video_path), exist_ok=True)

    # Save the uploaded video temporarily
    with open(temp_video_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    video_capture = cv2.VideoCapture(temp_video_path)
    if not video_capture.isOpened():
        st.error(f"Error: Could not open video file: {uploaded_file.name}. Please try another file.")
        os.remove(temp_video_path) # Clean up temp file on error
        st.stop()

    frame_skip = 5 # Process every 5th frame for faster performance
    frame_count = 0

    st_video_output = st.empty() # Placeholder for the processed video frames
    progress_text = st.empty()

    total_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))

    while True:
        ret, frame = video_capture.read()
        if not ret:
            break # End of video stream

        frame_count += 1
        progress_text.text(f"Processing frame {frame_count}/{total_frames}...")

        if frame_count % frame_skip != 0:
            continue

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

        for face_encoding, face_location in zip(face_encodings, face_locations):
            matches = face_recognition.compare_faces(known_encodings, face_encoding)
            name = "Unknown"
            if True in matches:
                first_match_index = np.where(matches)[0][0] # Get index of first True match
                name = known_names[first_match_index]
                mark_attendance(name) # Mark attendance for recognized face

            top, right, bottom, left = face_location
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # Display the processed frame
        st_video_output.image(frame, channels="BGR", use_column_width=True, caption=f"Frame {frame_count}")

    video_capture.release()
    os.remove(temp_video_path) # Clean up temporary file
    st.success("Video processing complete. Check the attendance record below.")
    progress_text.empty() # Clear progress text after completion

else:
    st.info("Please upload a video file to start face recognition.")

# --- Display Attendance ---
st.header("Current Attendance Record")
attendance_file = 'attendance.csv'
if os.path.exists(attendance_file):
    df_attendance = pd.read_csv(attendance_file)
    if 'Timestamp' in df_attendance.columns:
        df_attendance['Timestamp'] = pd.to_datetime(df_attendance['Timestamp'], errors='coerce')
    attendance_placeholder.dataframe(df_attendance)
else:
    attendance_placeholder.info("No attendance record yet. Upload a video to generate it.")

# --- Instructions for Local Webcam (Advanced) ---
st.sidebar.markdown("""
---
**Using Live Webcam (Advanced)**

For live webcam functionality directly within a Streamlit app, you would typically use the `streamlit-webrtc` component. This requires more complex setup and often doesn't work directly in cloud environments like Colab.

To try it locally, you would need to:
1.  Install `streamlit-webrtc`: `pip install streamlit-webrtc`
2.  Integrate its video processing callback into this app.
""")
