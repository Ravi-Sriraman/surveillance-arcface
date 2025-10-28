"""
Streamlit UI for Real-Time Face Recognition
Live camera feed with face recognition and alerts
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import requests
import time
import json
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
import av
from typing import Optional

# Page config
st.set_page_config(
    page_title="Face Recognition System",
    page_icon="👤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API Configuration
API_URL = "http://localhost:8000"

# Custom CSS
st.markdown("""
<style>
    .alert-box {
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
        font-size: 24px;
        font-weight: bold;
        text-align: center;
        animation: pulse 2s infinite;
    }
    .alert-recognized {
        background-color: #90EE90;
        color: #006400;
        border: 3px solid #006400;
    }
    .alert-unknown {
        background-color: #FFB6C1;
        color: #8B0000;
        border: 3px solid #8B0000;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.7; }
    }
    .person-card {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .match-score {
        font-size: 18px;
        font-weight: bold;
        color: #1f77b4;
    }
</style>
""", unsafe_allow_html=True)


class FaceRecognitionProcessor:
    """Process video frames for face recognition"""

    def __init__(self):
        self.last_recognition_time = 0
        self.recognition_interval = 0.5  # Process every 0.5 seconds
        self.last_result = None

    def process_frame(self, frame):
        """Process a single frame"""
        current_time = time.time()

        # Throttle recognition to avoid overload
        if current_time - self.last_recognition_time < self.recognition_interval:
            return frame, self.last_result

        self.last_recognition_time = current_time

        # Convert frame to RGB
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Encode frame as JPEG
        _, buffer = cv2.imencode('.jpg', frame)
        img_bytes = buffer.tobytes()

        # Send to API
        try:
            files = {'file': ('frame.jpg', img_bytes, 'image/jpeg')}
            response = requests.post(f"{API_URL}/recognize/image", files=files, timeout=2)

            if response.status_code == 200:
                result = response.json()
                self.last_result = result

                # Draw results on frame
                if result.get("recognized"):
                    matches = result.get("matches", [])
                    if matches:
                        top_match = matches[0]
                        text = f"{top_match['name']} ({top_match['confidence']*100:.1f}%)"
                        color = (0, 255, 0)  # Green
                    else:
                        text = "Unknown"
                        color = (0, 0, 255)  # Red
                else:
                    text = "Unknown"
                    color = (0, 0, 255)

                # Draw text
                cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                           1, color, 2, cv2.LINE_AA)

        except Exception as e:
            st.error(f"Recognition error: {e}")

        return frame, self.last_result


def check_api_status():
    """Check if API server is running"""
    try:
        response = requests.get(f"{API_URL}/status", timeout=2)
        return response.status_code == 200, response.json()
    except:
        return False, None


def display_alert(result):
    """Display alert box when face is recognized"""
    # Initialize session state for tracking last alerted person
    if 'last_alerted_person' not in st.session_state:
        st.session_state.last_alerted_person = None

    if result and result.get("recognized"):
        matches = result.get("matches", [])
        if matches:
            person = matches[0]
            person_name = person['name']

            st.markdown(f"""
            <div class="alert-box alert-recognized">
                🎯 RECOGNIZED: {person_name}
                <br>
                Confidence: {person['confidence']*100:.1f}%
            </div>
            """, unsafe_allow_html=True)

            # Play sound only when a new person is recognized (avoid duplicate audio elements)
            if st.session_state.last_alerted_person != person_name:
                st.audio("data:audio/wav;base64,UklGRnoGAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQoGAACBhYqFbF1fdJivrJBhNjVgodDbq2EcBj+a2/LDciUFLIHO8tiJNwgZaLvt559NEAxQp+PwtmMcBjiR1/LMeSwFJHfH8N2QQAoUXrTp66hVFApGn+DyvmwhBTGH0fPTgjMGHm7A7+OZSA0PVKno7KpXFApEmuT0wG8cBTSI0/PWhTQG", autoplay=True)
                st.session_state.last_alerted_person = person_name
    elif result and not result.get("recognized"):
        st.markdown("""
        <div class="alert-box alert-unknown">
            ⚠️ UNKNOWN PERSON DETECTED
        </div>
        """, unsafe_allow_html=True)
        # Reset last alerted person when unknown face detected
        st.session_state.last_alerted_person = None


def main():
    """Main Streamlit app"""

    st.title("👤 Real-Time Face Recognition System")

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")

        # Check API status
        api_running, status_data = check_api_status()

        if api_running:
            st.success("✅ API Server Connected")
            if status_data:
                if status_data.get("initialized"):
                    st.info(f"📊 Database: {status_data.get('num_persons', 0)} persons")
                    st.info(f"🖼️ Total Images: {status_data.get('total_images', 0)}")
                else:
                    st.warning("⚠️ System not initialized")
        else:
            st.error("❌ API Server Not Running")
            st.info("Start the server:\n```bash\npython api_server.py\n```")
            return

        st.markdown("---")

        # Settings
        st.subheader("Detection Settings")
        confidence_threshold = st.slider(
            "Confidence Threshold",
            0.0, 1.0, 0.7,
            help="Minimum confidence to trigger alert"
        )

        recognition_interval = st.slider(
            "Recognition Interval (seconds)",
            0.1, 2.0, 0.5,
            help="Time between recognition attempts"
        )

        st.markdown("---")

        # Database management
        st.subheader("📚 Database Management")

        if st.button("🔄 Refresh Database"):
            st.rerun()

        # Show persons in database
        try:
            response = requests.get(f"{API_URL}/database/persons")
            if response.status_code == 200:
                data = response.json()
                persons = data.get("persons", [])

                st.write(f"**Total Persons: {len(persons)}**")

                with st.expander("View All Persons"):
                    for person in persons:
                        st.markdown(f"""
                        <div class="person-card">
                            <strong>{person['name']}</strong><br>
                            ID: {person['person_id']}<br>
                            Images: {person['num_images']}
                        </div>
                        """, unsafe_allow_html=True)
        except:
            pass

        st.markdown("---")

        # Add new person
        st.subheader("➕ Add New Person")

        with st.expander("Upload Images to Add Person"):
            new_person_id = st.text_input(
                "Person ID",
                placeholder="e.g., person_001",
                help="Unique identifier for the person"
            )

            new_person_name = st.text_input(
                "Person Name",
                placeholder="e.g., John Doe",
                help="Full name of the person"
            )

            uploaded_files = st.file_uploader(
                "Upload Face Images",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                help="Upload 1 or more images (recommended: 2-3 images for better accuracy)"
            )

            if uploaded_files:
                st.info(f"📸 {len(uploaded_files)} image(s) selected")

                # Preview uploaded images
                cols = st.columns(min(len(uploaded_files), 3))
                for idx, uploaded_file in enumerate(uploaded_files[:3]):
                    with cols[idx]:
                        image = Image.open(uploaded_file)
                        st.image(image, caption=f"Image {idx+1}", use_container_width=True)

                if len(uploaded_files) > 3:
                    st.caption(f"...and {len(uploaded_files) - 3} more image(s)")

            if st.button("✅ Add Person to Database", type="primary"):
                if not new_person_id or not new_person_name:
                    st.error("❌ Please provide both Person ID and Name")
                elif not uploaded_files:
                    st.error("❌ Please upload at least one image")
                else:
                    try:
                        with st.spinner(f"Adding {new_person_name} to database..."):
                            # Prepare files for upload
                            files_to_upload = []
                            for uploaded_file in uploaded_files:
                                uploaded_file.seek(0)  # Reset file pointer
                                files_to_upload.append(
                                    ('files', (uploaded_file.name, uploaded_file.read(), uploaded_file.type))
                                )

                            # Send request to API
                            response = requests.post(
                                f"{API_URL}/database/add_person",
                                params={
                                    "person_id": new_person_id,
                                    "name": new_person_name
                                },
                                files=files_to_upload
                            )

                            if response.status_code == 200:
                                result = response.json()
                                st.success(f"✅ Successfully added {new_person_name}!")
                                st.info(f"📊 Person ID: {result['person_id']}")
                                st.info(f"🖼️ Images added: {result['num_images']}")
                                st.balloons()

                                # Refresh the page after 2 seconds
                                time.sleep(2)
                                st.rerun()
                            else:
                                st.error(f"❌ Error: {response.text}")

                    except Exception as e:
                        st.error(f"❌ Failed to add person: {str(e)}")

    # Main content
    col1, col2 = st.columns([2, 1])

    with col1:
        st.header("📹 Live Camera Feed")

        # Camera selection
        camera_source = st.selectbox(
            "Select Camera",
            options=[0, 1, 2],
            format_func=lambda x: f"Camera {x}"
        )

        # Start/Stop buttons
        col_btn1, col_btn2 = st.columns(2)

        with col_btn1:
            start_camera = st.button("▶️ Start Camera", type="primary")

        with col_btn2:
            stop_camera = st.button("⏹️ Stop Camera")

        # Camera display
        camera_placeholder = st.empty()
        alert_placeholder = st.empty()

        if 'camera_running' not in st.session_state:
            st.session_state.camera_running = False

        if start_camera:
            st.session_state.camera_running = True

        if stop_camera:
            st.session_state.camera_running = False

        # Run camera loop
        if st.session_state.camera_running:
            cap = cv2.VideoCapture(camera_source)
            processor = FaceRecognitionProcessor()
            processor.recognition_interval = recognition_interval

            frame_count = 0

            while st.session_state.camera_running:
                ret, frame = cap.read()

                if not ret:
                    st.error("Failed to capture frame")
                    break

                # Process frame
                processed_frame, result = processor.process_frame(frame)

                # Display frame
                frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                camera_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

                # Display alert
                with alert_placeholder.container():
                    display_alert(result)

                frame_count += 1

                # Break if stop button pressed
                if not st.session_state.camera_running:
                    break

                time.sleep(0.033)  # ~30 FPS

            cap.release()

        elif not st.session_state.camera_running and not start_camera:
            st.info("👆 Click 'Start Camera' to begin face recognition")

    with col2:
        st.header("📊 Recognition Results")

        # Results placeholder
        results_placeholder = st.empty()

        # Display last recognition result
        if 'last_result' in locals() and last_result:
            with results_placeholder.container():
                matches = last_result.get("matches", [])

                if matches:
                    st.subheader("Top Matches:")

                    for i, match in enumerate(matches[:3]):
                        confidence = match['confidence'] * 100
                        color = "🟢" if confidence > 70 else "🟡" if confidence > 50 else "🔴"

                        st.markdown(f"""
                        **{i+1}. {color} {match['name']}**
                        <div class="match-score">
                            Confidence: {confidence:.1f}%<br>
                            Distance: {match['distance']:.3f}
                        </div>
                        """, unsafe_allow_html=True)
                        st.markdown("---")
                else:
                    st.info("No matches found")

        # Statistics
        st.subheader("📈 Statistics")

        if st.button("Get Current Stats"):
            try:
                response = requests.get(f"{API_URL}/status")
                if response.status_code == 200:
                    stats = response.json()
                    st.json(stats)
            except Exception as e:
                st.error(f"Error: {e}")


if __name__ == "__main__":
    main()