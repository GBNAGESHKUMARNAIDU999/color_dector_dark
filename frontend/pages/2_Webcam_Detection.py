"""Real-time color detection and tracking from the browser webcam."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import streamlit as st
import cv2
import time
from threading import Lock

from frontend.components.sidebar import apply_global_styles, render_sidebar

st.set_page_config(
    page_title="Webcam Detection — ColorAI",
    page_icon="📷",
    layout="wide",
)
apply_global_styles()
sidebar_cfg = render_sidebar()

st.markdown(
    """
    <h1 style="
        background:linear-gradient(135deg,#0891b2,#06b6d4);
        -webkit-background-clip:text;-webkit-text-fill-color:transparent;
        font-size:2.4rem;font-weight:800;
    ">📷 Real-Time Webcam Detection</h1>
    <p style="color:#8888bb;margin-top:-8px;">
        Live color detection and object tracking from your webcam feed.
    </p>
    """,
    unsafe_allow_html=True,
)

# Browser webcam access requires streamlit-webrtc and HTTPS (localhost is exempt).
try:
    import av
    from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
    from tracking.contour_tracker import ContourTracker
except ImportError:
    st.error(
        "Browser webcam support is unavailable because its WebRTC dependencies are missing. "
        "Install the project dependencies with `pip install -r requirements.txt`."
    )
else:
    RTC_CONFIGURATION = RTCConfiguration({
        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
    })

    class ColorDetectionProcessor(VideoProcessorBase):
        """WebRTC video processor — detects and tracks colors in real time."""

        def __init__(self):
            self._tracker = ContourTracker(
                max_disappeared=8,
                max_distance=100,
                trail_length=10,
                max_objects=10,
            )
            self._lock = Lock()
            self.target_colors = None
            self.show_bboxes = True
            self.show_trail = False
            self.enhance_colors = False
            self._fps_time = time.time()
            self._fps = 0.0

        def recv(self, frame):
            img = frame.to_ndarray(format="bgr24")
            height, width = img.shape[:2]
            scale = min(640 / width, 480 / height, 1.0)
            if scale < 1.0:
                img = cv2.resize(
                    img,
                    (int(width * scale), int(height * scale)),
                    interpolation=cv2.INTER_AREA,
                )
            processed = cv2.GaussianBlur(img, (5, 5), 0)

            with self._lock:
                t_colors = self.target_colors
                show_bb = self.show_bboxes
                show_tr = self.show_trail
                enhance = self.enhance_colors

            if enhance:
                hsv = cv2.cvtColor(processed, cv2.COLOR_BGR2HSV).astype(np.float32)
                hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.15, 0, 255)
                processed = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

            active = self._tracker.update(processed, target_colors=t_colors)
            if show_bb:
                img = self._tracker.draw_tracks(img, show_trail=show_tr)

            now = time.time()
            self._fps = 0.9 * self._fps + 0.1 * (1.0 / max(now - self._fps_time, 1e-6))
            self._fps_time = now
            cv2.putText(
                img, f"FPS: {self._fps:.1f}  Objects: {len(active)}",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 150), 2, cv2.LINE_AA,
            )
            return av.VideoFrame.from_ndarray(img, format="bgr24")

    col_cfg, col_stream = st.columns([1, 2])
    with col_cfg:
        st.markdown("#### ⚙️ Detection Settings")
        show_bbox_cb = st.checkbox("Show bounding boxes", value=True, key="wc_bbox")
        show_trail_cb = st.checkbox("Show movement trail", value=False, key="wc_trail")
        enhance_cb = st.checkbox(
            "Boost color saturation", value=False, key="wc_enhance",
            help="Mild saturation boost for dim lighting",
        )
        st.markdown("#### 📊 Live Stats")
        stats_placeholder = st.empty()

    with col_stream:
        st.markdown("#### 📹 Live Feed")
        ctx = webrtc_streamer(
            key="color-detection",
            video_processor_factory=ColorDetectionProcessor,
            rtc_configuration=RTC_CONFIGURATION,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )

        if ctx.video_processor:
            with ctx.video_processor._lock:
                ctx.video_processor.target_colors = sidebar_cfg["target_colors"]
                ctx.video_processor.show_bboxes = show_bbox_cb
                ctx.video_processor.show_trail = show_trail_cb
                ctx.video_processor.enhance_colors = enhance_cb

            target_text = (
                ", ".join(sidebar_cfg["target_colors"])
                if sidebar_cfg["target_colors"] else "all colors"
            )
            stats_placeholder.markdown(
                f"""
                <div style="background:rgba(255,255,255,0.05);border-radius:10px;padding:16px;">
                    <div style="color:#06b6d4;font-size:0.9rem;margin-bottom:8px;">
                        <b>🟢 Stream Active</b>
                    </div>
                    <div style="color:#aaaacc;font-size:0.82rem;">
                        Detecting: {target_text}<br>
                        Trail: {'ON' if show_trail_cb else 'OFF'}<br>
                        Boxes: {'ON' if show_bbox_cb else 'OFF'}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.info("🎯 **Step 1** — Open this app over HTTPS (or localhost) and allow camera access.")
    with col_b:
        st.info("🎨 **Step 2** — Choose target colors in the sidebar, or leave it blank for all colors.")
    with col_c:
        st.info("⚡ **Step 3** — Start the video stream above to see live boxes and tracking.")
