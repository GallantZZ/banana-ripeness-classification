import base64
import binascii
import csv
import hashlib
import io
import os
from concurrent.futures import ThreadPoolExecutor
from html import escape
from ipaddress import ip_address
from pathlib import Path
from threading import BoundedSemaphore, Lock
from time import perf_counter
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from camera_tracking import draw_camera_overlay, track_bananas
from camera_ui import install_camera_styles, show_camera_predictions, show_camera_status


st.set_page_config(
    page_title="Klasifikasi Kematangan Pisang",
    page_icon="🍌",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_SEARCH_DIRS = [MODEL_DIR, BASE_DIR.parent / "Modeling Results"]
MODEL_NAMES = ("ResNet50", "MobileNetV2")
IMG_SIZE = 224
CONTENT_SIZE = 192
STAGES = [f"Stage {i}" for i in range(1, 7)]
CAMERA_UPDATE_SECONDS = 2.5
CAMERA_SCAN_SECONDS = 0.35
MAX_CAMERA_PREDICTIONS = 3


class LatestCameraFrame:
    session_version = 1

    def __init__(self):
        self.component_key = f"banana_live_camera_{uuid4().hex}"
        self._lock = Lock()
        self._frame = None
        self._overlay = {}
        self._overlay_at = 0.0
        self._capturing = False
        self._received_frame = False
        self.start_interrupted = False
        self.detection_task = None
        self.prediction_task = None
        self.tracks = None
        self.current_image = None
        self.detection_at = 0.0
        self.detection_error = False
        self.prediction_error = False
        self.visit = 0
        self.next_number = 1
        self.results = {}
        self.next_prediction_at = 0.0

    def start(self):
        with self._lock:
            self._capturing = True
            self.start_interrupted = False

    def stop(self):
        self.on_video_ended()
        self.reset()

    def clear_frames(self, track_interruption=False):
        with self._lock:
            if track_interruption and self._capturing and not self._received_frame:
                self.start_interrupted = True
            self._capturing = False
            self._received_frame = False
            self._frame = None
            self._overlay = {}

    def on_video_ended(self):
        self.clear_frames(track_interruption=True)

    def receive(self, frame):
        with self._lock:
            if self._capturing:
                self._frame = frame
                self._received_frame = True
            tracks = self._overlay if perf_counter() - self._overlay_at <= 1.5 else {}
        return draw_camera_overlay(frame, tracks)

    def take(self):
        with self._lock:
            frame = self._frame
            self._frame = None
        return frame

    def update_detection(self, boxes, image=None):
        previous = self.tracks or {}
        if boxes:
            tracks, self.next_number = track_bananas(boxes, previous, self.next_number)
        else:
            tracks = None if boxes is None else {}
            self.next_number = 1
        if previous and not tracks:
            self.visit += 1
        active_numbers = sorted(tracks or {})[:MAX_CAMERA_PREDICTIONS]
        self.detection_at = perf_counter()
        if active_numbers != sorted(previous)[:MAX_CAMERA_PREDICTIONS]:
            self.next_prediction_at = self.detection_at + CAMERA_UPDATE_SECONDS
            self.prediction_error = False
        self.results = {number: self.results[number] for number in active_numbers if number in self.results}
        self.tracks = tracks
        self.current_image = image if tracks else None
        with self._lock:
            self._overlay = tracks or {}
            self._overlay_at = self.detection_at

    def reset(self):
        self.clear_frames()
        if self.detection_task is not None:
            self.detection_task.cancel()
        if self.prediction_task is not None:
            self.prediction_task[1].cancel()
        self.detection_task = None
        self.prediction_task = None
        self.detection_error = False
        self.prediction_error = False
        self.update_detection(None)
        self.results = {}


class CameraWorker:
    def __init__(self, name):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=name)
        self._available = BoundedSemaphore(1)

    def submit(self, function, *args):
        if not self._available.acquire(blocking=False):
            return None
        try:
            future = self._executor.submit(function, *args)
        except RuntimeError:
            self._available.release()
            raise
        future.add_done_callback(lambda _: self._available.release())
        return future


def find_models():
    found = {}
    for name in MODEL_NAMES:
        for directory in MODEL_SEARCH_DIRS:
            path = directory / f"{name}.keras"
            if path.is_file():
                found[name] = path
                break
    return found


@st.cache_resource(show_spinner="Loading models...")
def load_classifier(model_path, model_stamp):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass

    return tf.keras.models.load_model(model_path, compile=False)


def load_classifiers(models, names):
    return {
        name: load_classifier(str(models[name]), models[name].stat().st_mtime_ns)
        for name in names
    }


@st.cache_resource(show_spinner="Preparing image processing...")
def load_segmenter(model_name="u2net"):
    from onnxruntime import GraphOptimizationLevel, SessionOptions
    from rembg import new_session

    options = SessionOptions()
    options.intra_op_num_threads = min(2 if model_name == "u2netp" else 4, os.cpu_count() or 1)
    options.inter_op_num_threads = 1
    options.graph_optimization_level = GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return new_session(model_name, sess_opts=options, providers=["CPUExecutionProvider"])


def segment_image(original, segmenter=None):
    from rembg import remove

    image = ImageOps.exif_transpose(original).convert("RGB")
    image.thumbnail((1600, 1600))
    if segmenter is None:
        segmenter = load_segmenter()
    return remove(image, session=segmenter).convert("RGBA")


def prepare_canvas(masked_image):
    image = masked_image.convert("RGBA")
    alpha = np.asarray(image.getchannel("A"))
    y, x = np.where(alpha >= 128)

    if len(x) == 0:
        raise ValueError("Objek tidak terdeteksi")

    left, right = int(x.min()), int(x.max()) + 1
    top, bottom = int(y.min()), int(y.max()) + 1
    margin = int(max(right - left, bottom - top) * 0.02)

    image = image.crop((
        max(0, left - margin),
        max(0, top - margin),
        min(image.width, right + margin),
        min(image.height, bottom + margin),
    ))
    image = ImageOps.contain(
        image,
        (CONTENT_SIZE, CONTENT_SIZE),
        method=Image.Resampling.LANCZOS,
    )

    canvas = Image.new("RGBA", (IMG_SIZE, IMG_SIZE), (0, 0, 0, 0))
    x_offset = (IMG_SIZE - image.width) // 2
    y_offset = (IMG_SIZE - image.height) // 2
    canvas.paste(image, (x_offset, y_offset))

    array = np.asarray(canvas, dtype=np.float32)
    rgb = array[:, :, :3]
    alpha = array[:, :, 3:4] / 255.0
    return (rgb * alpha + 245.0 * (1.0 - alpha)).astype(np.float32)


def predict_image(prepared_image, model_name, model):
    import tensorflow as tf

    image = np.expand_dims(np.array(prepared_image, dtype=np.float32, copy=True), axis=0)
    if model_name == "ResNet50":
        image = tf.keras.applications.resnet50.preprocess_input(image)
    else:
        image = tf.keras.applications.mobilenet_v2.preprocess_input(image)

    result = model(image, training=False)
    scores = np.asarray(result.numpy()[0], dtype=np.float32)
    if scores.shape != (6,) or not np.all(np.isfinite(scores)):
        raise ValueError("Hasil model tidak sesuai enam kelas")
    return scores


def record_model_scores(row, name, scores):
    stage_idx = int(np.argmax(scores))
    row[f"{name} Stage"] = STAGES[stage_idx]
    row[f"{name} Score (%)"] = round(float(scores[stage_idx]) * 100, 2)
    for i, score in enumerate(scores, start=1):
        row[f"{name} Stage {i} (%)"] = round(float(score) * 100, 2)


def current_signature(files, models):
    model_signature = tuple(
        (name, str(models[name]), models[name].stat().st_size, models[name].stat().st_mtime_ns)
        for name in MODEL_NAMES
        if name in models
    )
    file_signature = tuple(
        (file.name, hashlib.sha256(file.getvalue()).hexdigest())
        for file in files
    )
    return model_signature, file_signature


def export_csv(rows):
    fields = [
        "File Name", "ResNet50 Stage", "ResNet50 Score (%)",
        "MobileNetV2 Stage", "MobileNetV2 Score (%)", "Comparison", "Status",
    ] + [
        f"{name} Stage {i} (%)"
        for name in MODEL_NAMES
        for i in range(1, 7)
    ]
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({field: row.get(field, "") for field in fields})
    return output.getvalue().encode("utf-8-sig")


st.markdown(
    """
    <style>
    @keyframes gentleReveal {
        from { opacity: 0; transform: translateY(14px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes softPulse {
        0%, 100% { opacity: 0.65; transform: scale(0.88); }
        50% { opacity: 1; transform: scale(1.16); }
    }
    @keyframes progressGlow {
        0%, 100% { filter: brightness(1); }
        50% { filter: brightness(1.3); }
    }
    [data-testid="stMetric"], [data-testid="stDataFrame"] {
        animation: gentleReveal 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
    }
    [class*="st-key-gallery_card_"] {
        animation: gentleReveal 0.6s cubic-bezier(0.22, 1, 0.36, 1) both;
        transition: transform 0.25s ease;
    }
    [class*="st-key-gallery_card_"]:hover {
        transform: translateY(-4px);
    }
    [class*="st-key-gallery_card_"] img {
        transition: transform 0.3s ease;
    }
    [class*="st-key-gallery_card_"]:hover img {
        transform: scale(1.018);
    }
    [data-testid="stProgress"] [role="progressbar"] {
        animation: progressGlow 1.3s ease-in-out infinite;
    }
    [data-testid="stButton"] > button {
        transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    }
    [data-testid="stButton"] > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 16px rgba(0, 0, 0, 0.15);
    }
    .processing-track {
        display: flex;
        flex-wrap: wrap;
        gap: 0.6rem;
        padding: 0.4rem 0 0.7rem;
    }
    .processing-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 999px;
        padding: 0.35rem 0.75rem;
        font-size: 0.8rem;
        opacity: 0.55;
    }
    .processing-pill.is-active {
        border-color: rgba(250, 200, 75, 0.6);
        background: rgba(250, 200, 75, 0.1);
        opacity: 1;
    }
    .processing-pill.is-complete {
        opacity: 0.9;
    }
    .processing-dot {
        width: 0.52rem;
        height: 0.52rem;
        border-radius: 50%;
        background: #c7c7c7;
    }
    .processing-pill.is-active .processing-dot {
        background: #f2bd56;
        animation: softPulse 0.9s ease-in-out infinite;
    }
    .processing-pill.is-complete .processing-dot {
        background: #5bb98a;
    }
    .gallery-file-name {
        overflow: hidden;
        white-space: nowrap;
        text-overflow: ellipsis;
        font-size: 0.85rem;
        height: 1.5rem;
        padding-top: 0.1rem;
        margin-bottom: 0.5rem;
    }
    [class*="st-key-gallery_card_"] [data-testid="stElementToolbar"],
    [class*="st-key-gallery_card_"] button[title="View fullscreen"],
    [class*="st-key-gallery_card_"] button[title="Fullscreen"],
    [class*="st-key-gallery_card_"] button[aria-label="View fullscreen"],
    [class*="st-key-gallery_card_"] button[aria-label="Fullscreen"] {
        display: none !important;
    }

    @media (prefers-reduced-motion: reduce) {
        [data-testid="stMetric"], [data-testid="stDataFrame"],
        [class*="st-key-gallery_card_"],
        [data-testid="stProgress"] [role="progressbar"],
        .processing-pill.is-active .processing-dot {
            animation: none;
        }
        [data-testid="stButton"] > button,
        [class*="st-key-gallery_card_"],
        [class*="st-key-gallery_card_"] img {
            transition: none;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def display_image_in_frame(uploaded_file, width=640, height=400):
    with Image.open(io.BytesIO(uploaded_file.getvalue())) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image = ImageOps.contain(
            image, (width, height), method=Image.Resampling.LANCZOS
        )
        frame = Image.new("RGB", (width, height), (34, 34, 34))
        left = (width - image.width) // 2
        top = (height - image.height) // 2
        frame.paste(image, (left, top))
        return frame


def show_gallery_item(uploaded_file, row, item_index):
    with st.container(border=True, key=f"gallery_card_{item_index}"):
        try:
            st.image(
                display_image_in_frame(uploaded_file, width=640, height=400),
                use_container_width=True,
            )
        except (UnidentifiedImageError, OSError):
            st.caption("Image preview unavailable")
        name = escape(uploaded_file.name, quote=True)
        st.markdown(
            f'<div class="gallery-file-name" title="{name}">{name}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'**ResNet50:** {row["ResNet50 Stage"]}  ·  '
            f'{row["ResNet50 Score (%)"]:.2f}%'
        )
        st.markdown(
            f'**MobileNetV2:** {row["MobileNetV2 Stage"]}  ·  '
            f'{row["MobileNetV2 Score (%)"]:.2f}%'
        )
        st.caption(row["Comparison"])


def processing_indicator(active_step):
    labels = ("Preparing Image", "ResNet50", "MobileNetV2")
    pills = []
    for step, label in enumerate(labels):
        state = "is-active" if step == active_step else "is-complete" if step < active_step else ""
        pills.append(
            f'<span class="processing-pill {state}">'
            f'<span class="processing-dot"></span>{label}</span>'
        )
    return '<div class="processing-track">' + "".join(pills) + "</div>"


def show_model_results(row, model_names=MODEL_NAMES):
    columns = st.columns(len(model_names), gap="medium")
    for column, name in zip(columns, model_names):
        with column:
            with st.container(border=True):
                st.markdown(f"**{name}**")
                st.metric("Ripeness Stage", row[f"{name} Stage"])
                st.metric("Model Score", f'{row[f"{name} Score (%)"]:.2f}%')
    if len(model_names) == 1:
        return
    if row["ResNet50 Stage"] == row["MobileNetV2 Stage"]:
        st.caption("Kedua model menghasilkan prediksi tingkat kematangan yang sama.")
    else:
        st.caption("Kedua model menghasilkan prediksi tingkat kematangan yang berbeda.")


@st.cache_resource(show_spinner="Menyiapkan deteksi pisang…")
def load_banana_detector():
    from banana_detector import BananaDetector

    return BananaDetector()


@st.cache_resource(show_spinner="Menyiapkan MobileNetV2…")
def load_live_mobilenet(model_path):
    from live_classifier import LiveMobileNet

    return LiveMobileNet(model_path)


@st.cache_resource
def camera_workers():
    return CameraWorker("banana-detection"), CameraWorker("ripeness-prediction")


def detect_camera_frame(frame, detector):
    image = frame.to_image()
    boxes = detector.detect(image)
    return boxes, image if boxes else None


def crop_banana(image, box):
    left, top, right, bottom = box
    x_margin = (right - left) * 0.12
    y_margin = (bottom - top) * 0.12
    return image.crop((
        max(0, int((left - x_margin) * image.width)),
        max(0, int((top - y_margin) * image.height)),
        min(image.width, int((right + x_margin) * image.width) + 1),
        min(image.height, int((bottom + y_margin) * image.height) + 1),
    ))


def analyze_camera_frame(image, tracks, model, segmenter):
    predictions = {}
    for number, box in tracks:
        crop = crop_banana(image, box)
        segmented = segment_image(crop, segmenter)
        try:
            prepared = prepare_canvas(segmented)
        except ValueError:
            prepared = prepare_canvas(crop)
        scores = model.predict(prepared)
        index = int(np.argmax(scores))
        predictions[number] = (STAGES[index], round(float(scores[index]) * 100, 2))
    return predictions


def poll_camera_detection(frames, detector, worker):
    task = frames.detection_task
    if task is not None and task.done():
        frames.detection_task = None
        try:
            frames.update_detection(*task.result())
        except Exception:
            frames.detection_error = True
            frames.update_detection(None)
        else:
            frames.detection_error = False

    if frames.tracks and perf_counter() - frames.detection_at > 1.5:
        frames.update_detection(None)
    if frames.detection_task is None:
        frame = frames.take()
        if frame is not None:
            frames.detection_task = worker.submit(detect_camera_frame, frame, detector)


def poll_camera_prediction(frames, model, segmenter, worker):
    active_numbers = sorted(frames.tracks or {})[:MAX_CAMERA_PREDICTIONS]
    task = frames.prediction_task
    if task is not None and task[1].done():
        frames.prediction_task = None
        visit, future = task
        if frames.visit == visit:
            try:
                predictions = future.result()
            except Exception:
                frames.prediction_error = True
            else:
                frames.prediction_error = False
                for number in active_numbers:
                    if number in predictions:
                        frames.results[number] = predictions[number]

    now = perf_counter()
    if frames.current_image is None or frames.prediction_task is not None or now < frames.next_prediction_at:
        return

    tracks = tuple((number, frames.tracks[number]) for number in active_numbers)
    future = worker.submit(analyze_camera_frame, frames.current_image, tracks, model, segmenter)
    if future is not None:
        frames.current_image = None
        frames.prediction_task = (frames.visit, future)
        frames.next_prediction_at = now + CAMERA_UPDATE_SECONDS


def camera_url_needs_https(url):
    if not url:
        return False
    origin = urlsplit(url)
    if origin.scheme != "http" or not origin.hostname:
        return False
    if origin.hostname == "localhost" or origin.hostname.endswith(".localhost"):
        return False
    try:
        return not ip_address(origin.hostname).is_loopback
    except ValueError:
        return True


def sync_camera_capture(frames):
    state = st.session_state[frames.component_key].state
    if state.playing or state.signalling:
        frames.start()
    else:
        frames.stop()


def retire_camera_session(frames):
    frames.reset()
    retired_key = st.session_state.get("retired_camera_key")
    if retired_key is not None:
        st.session_state.pop(retired_key, None)
    st.session_state["retired_camera_key"] = frames.component_key


def get_camera_session():
    frames = st.session_state.get("live_camera_frames")
    if getattr(frames, "session_version", None) == LatestCameraFrame.session_version:
        return frames
    if frames is not None:
        retire_camera_session(frames)
    frames = LatestCameraFrame()
    st.session_state["live_camera_frames"] = frames
    return frames


def browser_camera_frame(key, model_path):
    packet = getattr(st.session_state.get(key), "frame", None)
    if not isinstance(packet, dict):
        return
    session, number, encoded = (packet.get(name) for name in ("session", "number", "image"))
    if not isinstance(session, str) or len(session) != 36 or type(number) is not int:
        return

    previous = st.session_state.get("browser_camera_result", {})
    if previous.get("session") == session and number <= previous.get("ack", 0):
        return
    result = {"session": session, "ack": number, "tracks": {}, "stages": {}, "status": "error"}
    st.session_state["browser_camera_result"] = result
    if not isinstance(encoded, str) or len(encoded) > 600_000:
        return

    _, worker = camera_workers()
    try:
        with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as source:
            if source.format != "JPEG" or max(source.size) > 512:
                return
            image = source.convert("RGB")
    except (binascii.Error, OSError, ValueError, Image.DecompressionBombError):
        return

    prior_tracks = previous.get("tracks", {}) if previous.get("session") == session else {}
    try:
        detector = load_banana_detector()
        model = load_live_mobilenet(model_path)
        segmenter = load_segmenter("u2netp")
    except Exception:
        return
    work = worker.submit(predict_browser_image, image, prior_tracks, detector, model, segmenter)
    if work is None:
        if previous.get("session") == session:
            st.session_state["browser_camera_result"] = {**previous, "ack": number}
        else:
            result["status"] = "scanning"
        return
    try:
        tracks, stages = work.result()
    except Exception:
        return
    result.update(tracks=tracks, stages=stages, status="detected" if tracks else "missing")


def predict_browser_image(image, prior_tracks, detector, model, segmenter):
    boxes = detector.detect(image)
    if not boxes:
        return {}, {}
    tracks, _ = track_bananas(boxes, prior_tracks, max(prior_tracks, default=0) + 1)
    selected = list(tracks.items())[:MAX_CAMERA_PREDICTIONS]
    return tracks, analyze_camera_frame(image, selected, model, segmenter)


def stop_browser_camera(key):
    stopped = getattr(st.session_state.get(key), "stopped", None)
    current = st.session_state.get("browser_camera_result", {})
    if current.get("session") == stopped:
        st.session_state.pop("browser_camera_result", None)


BROWSER_CAMERA_HTML = """
<div class="camera">
    <div class="screen" hidden>
        <video autoplay muted playsinline aria-label="Pratinjau kamera"></video>
        <canvas aria-hidden="true"></canvas>
    </div>
    <p role="status" aria-live="polite">Kamera belum aktif.</p>
    <button type="button">Start</button>
</div>
"""


BROWSER_CAMERA_CSS = """
.screen { position: relative; background: #142119; border-radius: 12px; overflow: hidden; }
video { display: block; width: 100%; height: auto; }
canvas { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
p { margin: 0.65rem 0; color: var(--st-text-color); }
button {
    background: #e7c88a; color: #142119; border: 0; border-radius: 0.45rem;
    padding: 0.48rem 1rem; font: inherit; font-weight: 650; cursor: pointer;
}
"""


BROWSER_CAMERA_JS = """
const instances = new WeakMap();

function makeCamera(root) {
    const video = root.querySelector("video");
    const screen = root.querySelector(".screen");
    const overlay = root.querySelector("canvas");
    const status = root.querySelector("p");
    const button = root.querySelector("button");
    const capture = document.createElement("canvas");
    let stream, session, send, timer;
    let number = 0, nextCapture = 0, waiting = false;

    function draw(tracks = {}) {
        const w = video.videoWidth, h = video.videoHeight;
        if (!w || !h) return;
        overlay.width = w;
        overlay.height = h;
        const ctx = overlay.getContext("2d");
        ctx.strokeStyle = "#e7c88a";
        ctx.lineWidth = Math.max(2, w / 240);
        const corner = Math.min(w, h) * 0.06;
        for (const [x, dx] of [[w * 0.16, 1], [w * 0.84, -1]]) {
            for (const [y, dy] of [[h * 0.21, 1], [h * 0.79, -1]]) {
                ctx.beginPath();
                ctx.moveTo(x + corner * dx, y);
                ctx.lineTo(x, y);
                ctx.lineTo(x, y + corner * dy);
                ctx.stroke();
            }
        }
        ctx.font = `bold ${Math.max(12, w / 32)}px sans-serif`;
        for (const [id, [l, t, r, b]] of Object.entries(tracks)) {
            ctx.strokeStyle = "#61f08a";
            ctx.strokeRect(l * w, t * h, (r - l) * w, (b - t) * h);
            const label = `Pisang ${id}`, y = Math.max(0, t * h - 20);
            ctx.fillStyle = "#61f08a";
            ctx.fillRect(l * w, y, ctx.measureText(label).width + 8, 20);
            ctx.fillStyle = "#142119";
            ctx.fillText(label, l * w + 4, y + 15);
        }
    }

    function stop(message = "Kamera belum aktif.", notify = true) {
        const closed = session;
        session = null;
        clearTimeout(timer);
        waiting = false;
        stream?.getTracks().forEach(track => track.stop());
        stream = null;
        video.srcObject = null;
        overlay.width = 0;
        capture.width = 0;
        screen.hidden = true;
        button.textContent = "Start";
        status.textContent = message;
        if (closed && notify) send("stopped", closed);
    }

    function schedule(delay) {
        clearTimeout(timer);
        timer = setTimeout(takeFrame, delay);
    }

    function takeFrame() {
        if (!session || !stream || waiting) return;
        if (video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
            schedule(200);
            return;
        }
        const scale = Math.min(1, 512 / Math.max(video.videoWidth, video.videoHeight));
        capture.width = Math.round(video.videoWidth * scale);
        capture.height = Math.round(video.videoHeight * scale);
        capture.getContext("2d").drawImage(video, 0, 0, capture.width, capture.height);
        const encoded = capture.toDataURL("image/jpeg", 0.74).split(",")[1];
        capture.width = 0;
        waiting = true;
        nextCapture = performance.now() + 2500;
        send("frame", { session, number: ++number, image: encoded });
        timer = setTimeout(() => stop("Server belum membalas. Tekan Start untuk mencoba lagi."), 45000);
    }

    button.onclick = async () => {
        if (session) return stop();
        if (!navigator.mediaDevices?.getUserMedia) {
            status.textContent = "Buka aplikasi melalui HTTPS agar kamera bisa diakses.";
            return;
        }
        const opening = crypto.randomUUID();
        session = opening;
        number = 0;
        button.textContent = "Stop";
        status.textContent = "Menunggu izin kamera…";
        try {
            const camera = await navigator.mediaDevices.getUserMedia({
                video: {facingMode: {ideal: "environment"}, width: {ideal: 640}, height: {ideal: 480}},
                audio: false,
            });
            if (session !== opening || !root.isConnected) {
                camera.getTracks().forEach(track => track.stop());
                return;
            }
            stream = camera;
            camera.getVideoTracks().forEach(track => {
                track.addEventListener("ended", () => {
                    if (session === opening) stop("Kamera terputus. Tekan Start untuk mencoba lagi.");
                }, {once: true});
            });
            video.srcObject = camera;
            screen.hidden = false;
            await video.play();
            if (session !== opening) return;
            draw();
            status.textContent = "Mencari pisang…";
            schedule(2500);
        } catch (error) {
            if (session === opening) {
                stop(error.name === "NotAllowedError"
                    ? "Izin kamera ditolak. Izinkan kamera di pengaturan situs."
                    : "Kamera belum bisa dibuka. Tutup aplikasi lain yang memakai kamera.");
            }
        }
    };

    function onPageHide() { stop("Kamera belum aktif.", false); }
    window.addEventListener("pagehide", onPageHide);

    return {
        update(data, emit) {
            send = emit;
            if (!session || data?.session !== session || !waiting || data.ack !== number) return;
            waiting = false;
            status.textContent = {
                detected: "Pisang terdeteksi",
                missing: "Tidak ada pisang",
                scanning: "Mencari pisang…",
                error: "Gambar belum bisa dianalisis. Mencoba gambar berikutnya…",
            }[data.status] || "Mencari pisang…";
            draw(data.tracks);
            schedule(Math.max(0, nextCapture - performance.now()));
        },
        dispose() {
            window.removeEventListener("pagehide", onPageHide);
            stop("Kamera belum aktif.", false);
        },
    };
}

export default function({ parentElement, data, setTriggerValue }) {
    const root = parentElement.querySelector(".camera");
    let camera = instances.get(root);
    if (!camera) {
        camera = makeCamera(root);
        instances.set(root, camera);
    }
    camera.update(data, setTriggerValue);
    return () => setTimeout(() => {
        if (!root.isConnected) camera.dispose();
    }, 0);
}
"""


def show_browser_camera():
    model_path = MODEL_DIR / "MobileNetV2.tflite"
    if not model_path.is_file():
        st.error("Model MobileNetV2 untuk kamera belum ditemukan.")
        return

    install_camera_styles()
    component = st.components.v2.component(
        "banana_periodic_camera", html=BROWSER_CAMERA_HTML, css=BROWSER_CAMERA_CSS, js=BROWSER_CAMERA_JS
    )
    key = "banana_cloud_camera"
    result = st.session_state.get("browser_camera_result", {})
    preview, results = st.columns([1.5, 1], gap="large")
    with preview:
        component(
            key=key,
            data={field: result.get(field) for field in ("session", "ack", "tracks", "status")},
            on_frame_change=lambda: browser_camera_frame(key, str(model_path)),
            on_stopped_change=lambda: stop_browser_camera(key),
        )
        st.caption("Kamera web · Gambar dianalisis sekitar setiap 2,5 detik.")
    with results, st.container(key="camera_results"):
        st.subheader("Prediksi kamera")
        st.caption("MobileNetV2 · Maksimal 3 hasil.")
        predictions = [(number, stage, score) for number, (stage, score) in result.get("stages", {}).items()]
        show_camera_predictions(predictions)


def show_live_camera():
    try:
        from streamlit_webrtc import webrtc_streamer
    except ImportError:
        st.error("Kamera live membutuhkan streamlit-webrtc. Jalankan `pip install -r requirements.txt`.")
        return

    mobilenet_path = MODEL_DIR / "MobileNetV2.tflite"
    if not mobilenet_path.is_file():
        st.error("Model MobileNetV2 untuk kamera belum ditemukan.")
        return

    frames = get_camera_session()

    install_camera_styles()
    with st.container(key="camera_workspace"):
        preview, results = st.columns([1.5, 1], gap="large")
        with preview:
            if camera_url_needs_https(getattr(st.context, "url", None)):
                st.warning("Akses kamera membutuhkan HTTPS saat dibuka dari HP.")
            status = st.empty()
            with st.container(key="camera_preview"):
                camera = webrtc_streamer(
                    key=frames.component_key,
                    media_stream_constraints={
                        "video": {
                            "width": {"ideal": 512},
                            "height": {"ideal": 384},
                            "frameRate": {"ideal": 12},
                        },
                        "audio": False,
                    },
                    video_html_attrs={
                        "autoPlay": True,
                        "playsInline": True,
                        "muted": True,
                        "controls": True,
                        "style": {"width": "100%"},
                    },
                    translations={
                        "select_device": "Pilih kamera",
                        "device_access_denied": "Izin kamera ditolak. Izinkan kamera di pengaturan situs browser.",
                        "device_not_available": "Kamera tidak tersedia. Pilih kamera lain atau tutup aplikasi yang sedang memakainya.",
                    },
                    video_frame_callback=frames.receive,
                    on_video_ended=frames.on_video_ended,
                    on_change=lambda: sync_camera_capture(frames),
                    async_processing=False,
                    media_toggle_controls=False,
                )
            st.caption("Posisikan pisang di dalam panduan tengah agar terlihat jelas.")

        with results, st.container(key="camera_results"):
            st.subheader("Prediksi kamera")
            st.caption("MobileNetV2 · Maksimal 3 hasil · Tahan posisi selama 2,5 detik.")

            if not camera.state.playing:
                if camera.state.signalling:
                    status.info("Menghubungkan kamera…")
                    return
                if frames.start_interrupted:
                    status.warning("Koneksi kamera berhenti sebelum video pertama diterima.")
                else:
                    show_camera_status("idle", target=status)
                return

            show_camera_status("scanning", target=status)
            try:
                detector = load_banana_detector()
                segmenter = load_segmenter("u2netp")
                model = load_live_mobilenet(str(mobilenet_path))
            except Exception as exc:
                show_camera_status("error", target=status)
                st.error(f"Pemrosesan kamera tidak dapat disiapkan. {exc}")
                return
            detection_worker, prediction_worker = camera_workers()

            @st.fragment(run_every=CAMERA_SCAN_SECONDS)
            def show_live_result():
                poll_camera_detection(frames, detector, detection_worker)
                poll_camera_prediction(frames, model, segmenter, prediction_worker)
                if frames.detection_error:
                    show_camera_status("error", target=status)
                elif frames.tracks is None:
                    show_camera_status("scanning", target=status)
                elif not frames.tracks:
                    show_camera_status("missing", target=status)
                else:
                    show_camera_status("detected", target=status)
                    numbers = sorted(frames.tracks)[:MAX_CAMERA_PREDICTIONS]
                    predictions = [
                        (number, *frames.results.get(number, (None, None)))
                        for number in numbers
                    ]
                    show_camera_predictions(predictions)
                    if frames.prediction_error:
                        st.warning("Kematangan pisang belum bisa diprediksi. Tahan posisi pisang sebentar.")

            show_live_result()


def discard_uploaded_photos():
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    context = get_script_run_ctx()
    if context is not None:
        context.uploaded_file_mgr.remove_session_files(context.session_id)
    st.session_state.pop("analysis_results", None)
    st.session_state["photo_upload_key"] = f"uploaded_photos_{uuid4().hex}"


def show_upload(available_models):
    st.write("Unggah satu atau beberapa foto untuk membandingkan hasil ResNet50 dan MobileNetV2.")

    missing_models = [name for name in MODEL_NAMES if name not in available_models]
    if missing_models:
        st.error("File model belum ditemukan: " + ", ".join(f"{name}.keras" for name in missing_models))
        st.write("Letakkan kedua model pada folder `models` atau `Modeling Results`.")
        st.code(str(MODEL_DIR), language=None)
        return

    files = st.file_uploader(
        "Upload Images",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key=st.session_state.get("photo_upload_key", "uploaded_photos"),
    )

    signature = current_signature(files, available_models) if files else None
    if files:
        st.caption(f"{len(files)} image(s) selected")
    analyze, clear = st.columns([1, 2])
    with analyze:
        run = st.button("Analyze Images", type="primary", disabled=not files)
    if files:
        with clear:
            st.button("Hapus unggahan", on_click=discard_uploaded_photos)

    progress_area = st.empty()
    phase_area = st.empty()

    previous_results = st.session_state.get("analysis_results")
    if previous_results and previous_results["signature"] != signature:
        st.session_state.pop("analysis_results", None)
        previous_results = None
    if not run and files and previous_results and previous_results["signature"] == signature:
        previous_rows = previous_results["rows"]
        previous_successes = sum(row.get("Status") == "Berhasil" for row in previous_rows)
        progress_area.progress(
            1.0,
            text=f"Analysis complete · {previous_successes} of {len(previous_rows)} images successful",
        )
        phase_area.markdown(processing_indicator(3), unsafe_allow_html=True)

    if run:
        rows = []
        total = len(files)
        progress = progress_area.progress(0.0, text="Loading models...")
        phase_area.markdown(processing_indicator(0), unsafe_allow_html=True)
        try:
            loaded_models = load_classifiers(available_models, MODEL_NAMES)
            progress.progress(0.0, text="Preparing image processing...")
            load_segmenter()
        except Exception as exc:
            phase_area.empty()
            st.error(f"Model tidak dapat dimuat: {exc}")
            return

        for index, file in enumerate(files):
            row = {"File Name": file.name}
            try:
                phase_area.markdown(processing_indicator(0), unsafe_allow_html=True)
                progress.progress(
                    index / total,
                    text=f"Preparing image {index + 1} of {total}",
                )
                original = Image.open(io.BytesIO(file.getvalue()))
                original.load()
                masked = segment_image(original)
                prepared = prepare_canvas(masked)

                phase_area.markdown(processing_indicator(1), unsafe_allow_html=True)
                progress.progress(
                    (index + 1 / 3) / total,
                    text=f"Running ResNet50 · image {index + 1} of {total}",
                )
                scores_resnet = predict_image(prepared, "ResNet50", loaded_models["ResNet50"])

                phase_area.markdown(processing_indicator(2), unsafe_allow_html=True)
                progress.progress(
                    (index + 2 / 3) / total,
                    text=f"Running MobileNetV2 · image {index + 1} of {total}",
                )
                scores_mobile = predict_image(prepared, "MobileNetV2", loaded_models["MobileNetV2"])

                for name, scores in (
                    ("ResNet50", scores_resnet),
                    ("MobileNetV2", scores_mobile),
                ):
                    record_model_scores(row, name, scores)
                row["Comparison"] = (
                    "Match" if row["ResNet50 Stage"] == row["MobileNetV2 Stage"]
                    else "Different"
                )
                row["Status"] = "Berhasil"
            except (UnidentifiedImageError, OSError, ValueError, RuntimeError) as exc:
                row.update({"Comparison": "", "Status": f"Gagal: {exc}"})
            except Exception as exc:
                row.update({"Comparison": "", "Status": f"Gagal: {exc}"})
            rows.append(row)
            progress.progress(
                (index + 1) / total,
                text=f"Processed {index + 1} of {total} images",
            )

        success_count = sum(row.get("Status") == "Berhasil" for row in rows)
        progress.progress(
            1.0,
            text=f"Analysis complete · {success_count} of {total} images successful",
        )
        phase_area.markdown(processing_indicator(3), unsafe_allow_html=True)
        st.session_state["analysis_results"] = {"signature": signature, "rows": rows}

    results = st.session_state.get("analysis_results")
    if files and results and results["signature"] == signature:
        rows = results["rows"]
        successful_indices = [
            i for i, row in enumerate(rows)
            if row.get("Status") == "Berhasil"
        ]
        matches = sum(rows[i]["Comparison"] == "Match" for i in successful_indices)
        differences = sum(rows[i]["Comparison"] == "Different" for i in successful_indices)

        st.subheader("Analysis Results")

        if len(files) == 1:
            if successful_indices:
                left, right = st.columns([1, 1.5], gap="large")
                with left:
                    st.image(
                        display_image_in_frame(files[0], width=720, height=480),
                        caption=files[0].name,
                        use_container_width=True,
                    )
                with right:
                    show_model_results(rows[0])
            else:
                st.error(rows[0]["Status"])
        else:
            summary = st.columns(3, gap="medium")
            summary[0].metric("Images Analyzed", f"{len(successful_indices)} / {len(rows)}")
            summary[1].metric("Matching Predictions", matches)
            summary[2].metric("Different Predictions", differences)

            filter_choice = st.segmented_control(
                "Prediction Filter",
                options=["All Results", "Matching Predictions", "Different Predictions"],
                default="All Results",
                key="prediction_filter",
            )
            selected_files = st.multiselect(
                "Search File Name",
                options=list(range(len(rows))),
                format_func=lambda i: f"{i + 1}. {rows[i]['File Name']}",
                placeholder="Type part of a file name to see suggestions...",
                help="Ketik sebagian nama foto. Pilih satu atau beberapa hasil yang muncul untuk menyaring tabel dan galeri.",
                key=f"file_suggestions_{hashlib.sha256(repr(signature).encode()).hexdigest()[:12]}",
            )
            if filter_choice == "Matching Predictions":
                shown_indices = [i for i, row in enumerate(rows) if row.get("Comparison") == "Match"]
            elif filter_choice == "Different Predictions":
                shown_indices = [i for i, row in enumerate(rows) if row.get("Comparison") == "Different"]
            else:
                shown_indices = list(range(len(rows)))
            if selected_files:
                selected_set = set(selected_files)
                shown_indices = [i for i in shown_indices if i in selected_set]

            display_fields = [
                "File Name", "ResNet50 Stage", "ResNet50 Score (%)",
                "MobileNetV2 Stage", "MobileNetV2 Score (%)", "Comparison", "Status",
            ]
            shown_rows = [
                {field: rows[i].get(field, "") for field in display_fields}
                for i in shown_indices
            ]
            st.dataframe(
                pd.DataFrame(shown_rows, columns=display_fields),
                hide_index=True,
                use_container_width=True,
            )
            st.caption(f"Showing {len(shown_indices)} of {len(rows)} images")

            gallery_indices = [
                i for i in shown_indices if rows[i].get("Status") == "Berhasil"
            ]
            if gallery_indices:
                st.subheader("Image Gallery")

                page_size = 12
                page_count = (len(gallery_indices) + page_size - 1) // page_size
                if page_count > 1:
                    page = st.selectbox(
                        "Gallery Page",
                        options=list(range(1, page_count + 1)),
                        key=f"gallery_page_{filter_choice}",
                        format_func=lambda p: f"Page {p} of {page_count}",
                    )
                else:
                    page = 1

                page_indices = gallery_indices[(page - 1) * page_size : page * page_size]
                for offset in range(0, len(page_indices), 3):
                    columns = st.columns(3, gap="medium")
                    for column, i in zip(columns, page_indices[offset:offset + 3]):
                        with column:
                            show_gallery_item(files[i], rows[i], i)

                with st.expander("Inspect Image", expanded=False):
                    selected_index = st.selectbox(
                        "Select Image",
                        options=gallery_indices,
                        format_func=lambda i: f"{i + 1}. {rows[i]['File Name']}",
                    )
                    photo_col, result_col = st.columns([1, 1.5], gap="large")
                    with photo_col:
                        st.image(
                            display_image_in_frame(
                                files[selected_index], width=720, height=480
                            ),
                            caption=files[selected_index].name,
                            use_container_width=True,
                        )
                    with result_col:
                        show_model_results(rows[selected_index])
            else:
                st.info("Tidak ada foto yang sesuai dengan filter ini.")

        st.download_button(
            "Download CSV",
            data=export_csv(rows),
            file_name="banana_ripeness_comparison.csv",
            mime="text/csv",
            use_container_width=True,
        )


st.title("Klasifikasi Kematangan Pisang")
available_models = find_models()
upload_tab, camera_tab = st.tabs(["Upload Foto", "Kamera Live"], on_change="rerun")
if camera_tab.open:
    if st.session_state.pop("upload_tab_active", False):
        discard_uploaded_photos()
    with camera_tab:
        app_url = getattr(st.context, "url", None)
        host = urlsplit(app_url).hostname if app_url else None
        if host and host.endswith(".streamlit.app"):
            show_browser_camera()
        else:
            show_live_camera()
else:
    st.session_state.pop("browser_camera_result", None)
    closed_camera = st.session_state.pop("live_camera_frames", None)
    if closed_camera is not None:
        retire_camera_session(closed_camera)
    st.session_state["upload_tab_active"] = True
    with upload_tab:
        show_upload(available_models)
