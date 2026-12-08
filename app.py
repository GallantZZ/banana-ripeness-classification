import csv
import hashlib
import io
import os
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError


st.set_page_config(
    page_title="Banana Ripeness Classification",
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


@st.cache_resource(show_spinner="Preparing image processing...")
def load_segmenter():
    from rembg import new_session

    return new_session("u2net", providers=["CPUExecutionProvider"])


def segment_image(original):
    from rembg import remove

    image = ImageOps.exif_transpose(original).convert("RGB")
    image.thumbnail((1600, 1600))
    return remove(image, session=load_segmenter()).convert("RGBA")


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
    /* Hide fullscreen control only inside Image Gallery cards */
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


def show_model_results(row):
    first, second = st.columns(2, gap="medium")
    for column, name in zip((first, second), MODEL_NAMES):
        with column:
            with st.container(border=True):
                st.markdown(f"**{name}**")
                st.metric("Ripeness Stage", row[f"{name} Stage"])
                st.metric("Model Score", f'{row[f"{name} Score (%)"]:.2f}%')
    if row["Comparison"] == "Match":
        st.caption("Kedua model menghasilkan prediksi tingkat kematangan yang sama.")
    else:
        st.caption("Kedua model menghasilkan prediksi tingkat kematangan yang berbeda.")


st.title("Banana Ripeness Classification")
st.write("Unggah satu atau beberapa foto untuk membandingkan hasil ResNet50 dan MobileNetV2.")

available_models = find_models()
missing_models = [name for name in MODEL_NAMES if name not in available_models]
if missing_models:
    st.error("File model belum ditemukan: " + ", ".join(f"{name}.keras" for name in missing_models))
    st.write("Letakkan kedua model pada folder `models` atau `Modeling Results`.")
    st.code(str(MODEL_DIR), language=None)
    st.stop()

files = st.file_uploader(
    "Upload Images",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True,
)

signature = current_signature(files, available_models) if files else None
if files:
    st.caption(f"{len(files)} image(s) selected")
run = st.button("Analyze Images", type="primary", disabled=not files)

progress_area = st.empty()
phase_area = st.empty()

previous_results = st.session_state.get("analysis_results")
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
        loaded_models = {
            name: load_classifier(
                str(available_models[name]),
                available_models[name].stat().st_mtime_ns,
            )
            for name in MODEL_NAMES
        }
        progress.progress(0.0, text="Preparing image processing...")
        load_segmenter()
    except Exception as exc:
        phase_area.empty()
        st.error(f"Model tidak dapat dimuat: {exc}")
        st.stop()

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
                stage_idx = int(np.argmax(scores))
                row[f"{name} Stage"] = STAGES[stage_idx]
                row[f"{name} Score (%)"] = round(float(scores[stage_idx]) * 100, 2)
                for i, score in enumerate(scores, start=1):
                    row[f"{name} Stage {i} (%)"] = round(float(score) * 100, 2)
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
            st.write("Prediksi kedua model langsung ditampilkan pada setiap foto. Gunakan halaman untuk melihat foto lainnya.")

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
                st.write("Pemeriksaan foto secara rinci bersifat opsional. Semua hasil sudah tersedia pada tabel dan galeri.")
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
