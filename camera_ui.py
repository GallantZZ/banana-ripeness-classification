from html import escape

import streamlit as st


_STATUS_LABELS = {
    "idle": "Kamera belum aktif",
    "scanning": "Mencari pisang…",
    "missing": "Tidak ada pisang",
    "detected": "Pisang terdeteksi",
    "error": "Deteksi pisang gagal",
}

_CAMERA_STYLES = """
<style>
    .st-key-camera_workspace {
        --camera-pine: #142119;
        --camera-gold: #e7c88a;
        --camera-lime: #61f08a;
    }

    .st-key-camera_preview iframe[title*="streamlit_webrtc"] {
        background: var(--camera-pine, #142119);
        border-radius: 16px;
        box-shadow:
            0 0 0 1px rgba(129, 111, 73, 0.4),
            0 12px 32px rgba(20, 33, 25, 0.12);
    }

    .banana-camera-status {
        --status-accent: #c6cfbe;
        align-items: center;
        background: linear-gradient(108deg, #223529, var(--camera-pine, #142119) 78%);
        border: 1px solid #49584a;
        border-radius: 12px;
        color: #faf8ef;
        display: flex;
        font-size: 0.875rem;
        font-weight: 620;
        gap: 0.8rem;
        line-height: 1.35;
        min-height: 44px;
        padding: 0.55rem 0.9rem;
        transition: border-color 160ms ease;
    }

    .banana-camera-status[data-state="scanning"],
    .banana-camera-status[data-state="missing"] {
        --status-accent: var(--camera-gold, #e7c88a);
    }

    .banana-camera-status[data-state="detected"] {
        --status-accent: var(--camera-lime, #61f08a);
        border-color: #4a7b55;
    }

    .banana-camera-status[data-state="error"] {
        --status-accent: #ffad92;
    }

    .banana-camera-status__light {
        background: var(--status-accent);
        border-radius: 50%;
        flex: 0 0 0.48rem;
        height: 0.48rem;
        position: relative;
    }

    .banana-camera-status__light::after {
        border: 1px solid var(--status-accent);
        border-radius: inherit;
        content: "";
        inset: -4px;
        opacity: 0.42;
        position: absolute;
    }

    .banana-camera-status[data-state="scanning"] .banana-camera-status__light::after {
        animation: banana-camera-confirm 460ms ease-out;
    }

    .banana-camera-status[data-state="detected"] .banana-camera-status__light::after {
        animation: banana-camera-confirm 340ms ease-out;
    }

    @keyframes banana-camera-confirm {
        0% { opacity: 0.9; transform: scale(0.5); }
        62% { opacity: 0.65; transform: scale(1.16); }
        100% { opacity: 0.42; transform: scale(1); }
    }

    .st-key-camera_results .banana-camera-predictions {
        display: grid;
        gap: 0.65rem;
        list-style: none;
        margin: 0;
        padding: 0;
    }

    .st-key-camera_results .banana-camera-card {
        align-items: end;
        background: color-mix(in srgb, currentColor 3%, transparent);
        border: 1px solid color-mix(in srgb, currentColor 16%, transparent);
        border-radius: 12px;
        display: grid;
        gap: 0.62rem 0.8rem;
        grid-template-columns: minmax(0, 1fr) auto;
        min-height: 94px;
        padding: 0.8rem 0.85rem;
    }

    .banana-camera-card__main {
        align-self: center;
        display: grid;
        gap: 0.42rem;
        justify-items: start;
        min-width: 0;
    }

    .banana-camera-card__object {
        background: var(--camera-pine, #142119);
        border: 1px solid #365a3d;
        border-radius: 5px;
        color: var(--camera-lime, #61f08a);
        display: inline-block;
        font-size: 0.75rem;
        font-variant-numeric: tabular-nums;
        font-weight: 690;
        line-height: 1.25;
        padding: 0.2rem 0.42rem;
        white-space: nowrap;
    }

    .banana-camera-card__stage {
        font-size: clamp(1.18rem, 2.1vw, 1.6rem);
        font-weight: 660;
        letter-spacing: -0.035em;
        line-height: 1.15;
    }

    .banana-camera-card__pending {
        font-size: 0.88rem;
        font-weight: 530;
        line-height: 1.35;
    }

    .banana-camera-card__score {
        display: grid;
        gap: 0.1rem;
        justify-items: end;
        line-height: 1.25;
        padding-bottom: 0.04rem;
    }

    .banana-camera-card__score-label {
        font-size: 0.75rem;
    }

    .banana-camera-card__score-value {
        font-size: 1rem;
        font-variant-numeric: tabular-nums;
        font-weight: 620;
    }

    @media (prefers-reduced-motion: reduce) {
        .banana-camera-status { transition: none; }
        .banana-camera-status .banana-camera-status__light::after {
            animation: none !important;
        }
    }
</style>
"""


def install_camera_styles():
    st.html(_CAMERA_STYLES)


def show_camera_status(state, target=st):
    label = _STATUS_LABELS[state]
    target.html(
        f'<div class="banana-camera-status" data-state="{state}" '
        'role="status" aria-live="polite" aria-atomic="true">'
        '<span class="banana-camera-status__light" aria-hidden="true"></span>'
        f'<span>{label}</span></div>'
    )


def show_camera_predictions(predictions):
    cards = []
    for number, stage, score in predictions:
        number = int(number)
        stage_html = (
            '<span class="banana-camera-card__pending">Menstabilkan posisi…</span>'
            if stage is None
            else f'<strong class="banana-camera-card__stage">{escape(stage)}</strong>'
        )
        score_html = ""
        if score is not None:
            score_html = (
                '<span class="banana-camera-card__score">'
                '<span class="banana-camera-card__score-label">Skor model</span>'
                f'<strong class="banana-camera-card__score-value">{score:.2f}%</strong></span>'
            )
        cards.append(
            f'<li class="banana-camera-card" data-number="{number}">'
            '<div class="banana-camera-card__main">'
            f'<span class="banana-camera-card__object">Pisang {number}</span>'
            f'{stage_html}</div>{score_html}</li>'
        )

    if cards:
        st.html(
            '<ol class="banana-camera-predictions" role="list" aria-label="Hasil prediksi kematangan">'
            f'{"".join(cards)}</ol>'
        )
