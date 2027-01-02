"""Interactive Streamlit dashboard for Malaysian Local Food Classification (9 Classes).

Features:
  - Upload a photo, capture via camera, or click any of 9 built-in sample dishes
  - Real-time PyTorch inference on CPU with measured inference latency (ms)
  - Displays Top-1 predicted dish, confidence score, Top-3 confidence bar chart, and full probabilities
  - Model Info & Benchmark tab displaying dataset cleaning stats, curves, and model comparison results
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torchvision.transforms as transforms
from PIL import Image, ImageOps, UnidentifiedImageError

from src.models import build_model, count_parameters

# Reduce CPU thread contention on Streamlit Community Cloud (~1 GB RAM, shared vCPUs)
torch.set_num_threads(2)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
SAMPLES_DIR = BASE_DIR / "samples"
ASSETS_DIR = BASE_DIR / "assets"
PLOTS_DIR = ASSETS_DIR / "plots"

SUMMARY_PATH = MODELS_DIR / "results_summary.json"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"

DISH_DESCRIPTIONS = {
    "fried_noodles": "Stir-fried noodles (Mee Goreng / Char Kway Teow style) with savoury sauce and toppings.",
    "fried_rice": "Wok-fried rice (Nasi Goreng) tossed with garlic, egg, soy sauce, and aromatics.",
    "kaya_toast": "Toasted bread spread with coconut-egg jam (kaya) and butter, classic kopitiam breakfast.",
    "laksa": "Spicy noodle soup in rich coconut curry or tangy tamarind broth with garnishes.",
    "mixed_rice": "Economy rice (Nasi Campur / Chap Fan) pairing steamed rice with assorted cooked dishes.",
    "nasi_lemak": "Fragrant coconut-milk rice served with sambal, anchovies, peanuts, egg, and cucumber.",
    "popiah": "Thin crepe-wrapped fresh spring roll filled with savoury turnip, veggies, and sweet sauce.",
    "roti_canai": "Flaky, pan-griddled flatbread traditionally served alongside dhal or curry.",
    "satay": "Charcoal-grilled skewered meat served with rich, spiced peanut dipping sauce.",
}


def format_dish(label: str) -> str:
    return label.replace("_", " ").title()


@st.cache_data
def load_metadata() -> tuple[dict, dict | None]:
    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        class_meta = json.load(f)
    summary = None
    if SUMMARY_PATH.exists():
        with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
            summary = json.load(f)
    return class_meta, summary


def resolve_checkpoint(class_meta: dict, summary: dict | None) -> tuple[str, Path]:
    if summary and "recommended_winner" in summary:
        slug = summary["recommended_winner"]["slug"]
        candidate = MODELS_DIR / f"best_{slug}.pth"
        if candidate.exists():
            return slug, candidate
    for slug in ("vit_small", "resnet50", "customcnn", "mlp"):
        candidate = MODELS_DIR / f"best_{slug}.pth"
        if candidate.exists():
            return slug, candidate
    raise FileNotFoundError(
        "No trained model checkpoint found in `models/`. "
        "Place `best_vit_small.pth` (or the winning checkpoint) in `models/`."
    )


@st.cache_resource(show_spinner="Loading trained deep learning model...")
def load_inference_bundle(slug: str, ckpt_path_str: str, class_meta: dict):
    ckpt_path = Path(ckpt_path_str)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    model = build_model(slug, num_classes=class_meta["num_classes"], pretrained=False)
    total_params, trainable_params = count_parameters(model)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    norm_cfg = class_meta["normalization"][slug]
    img_size = int(ckpt.get("img_size", norm_cfg["img_size"]))
    mean = ckpt.get("mean", norm_cfg["mean"])
    std = ckpt.get("std", norm_cfg["std"])

    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(tuple(mean), tuple(std)),
    ])

    info = {
        "slug": slug,
        "model_name": ckpt.get("model_name", slug),
        "img_size": img_size,
        "mean": mean,
        "std": std,
        "best_epoch": ckpt.get("best_epoch"),
        "best_val_f1": ckpt.get("best_val_f1"),
        "best_val_acc": ckpt.get("best_val_acc"),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "size_mb": ckpt_path.stat().st_size / (1024 * 1024),
    }
    return model, transform, info


def load_and_validate_image(source) -> tuple[Image.Image | None, str | None]:
    """Safely open, decode, and run basic sanity checks on an uploaded/captured image."""
    try:
        if hasattr(source, "seek"):
            source.seek(0)
        with Image.open(source) as im:
            im.load()
            rgb = ImageOps.exif_transpose(im).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return None, (
            "Invalid or corrupted file. Please upload a real, readable image "
            "(JPG, JPEG, PNG, or WEBP)."
        )

    width, height = rgb.size
    if width < 32 or height < 32:
        return None, (
            f"Image resolution is too small ({width}×{height} px). "
            "Please upload a clearer photo (at least 32×32 px)."
        )

    aspect_ratio = max(width / height, height / width)
    if aspect_ratio > 5.0:
        return None, (
            f"Unusual image aspect ratio ({width}×{height} px). "
            "Please upload a standard photo of a single dish rather than a banner or thin strip."
        )

    pixel_std = float(np.asarray(rgb, dtype=np.float32).std())
    if pixel_std < 5.0:
        return None, (
            "The uploaded image appears blank or solid-colored. "
            "Please upload a valid photograph of a Malaysian dish."
        )

    return rgb, None


def predict_image(
    pil_image: Image.Image,
    model: torch.nn.Module,
    transform: transforms.Compose,
    classes: list[str],
) -> tuple[pd.DataFrame, float, float, float]:
    rgb = ImageOps.exif_transpose(pil_image).convert("RGB")
    t_total_start = time.perf_counter()
    tensor = transform(rgb).unsqueeze(0)

    t_infer_start = time.perf_counter()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.float64)
    infer_ms = (time.perf_counter() - t_infer_start) * 1000.0
    total_ms = (time.perf_counter() - t_total_start) * 1000.0

    if probs.ndim != 1 or len(probs) != len(classes):
        raise ValueError("Unexpected model output shape.")
    if not np.all(np.isfinite(probs)) or not np.isclose(probs.sum(), 1.0, atol=1e-3):
        raise ValueError("Model returned invalid probability values.")

    clipped = np.clip(probs, 1e-12, 1.0)
    norm_entropy = float(-np.sum(clipped * np.log(clipped)) / math.log(len(classes)))

    results = pd.DataFrame({
        "Class": classes,
        "Dish": [format_dish(c) for c in classes],
        "Confidence": [float(p) for p in probs],
        "Confidence (%)": [float(p) * 100.0 for p in probs],
    }).sort_values("Confidence", ascending=False).reset_index(drop=True)
    return results, infer_ms, total_ms, norm_entropy


def assess_prediction_relevance(preds_df: pd.DataFrame, norm_entropy: float) -> tuple[str, str]:
    """Return ('ok' | 'warn' | 'reject', message) using MSP, entropy, and Top-1/Top-2 margin."""
    top1_conf = float(preds_df.iloc[0]["Confidence (%)"])
    top2_conf = float(preds_df.iloc[1]["Confidence (%)"]) if len(preds_df) > 1 else 0.0
    margin = top1_conf - top2_conf

    if top1_conf < 60.0 or norm_entropy > 0.65 or (top1_conf < 75.0 and margin < 15.0):
        return (
            "reject",
            "Irrelevant or unrecognized image: this photo does not match any of the 9 supported "
            "Malaysian local food dishes with sufficient certainty "
            f"(Top-1: {top1_conf:.1f}%, Top-1/Top-2 gap: {margin:.1f}%, uncertainty score: {norm_entropy:.2f}). "
            "Please upload a clear, close-up photo of one supported dish.",
        )

    if top1_conf < 75.0 or norm_entropy > 0.45:
        return (
            "warn",
            f"Moderate confidence ({top1_conf:.1f}%): double-check this prediction visually. "
            "Images with multiple dishes, heavy filters, or non-supported foods may lower reliability.",
        )

    return "ok", ""


def render_top3_chart(top3_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    ordered = top3_df.iloc[::-1]
    colors = ["#90CAF9", "#42A5F5", "#1565C0"][-len(ordered):]
    bars = ax.barh(ordered["Dish"], ordered["Confidence (%)"], color=colors, height=0.58)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Confidence (%)")
    ax.set_title("Top-3 Predicted Classes", fontsize=11, fontweight="bold", loc="left")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, val in zip(bars, ordered["Confidence (%)"]):
        ax.text(
            min(val + 1.5, 96),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#111827",
        )
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ------------------------------------------------------------------------------
# Page Configuration & Styling
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Malaysian Local Food Classifier",
    page_icon="🍛",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .hero-card {
            background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 100%);
            padding: 1.35rem 1.6rem;
            border-radius: 14px;
            color: #ffffff;
            margin-bottom: 1.2rem;
        }
        .hero-card h1 {
            margin: 0;
            font-size: 1.85rem;
            font-weight: 700;
            color: #ffffff;
        }
        .hero-card p {
            margin: 0.35rem 0 0 0;
            color: #dbeafe;
            font-size: 0.96rem;
        }
        .prediction-card {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-left: 5px solid #1565c0;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.9rem;
        }
        .prediction-label {
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748b;
            margin: 0;
        }
        .prediction-title {
            font-size: 1.7rem;
            font-weight: 700;
            color: #0f172a;
            margin: 0.15rem 0 0.25rem 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

try:
    if not CLASS_NAMES_PATH.is_file():
        raise FileNotFoundError(f"Missing `{CLASS_NAMES_PATH.name}` in `models/`.")
    class_meta, summary = load_metadata()
    classes = class_meta["classes"]
    model_slug, ckpt_path = resolve_checkpoint(class_meta, summary)
    model, transform, model_info = load_inference_bundle(model_slug, str(ckpt_path), class_meta)
except Exception as exc:
    st.error("Unable to load the trained model or class metadata.")
    st.exception(exc)
    st.stop()

# ------------------------------------------------------------------------------
# Sidebar — Model Information Panel
# ------------------------------------------------------------------------------
with st.sidebar:
    st.header("ℹ️ Model Info")
    st.markdown(f"**Active Model:** `{model_info['model_name']}`")
    st.markdown(f"**Architecture:** `vit_small_patch16_224`" if model_slug == "vit_small" else f"**Architecture:** `{model_slug}`")
    st.markdown(f"**Classes:** {len(classes)} Malaysian local dishes")
    st.markdown(f"**Input Size:** {model_info['img_size']} × {model_info['img_size']} px")
    st.markdown(f"**Parameters:** {model_info['total_params']:,}")
    st.markdown(f"**Checkpoint Size:** {model_info['size_mb']:.1f} MB")

    if summary and "recommended_winner" in summary:
        win = summary["recommended_winner"]
        st.metric("Test Accuracy", f"{win['Test Accuracy'] * 100:.2f}%")
        st.metric("Test Macro-F1", f"{win['Macro F1']:.4f}")
    elif model_info["best_val_acc"] is not None:
        st.metric("Best Val Accuracy", f"{model_info['best_val_acc'] * 100:.2f}%")
        st.metric("Best Val Macro-F1", f"{model_info['best_val_f1']:.4f}")
        st.caption(f"Saved at epoch {model_info['best_epoch']}")

    st.divider()
    st.markdown("**Supported Dishes**")
    st.write(", ".join(format_dish(c) for c in classes))
    st.divider()
    st.caption(
        "Dataset: Kaggle `karkengchan/malaysia-food-11` (9 local food classes; "
        "`hamburger` and `fish_and_chips` excluded)."
    )
    st.caption(
        "⚠️ Disclaimer: Educational prototype for AI Assignment 2. Single-dish images "
        "produce the most reliable predictions. Inputs outside the 9 classes are screened "
        "using confidence, Top-1/Top-2 margin, and prediction entropy thresholds."
    )

# ------------------------------------------------------------------------------
# Header Banner
# ------------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <h1>🍛 Malaysian Local Food Classification</h1>
        <p>Upload a dish photo, snap with your camera, or pick a sample below for real-time deep learning inference with confidence scores and measured latency.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_classify, tab_benchmark = st.tabs(["🔍 Live Classifier", "📊 Model Info & Benchmark"])

# ------------------------------------------------------------------------------
# TAB 1 — Live Classifier
# ------------------------------------------------------------------------------
with tab_classify:
    col_input, col_output = st.columns([1.05, 1.0], gap="large")

    selected_image: Image.Image | None = None
    image_error: str | None = None
    image_source_label: str = ""

    with col_input:
        st.subheader("1. Choose or Capture a Food Image")
        input_mode = st.radio(
            "Input source",
            ["Upload Image", "Camera Input", "Sample Dishes (9)"],
            horizontal=True,
            label_visibility="collapsed",
        )

        if input_mode == "Upload Image":
            uploaded = st.file_uploader(
                "Upload a Malaysian food photo",
                type=["jpg", "jpeg", "png", "webp"],
                help="Supports JPG, JPEG, PNG, and WEBP images.",
            )
            if uploaded is not None:
                selected_image, image_error = load_and_validate_image(uploaded)
                image_source_label = f"Uploaded: {uploaded.name}"

        elif input_mode == "Camera Input":
            cam_photo = st.camera_input("Take a photo of a dish")
            if cam_photo is not None:
                selected_image, image_error = load_and_validate_image(cam_photo)
                image_source_label = "Camera capture"

        else:
            st.caption("Click any dish below for instant 1-click testing:")
            if "sample_choice" not in st.session_state:
                st.session_state["sample_choice"] = classes[0]

            sample_grid = st.columns(3)
            for idx, cls in enumerate(classes):
                sample_path = SAMPLES_DIR / f"{cls}.jpg"
                with sample_grid[idx % 3]:
                    if sample_path.exists():
                        st.image(str(sample_path), use_container_width=True)
                    if st.button(
                        format_dish(cls),
                        key=f"btn_sample_{cls}",
                        use_container_width=True,
                        type="primary" if st.session_state["sample_choice"] == cls else "secondary",
                    ):
                        st.session_state["sample_choice"] = cls

            chosen_cls = st.session_state["sample_choice"]
            chosen_path = SAMPLES_DIR / f"{chosen_cls}.jpg"
            if chosen_path.exists():
                selected_image, image_error = load_and_validate_image(chosen_path)
                image_source_label = f"Built-in sample: {format_dish(chosen_cls)}"

        if image_error is not None:
            st.error(image_error)
        elif selected_image is not None and input_mode != "Sample Dishes (9)":
            st.image(selected_image, caption=image_source_label, use_container_width=True)

    with col_output:
        st.subheader("2. Prediction Results")
        if image_error is not None:
            st.error("Classification aborted because the input file is invalid or unusable.")
        elif selected_image is None:
            st.info("Upload an image, capture a photo, or switch to **Sample Dishes (9)** to run live classification.")
        else:
            if input_mode == "Sample Dishes (9)":
                st.image(selected_image, caption=image_source_label, width=300)

            try:
                preds_df, infer_ms, total_ms, norm_entropy = predict_image(
                    selected_image, model, transform, classes
                )
            except Exception as exc:
                st.error("Prediction failed. Please try a different image.")
                st.exception(exc)
                st.stop()

            status, status_msg = assess_prediction_relevance(preds_df, norm_entropy)
            top1 = preds_df.iloc[0]

            if status == "reject":
                st.error(status_msg)
                m1, m2, m3 = st.columns(3)
                m1.metric("Max Confidence", f"{top1['Confidence (%)']:.2f}%")
                m2.metric("Inference Time", f"{infer_ms:.1f} ms")
                m3.metric("Total Pipeline", f"{total_ms:.1f} ms")
                st.markdown(
                    "**Supported dishes:** " + ", ".join(format_dish(c) for c in classes)
                )
                with st.expander("View raw probability scores (for inspection)"):
                    render_top3_chart(preds_df.head(3))
                    display_df = preds_df[["Dish", "Confidence (%)"]].copy()
                    display_df["Confidence (%)"] = display_df["Confidence (%)"].map(lambda x: f"{x:.2f}%")
                    st.dataframe(display_df, hide_index=True, use_container_width=True)
            else:
                st.markdown(
                    f"""
                    <div class="prediction-card">
                        <p class="prediction-label">Top-1 Predicted Dish</p>
                        <p class="prediction-title">{top1['Dish']}</p>
                        <p style="margin:0;color:#475569;font-size:0.92rem;">
                            {DISH_DESCRIPTIONS.get(top1['Class'], '')}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                m1, m2, m3 = st.columns(3)
                m1.metric("Confidence", f"{top1['Confidence (%)']:.2f}%")
                m2.metric("Inference Time", f"{infer_ms:.1f} ms")
                m3.metric("Total Pipeline", f"{total_ms:.1f} ms")

                if status == "warn":
                    st.warning(status_msg)

                render_top3_chart(preds_df.head(3))

                with st.expander("View all 9 class probabilities"):
                    display_df = preds_df[["Dish", "Confidence (%)"]].copy()
                    display_df["Confidence (%)"] = display_df["Confidence (%)"].map(lambda x: f"{x:.2f}%")
                    st.dataframe(display_df, hide_index=True, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 2 — Model Info & Benchmark
# ------------------------------------------------------------------------------
with tab_benchmark:
    st.subheader("Experiment Comparison (4 Models, 3 Distinct Families)")
    st.markdown(
        "All models were trained on the exact same stratified **70% / 15% / 15%** split of the cleaned "
        "9-class Malaysian Local Food dataset (`karkengchan/malaysia-food-11`, excluding `hamburger` and `fish_and_chips`)."
    )

    comp_csv = ASSETS_DIR / "model_comparison.csv"
    if comp_csv.exists():
        comp_df = pd.read_csv(comp_csv)
        st.dataframe(comp_df, hide_index=True, use_container_width=True)
    else:
        st.info(
            "Full unseen test-set comparison (`model_comparison.csv`) will appear here once "
            "the evaluation outputs are placed in `assets/`. "
            "Below are the validation peaks saved from the Colab training run:"
        )
        rows = []
        for slug, label, fam in [
            ("vit_small", "ViT-Small (vit_small_patch16_224)", "Vision Transformer"),
            ("resnet50", "ResNet-50 (Pretrained)", "CNN (Pretrained)"),
            ("customcnn", "CustomCNN (From Scratch)", "CNN (Ablation)"),
            ("mlp", "MLP Baseline (64x64)", "Feedforward NN"),
        ]:
            hpath = ASSETS_DIR / f"history_{slug}.csv"
            if hpath.exists():
                hdf = pd.read_csv(hpath)
                best_row = hdf.loc[hdf["val_macro_f1"].idxmax()]
                rows.append({
                    "Model": label,
                    "Family": fam,
                    "Best Epoch": int(best_row["epoch"]),
                    "Best Val Acc": round(float(best_row["val_acc"]), 4),
                    "Best Val Macro-F1": round(float(best_row["val_macro_f1"]), 4),
                    "History Status": f"{len(hdf)} epochs saved",
                })
            elif slug == model_info["slug"] and model_info["best_val_f1"] is not None:
                rows.append({
                    "Model": label,
                    "Family": fam,
                    "Best Epoch": model_info["best_epoch"],
                    "Best Val Acc": round(float(model_info["best_val_acc"]), 4),
                    "Best Val Macro-F1": round(float(model_info["best_val_f1"]), 4),
                    "History Status": "Best checkpoint saved (CSV interrupted)",
                })
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    # Plots section (renders automatically as evaluation plots are dropped into assets/plots/)
    eval_plots = [
        ("metrics_comparison_bar.png", "Performance vs Deployment Readiness"),
        ("confusion_matrices_grid.png", "Confusion Matrices — Test Set (All 4 Models)"),
        ("val_comparison_curves.png", "Validation Accuracy & Macro-F1 Comparison"),
        ("learning_curves_all.png", "Training vs Validation Learning Curves"),
        ("misclassified_vit_small.png", "ViT-Small — Highest-Confidence Misclassified Samples"),
        ("misclassified_resnet50.png", "ResNet-50 — Highest-Confidence Misclassified Samples"),
    ]
    available_eval_plots = [(p, t) for p, t in eval_plots if (PLOTS_DIR / p).exists()]
    if available_eval_plots:
        st.divider()
        st.subheader("Evaluation Visualizations")
        for fname, title in available_eval_plots:
            st.markdown(f"**{title}**")
            st.image(str(PLOTS_DIR / fname), use_container_width=True)
    else:
        # Render interactive validation curve from available CSVs immediately
        hist_curves = {}
        for slug, label in [("mlp", "MLP Baseline"), ("customcnn", "CustomCNN"), ("resnet50", "ResNet-50")]:
            hp = ASSETS_DIR / f"history_{slug}.csv"
            if hp.exists():
                hist_curves[label] = pd.read_csv(hp).set_index("epoch")["val_macro_f1"]
        if hist_curves:
            st.divider()
            st.subheader("Saved Validation Macro-F1 Curves")
            st.line_chart(pd.DataFrame(hist_curves))

    st.divider()
    st.subheader("Data Cleaning & Exploratory Data Analysis")
    c_clean, c_eda = st.columns(2)
    with c_clean:
        clean_csv = ASSETS_DIR / "cleaning_report.csv"
        if clean_csv.exists():
            st.markdown("**Data Cleaning Summary (9,000 raw → 8,872 clean)**")
            st.dataframe(pd.read_csv(clean_csv), hide_index=True, use_container_width=True)
    with c_eda:
        eda_csv = ASSETS_DIR / "eda_image_stats.csv"
        if eda_csv.exists():
            st.markdown("**Per-Class Image Size & Resolution Stats**")
            st.dataframe(pd.read_csv(eda_csv), hide_index=True, use_container_width=True)

    eda_plot_cols = st.columns(2)
    for col, (fname, title) in zip(
        eda_plot_cols,
        [
            ("class_distribution_cleaning.png", "Raw vs Cleaned Class Distribution"),
            ("eda_size_resolution.png", "File Size & Resolution per Class"),
        ],
    ):
        p = PLOTS_DIR / fname
        if p.exists():
            with col:
                st.markdown(f"**{title}**")
                st.image(str(p), use_container_width=True)
