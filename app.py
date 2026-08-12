"""Streamlit UI - HNPD Image Quality Analyzer, Preprocessing and OCR.

- Step 1: Image Quality Analyzer (Phase 1 - Step 1)
- Step 2: Adaptive Preprocessing Decision Engine (Phase 1 - Step 2)
- Step 3: Intelligent Adaptive OCR (Phase 1 - Step 3)
- Step 4: OCR Accuracy Evaluation (Phase 1 - Step 4)
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import streamlit as st

from hnpd.quality import config as quality_config
from hnpd.quality.analyzer import analyze_image, load_image
from hnpd.preprocessing import config as preprocessing_config
from hnpd.preprocessing.preprocessor import run_preprocessing
from hnpd.ocr import config as ocr_config
from hnpd.ocr.ocr_runner import run_ocr
from hnpd.evaluation import config as evaluation_config
from hnpd.evaluation import generate_charts, run_evaluation

st.set_page_config(page_title="HNPD - Image Quality & Preprocessing", layout="wide")

st.title("Intelligent Adaptive OCR and Hybrid Semantic Similarity Framework")
st.caption(
    "Phase 1 - Milestone 1 | Image quality analysis + adaptive preprocessing "
    "+ adaptive OCR + OCR accuracy evaluation."
)

# ---------------------------------------------------------------------------
# Dataset sample picker metadata
# ---------------------------------------------------------------------------
dataset_records: list[dict] = []
if quality_config.DEFAULT_DATASET_JSON.exists():
    try:
        with open(quality_config.DEFAULT_DATASET_JSON, encoding="utf-8") as handle:
            dataset_records = json.load(handle)
    except Exception:  # noqa: BLE001 - the UI should not crash on a bad file
        dataset_records = []


@st.cache_data(show_spinner=False)
def evaluate_ocr(sample_size: int, seed: int) -> dict:
    """Run the OCR evaluation (cached so re-runs are instant)."""
    return run_evaluation(sample_size=sample_size, seed=seed)


# ---------------------------------------------------------------------------
# Sidebar: step selection + image input
# ---------------------------------------------------------------------------
st.sidebar.header("Navigation")
step = st.sidebar.radio(
    "Step",
    options=[
        "Step 1 - Quality Analysis",
        "Step 2 - Adaptive Preprocessing",
        "Step 3 - OCR",
        "Step 4 - OCR Evaluation",
    ],
    index=3,
)

st.sidebar.header("Input")
uploaded = None
if step == "Step 4 - OCR Evaluation":
    # Evaluation does not need a single image: it runs over the dataset.
    pass
else:
    uploaded = st.sidebar.file_uploader(
        "Upload a handwritten image",
        type=[fmt.lstrip(".") for fmt in sorted(quality_config.SUPPORTED_FORMATS)],
    )

dataset_options = {
    rec["image"]: str(quality_config.DATASET_ROOT / rec["image"])
    for rec in dataset_records
    if (quality_config.DATASET_ROOT / rec["image"]).exists()
}
selected_sample = st.sidebar.selectbox(
    "Or pick a dataset sample",
    options=[""] + list(dataset_options.keys()),
    format_func=lambda x: x or "None",
)

# ---------------------------------------------------------------------------
# Step 4 - OCR Accuracy Evaluation (does not need an input image)
# ---------------------------------------------------------------------------
if step == "Step 4 - OCR Evaluation":
    st.subheader("Step 4 - OCR Accuracy Evaluation")
    st.caption(
        "Runs the adaptive OCR pipeline over samples of the IAM handwritten "
        "dataset and compares the output against the provided transcriptions. "
        "Displays Character/Word Error Rates, accuracies and average OCR "
        "confidence, and saves `evaluation.csv`, `summary_report.json` and "
        "evaluation charts."
    )

    max_samples = max(len(dataset_records), 1)
    with st.sidebar:
        st.sidebar.header("Evaluation")
        sample_size = st.sidebar.number_input(
            "Samples to evaluate",
            min_value=1,
            max_value=max_samples,
            value=min(evaluation_config.DEFAULT_SAMPLE_SIZE, max_samples),
            step=1,
            help=f"Dataset has {max_samples} records. Higher values are slower.",
        )
        seed = st.sidebar.number_input(
            "Random seed",
            min_value=0,
            value=evaluation_config.DEFAULT_SEED,
            step=1,
            help="Seeded sampling makes the evaluation reproducible.",
        )
        run_button = st.sidebar.button("Run Evaluation", type="primary")

    if run_button:
        with st.spinner(
            f"Running OCR over {sample_size} dataset samples - this may take a few minutes..."
        ):
            st.session_state["evaluation_result"] = evaluate_ocr(
                sample_size=int(sample_size), seed=int(seed)
            )

    result = st.session_state.get("evaluation_result")
    if result is None:
        st.info(
            "Configure the sample size on the left sidebar and press "
            "**Run Evaluation** to compare the OCR output against the IAM "
            "dataset transcriptions."
        )
        st.stop()

    summary = result["summary"]
    dset = result["dataset"]

    st.success(
        f"Evaluation complete - {summary['samples_evaluated']} samples "
        f"evaluated (seed {dset['seed']})."
    )

    st.divider()
    st.markdown("#### Aggregate Metrics")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Character Error Rate", f"{summary['character_error_rate'] * 100:.2f}%")
    c2.metric("Word Error Rate", f"{summary['word_error_rate'] * 100:.2f}%")
    c3.metric("Character Accuracy", f"{summary['character_accuracy'] * 100:.2f}%")
    c4.metric("Word Accuracy", f"{summary['word_accuracy'] * 100:.2f}%")
    c5.metric(
        "Avg OCR Confidence",
        f"{summary['average_ocr_confidence']:.1f} / 100"
        if summary["average_ocr_confidence"] is not None
        else "N/A",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.write(
            "• " + ", ".join(
                f"**{engine}**: {count}"
                for engine, count in summary["engine_distribution"].items()
            )
        )
    with c2:
        st.write(
            "• " + ", ".join(
                f"**{grade}**: {count}"
                for grade, count in summary["grade_distribution"].items()
            )
        )

    st.divider()

    st.markdown("#### Evaluation Charts")
    chart_paths = generate_charts(result)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.image(chart_paths["summary_metrics.png"], width="stretch")
    with c2:
        st.image(chart_paths["confidence_distribution.png"], width="stretch")

    c3, c4 = st.columns(2, gap="large")
    with c3:
        st.image(chart_paths["error_distribution.png"], width="stretch")
    with c4:
        st.image(chart_paths["per_sample_cer.png"], width="stretch")

    st.divider()

    st.markdown("#### Per-Sample Results")
    st.dataframe(
        result["per_sample"],
        width="stretch",
        column_config={
            "image": "Image",
            "engine": "Engine",
            "quality_grade": "Grade",
            "ocr_confidence_pct": st.column_config.NumberColumn(
                "Confidence", format="%.1f%%"
            ),
            "wer": st.column_config.NumberColumn("WER", format="%.3f"),
            "word_accuracy": st.column_config.NumberColumn(
                "Word Acc.", format="%.3f"
            ),
            "cer": st.column_config.NumberColumn("CER", format="%.3f"),
            "char_accuracy": st.column_config.NumberColumn(
                "Char Acc.", format="%.3f"
            ),
        },
    )

    st.divider()

    st.markdown("#### Outputs")
    c1, c2, c3 = st.columns(3)
    with c1:
        with open(evaluation_config.EVALUATION_CSV, "rb") as handle:
            st.download_button(
                "Download evaluation.csv",
                data=handle.read(),
                file_name="evaluation.csv",
                mime="text/csv",
            )
    with c2:
        with open(evaluation_config.SUMMARY_REPORT, "rb") as handle:
            st.download_button(
                "Download summary_report.json",
                data=handle.read(),
                file_name="summary_report.json",
                mime="application/json",
            )
    with c3:
        st.write(f"Charts saved to:\n`{evaluation_config.CHARTS_DIR}`")

    with st.expander("Raw summary report (JSON)"):
        st.json(result)
    st.stop()

image = None
if uploaded is not None:
    file_bytes = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image is None:
        st.error("Could not decode the uploaded file as an image.")
        st.stop()
    st.sidebar.write(f"Uploaded: **{uploaded.name}**")
elif selected_sample:
    image, _ = load_image(dataset_options[selected_sample])
    st.sidebar.write(f"Sample: **{selected_sample}**")
else:
    st.info(
        "Upload a handwritten image on the left sidebar, or pick a dataset "
        "sample to run the framework."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Quality analysis (shared by both steps)
# ---------------------------------------------------------------------------
with st.spinner("Running image quality analysis..."):
    quality_report = analyze_image(image)
metrics = quality_report["metrics"]

if step == "Step 1 - Quality Analysis":
    st.subheader("Step 1 - Image Quality Analysis")
    st.caption(f"Report saved to `{quality_config.REPORT_PATH}`")

    col_img, col_metrics = st.columns([1, 1], gap="large")

    with col_img:
        st.subheader("Input Image")
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), width="stretch")
        info = quality_report["image"]
        st.caption(
            f"{info['filename']} - {info['width']} x {info['height']} px, "
            f"{info['channels']} channels"
        )

    with col_metrics:
        st.subheader("Quality Metrics")
        labels = {
            "blur_score": "Blur Score",
            "noise_level": "Noise Level",
            "contrast": "Contrast",
            "brightness": "Brightness",
            "skew_angle": "Skew Angle",
        }
        units = {
            "blur_score": "VoL",
            "noise_level": "σ",
            "contrast": "std",
            "brightness": "mean",
            "skew_angle": "deg",
        }

        r1, r2, r3 = st.columns(3)
        r4, r5 = st.columns(2)

        for i, (key, name) in enumerate(labels.items()):
            (r1, r2, r3, r4, r5)[i].metric(
                label=name,
                value=f"{metrics[key]:.2f} {units[key]}",
                delta=quality_report["interpretation"][key],
            )

        st.divider()
        st.markdown("#### Raw report (JSON)")
        st.json(quality_report)

elif step == "Step 2 - Adaptive Preprocessing":  # Step 2
    st.subheader("Step 2 - Adaptive Preprocessing")
    st.caption(
        "Preprocessing operations are applied ONLY when a problem is detected."
    )

    with st.spinner("Running adaptive preprocessing decision engine..."):
        preprocessing_report = run_preprocessing(image, metrics)
    optimized = preprocessing_report["_optimized_image"]

    st.success(f"Report saved to `{preprocessing_config.REPORT_PATH}`")

    # Detected problems
    problems = preprocessing_report["detected_problems"]
    if problems:
        st.markdown("#### Detected Problems")
        st.write(" • ".join(f"**{p}**" for p in problems))
    else:
        st.info(
            "No issues detected. Preprocessing was skipped - the image already "
            "meets quality requirements."
        )

    st.divider()

    # Applied operations
    applied = preprocessing_report["applied_operations"]
    st.markdown("#### Applied Operations")
    if applied:
        for record in applied:
            with st.expander(
                f"✓ {record['operation']} - {record['problem']}",
                expanded=True,
            ):
                st.write(record["reason"])
    else:
        st.write("No preprocessing operations were applied.")

    st.divider()

    # Skipped operations
    skipped = preprocessing_report["skipped_operations"]
    st.markdown("#### Skipped Operations")
    for record in skipped:
        with st.expander(f"✗ {record['operation']} - {record['problem']}"):
            st.write(record["reason"])

    st.divider()

    # Before / after
    st.markdown("#### Final Optimized Image")
    col_before, col_after = st.columns(2, gap="large")
    with col_before:
        st.caption("Before (original)")
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), width="stretch")
    with col_after:
        st.caption("After (optimized)")
        st.image(cv2.cvtColor(optimized, cv2.COLOR_BGR2RGB), width="stretch")

    st.divider()

    with st.expander("Raw preprocessing report (JSON)"):
        raw = dict(preprocessing_report)
        raw.pop("_optimized_image", None)
        st.json(raw)

else:  # Step 3 - OCR
    st.subheader("Step 3 - Intelligent Adaptive OCR")
    st.caption(
        "The OCR engine is selected automatically from the image quality "
        "grade: GOOD/EXCELLENT -> Tesseract, FAIR/POOR -> EasyOCR."
    )

    with st.spinner("Running adaptive OCR (engine selection + execution)..."):
        ocr_report = run_ocr(image, metrics=metrics, optimize=True)
    ocr_image = ocr_report["_ocr_image"]

    st.success(f"Report saved to `{ocr_config.REPORT_PATH}`")

    # Quality grade (drives the engine selection)
    quality = ocr_report["quality"]
    grade_color = (
        "🟢" if quality["grade"] in ("GOOD", "EXCELLENT") else "🟠"
    )
    st.markdown(
        f"#### Image Quality Grade: {grade_color} **{quality['grade']}** "
        f"(score {quality['score']:.1f} / 100)"
    )
    if quality["severe_metrics"]:
        st.warning(
            "Severely degraded metrics: "
            + ", ".join(f"**{name}**" for name in quality["severe_metrics"])
        )

    st.divider()

    # Engine selection
    selection = ocr_report["engine_selection"]
    engine = selection["selected_engine"]
    st.markdown("#### Selected OCR Engine")
    engine_icon = "⚙️" if engine == "tesseract" else "🧠"
    st.markdown(
        f"##### {engine_icon} **{engine.title()}** "
        f"<small>(criteria: {selection['criteria']})</small>",
        unsafe_allow_html=True,
    )
    st.write(selection["reason"])

    st.divider()

    # Preprocessing applied before OCR
    preprocessing_block = ocr_report["preprocessing"]
    st.markdown("#### Preprocessing Before OCR")
    if preprocessing_block["applied"]:
        st.write(" • ".join(f"**{op['operation']}**" for op in preprocessing_block["operations"]))
    else:
        st.write("No preprocessing required - OCR ran on the original image.")

    st.divider()

    # OCR results
    ocr = ocr_report["ocr"]
    st.markdown("#### OCR Results")
    c1, c2, c3 = st.columns(3)
    c1.metric("Processing Time", f"{ocr['processing_time']:.3f} s")
    c2.metric("Word Count", ocr["word_count"])
    c3.metric(
        "Confidence",
        f"{ocr['confidence']} / 100" if engine == "tesseract" else f"{ocr['confidence']} / 1",
        help=(
            "Tesseract confidence is 0-100; EasyOCR confidence is 0-1. "
            "N/A when no words were detected."
        ),
    )

    st.markdown("#### Extracted Text")
    st.code(ocr["text"] or "No text detected.", language=None)
    st.caption("Click the copy icon in the corner of the code block to copy the text.")
    st.download_button(
        "Download Text",
        data=ocr["text"] or "",
        file_name="ocr_text.txt",
        mime="text/plain",
    )

    st.divider()

    # Before / after OCR image
    st.markdown("#### Image Used for OCR")
    col_before, col_after = st.columns(2, gap="large")
    with col_before:
        st.caption("Original")
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), width="stretch")
    with col_after:
        st.caption("Optimized (input to OCR)")
        st.image(cv2.cvtColor(ocr_image, cv2.COLOR_BGR2RGB), width="stretch")

    with st.expander("Raw OCR report (JSON)"):
        raw = dict(ocr_report)
        raw.pop("_ocr_image", None)
        st.json(raw)
