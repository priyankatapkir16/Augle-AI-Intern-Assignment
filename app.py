
import json
import re
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px

from PIL import Image, ImageDraw


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Augle AI | Dataset & Model Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

ANNOTATION_FILE = BASE_DIR / "data" / "annotations.json"
IMAGE_DIR = BASE_DIR / "data" / "images"
METRICS_FILE = BASE_DIR / "training_metrics.txt"
CHECKPOINT_FILE = BASE_DIR / "checkpoints" / "best_detector.pt"
README_FILE = BASE_DIR / "README.md"


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
    .stApp {
        background-color: #F5F7FB;
    }

    [data-testid="stSidebar"] {
        background-color: #14213D;
    }

    [data-testid="stSidebar"] * {
        color: white;
    }

    .main-title {
        font-size: 32px;
        font-weight: 800;
        color: #14213D;
    }

    .subtitle {
        color: #64748B;
        font-size: 15px;
        margin-bottom: 25px;
    }

    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }

    .metric-label {
        color: #64748B;
        font-size: 14px;
    }

    .metric-value {
        color: #14213D;
        font-size: 27px;
        font-weight: 800;
    }

    .section-heading {
        color: #14213D;
        font-size: 22px;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD COCO ANNOTATIONS
# --------------------------------------------------

@st.cache_data
def load_annotations():

    if not ANNOTATION_FILE.exists():
        return None

    try:
        with open(ANNOTATION_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        return None


coco = load_annotations()


# --------------------------------------------------
# LOAD TRAINING METRICS
# --------------------------------------------------

@st.cache_data
def load_training_metrics():

    if not METRICS_FILE.exists():
        return pd.DataFrame()

    content = METRICS_FILE.read_text(
        encoding="utf-8",
        errors="ignore"
    )

    pattern = (
        r"Epoch\s+(\d+)\s*/\s*(\d+).*?"
        r"train_loss\s*=\s*([0-9.]+).*?"
        r"val_loss\s*=\s*([0-9.]+)"
    )

    matches = re.findall(pattern, content, re.IGNORECASE)

    rows = []

    for epoch, total, train, val in matches:
        rows.append({
            "Epoch": int(epoch),
            "Total Epochs": int(total),
            "Training Loss": float(train),
            "Validation Loss": float(val)
        })

    return pd.DataFrame(rows)


metrics_df = load_training_metrics()


# --------------------------------------------------
# PREPARE DATA
# --------------------------------------------------

if coco:

    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    categories = coco.get("categories", [])

    image_map = {
        item["id"]: item for item in images
    }

    category_map = {
        item["id"]: item.get("name", "Unknown")
        for item in categories
    }

else:

    images = []
    annotations = []
    categories = []
    image_map = {}
    category_map = {}


# --------------------------------------------------
# DATAFRAME CREATION
# --------------------------------------------------

def create_annotation_dataframe():

    rows = []

    for ann in annotations:

        image_info = image_map.get(ann.get("image_id"), {})

        bbox = ann.get("bbox", [0, 0, 0, 0])

        if len(bbox) != 4:
            continue

        x, y, width, height = bbox

        rows.append({
            "Annotation ID": ann.get("id"),
            "Image ID": ann.get("image_id"),
            "Image Name": image_info.get("file_name", "Unknown"),
            "Category": category_map.get(
                ann.get("category_id"), "Unknown"
            ),
            "X": x,
            "Y": y,
            "Width": width,
            "Height": height,
            "Bounding Box Area": width * height,
            "COCO Area": ann.get("area", width * height),
            "Confidence": ann.get("score", None)
        })

    return pd.DataFrame(rows)


annotation_df = create_annotation_dataframe()


# --------------------------------------------------
# HELPER: METRIC CARD
# --------------------------------------------------

def metric_card(label, value):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# HELPER: DRAW BOUNDING BOXES
# --------------------------------------------------

def draw_bounding_boxes(image_path, image_info, image_annotations):

    image = Image.open(image_path).convert("RGB")

    draw = ImageDraw.Draw(image)

    original_width = image_info.get("width", image.width)
    original_height = image_info.get("height", image.height)

    scale_x = image.width / original_width
    scale_y = image.height / original_height

    for ann in image_annotations:

        bbox = ann.get("bbox", [])

        if len(bbox) != 4:
            continue

        x, y, width, height = bbox

        x1 = x * scale_x
        y1 = y * scale_y
        x2 = (x + width) * scale_x
        y2 = (y + height) * scale_y

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="#00D4AA",
            width=3
        )

        label = category_map.get(
            ann.get("category_id"), "Object"
        )

        draw.text(
            (x1, max(0, y1 - 18)),
            label,
            fill="#00D4AA"
        )

    return image


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.markdown("# 🤖 AUGLE AI")
st.sidebar.caption("AI/ML Engineering Dashboard")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Dataset Explorer",
        "Annotation Auditor",
        "Training Monitor",
        "Project Health"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Automated Image Annotation & Object Detection")


# --------------------------------------------------
# CHECK DATASET
# --------------------------------------------------

if not coco:

    st.error(
        "Could not load data/annotations.json. "
        "Please check that the file exists."
    )

    st.stop()


# --------------------------------------------------
# PAGE 1: OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.markdown(
        '<div class="main-title">Augle AI Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Automated Image Annotation, Object Detection '
        'and AI-Powered Dataset Auditing'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("### 📊 Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card("Total Images", len(images))

    with col2:
        metric_card("Total Annotations", len(annotations))

    with col3:
        metric_card("Categories", len(categories))

    with col4:
        epoch_count = (
            len(metrics_df) if not metrics_df.empty else 0
        )
        metric_card("Training Epochs", epoch_count)

    st.markdown("---")

    left, right = st.columns(2)

    with left:

        st.markdown("### 🏷️ Category Distribution")

        if categories:

            category_counts = annotation_df[
                "Category"
            ].value_counts().reset_index()

            category_counts.columns = [
                "Category", "Annotations"
            ]

            fig = px.bar(
                category_counts,
                x="Category",
                y="Annotations",
                color="Category",
                title="Annotations by Category"
            )

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.info("No categories available.")

    with right:

        st.markdown("### 🖼️ Dataset Information")

        st.write(
            "**Dataset Description:**",
            coco.get("info", {}).get(
                "description", "Not available"
            )
        )

        st.write("**Number of Images:**", len(images))
        st.write("**Number of Annotations:**", len(annotations))

        st.write(
            "**Categories:**",
            ", ".join(category_map.values())
        )

        if images:

            total_size = sum(
                item.get("width", 0) * item.get("height", 0)
                for item in images
            )

            st.write(
                "**Total Image Pixels:**",
                f"{total_size:,}"
            )

    st.markdown("---")

    st.markdown("### 📌 Recent Annotations")

    if not annotation_df.empty:

        st.dataframe(
            annotation_df.head(10),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No annotation records available.")


# --------------------------------------------------
# PAGE 2: DATASET EXPLORER
# --------------------------------------------------

elif page == "Dataset Explorer":

    st.markdown("## 🖼️ Dataset Explorer")

    st.write(
        "Explore collected images and inspect their "
        "automatically generated bounding boxes."
    )

    if not images:

        st.warning("No images found in the COCO annotation file.")

    else:

        image_options = {
            f'{item["file_name"]} (ID: {item["id"]})': item
            for item in images
        }

        selected_name = st.selectbox(
            "Select an image",
            list(image_options.keys())
        )

        selected_image = image_options[selected_name]

        image_id = selected_image["id"]

        image_path = IMAGE_DIR / selected_image["file_name"]

        selected_annotations = [
            ann for ann in annotations
            if ann.get("image_id") == image_id
        ]

        col1, col2 = st.columns([2, 1])

        with col1:

            if image_path.exists():

                show_boxes = st.checkbox(
                    "Show bounding boxes",
                    value=True
                )

                if show_boxes:

                    display_image = draw_bounding_boxes(
                        image_path,
                        selected_image,
                        selected_annotations
                    )

                else:

                    display_image = Image.open(
                        image_path
                    ).convert("RGB")

                st.image(
                    display_image,
                    caption=selected_image["file_name"],
                    use_container_width=True
                )

            else:

                st.warning(
                    f"Image file not found: {image_path}"
                )

        with col2:

            st.markdown("### Image Details")

            st.write("**Image ID:**", image_id)

            st.write(
                "**Width:**",
                selected_image.get("width", "Unknown")
            )

            st.write(
                "**Height:**",
                selected_image.get("height", "Unknown")
            )

            st.write(
                "**Annotations:**",
                len(selected_annotations)
            )

            st.write(
                "**Source:**",
                selected_image.get("source_url", "Not available")
            )

        st.markdown("---")

        st.markdown("### Annotation Details")

        if selected_annotations:

            selected_df = annotation_df[
                annotation_df["Image ID"] == image_id
            ]

            st.dataframe(
                selected_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info("No annotations available for this image.")


# --------------------------------------------------
# PAGE 3: ANNOTATION AUDITOR
# --------------------------------------------------

elif page == "Annotation Auditor":

    st.markdown("## 🔍 Annotation Auditor")

    st.write(
        "Analyze bounding boxes and identify potentially "
        "suspicious or invalid annotations."
    )

    if annotation_df.empty:

        st.warning("No annotation data available.")

    else:

        threshold = st.slider(
            "Minimum bounding box area threshold (pixels²)",
            min_value=0,
            max_value=1000,
            value=32,
            step=1
        )

        audit_df = annotation_df.copy()

        audit_df["Small Box"] = (
            audit_df["Bounding Box Area"] < threshold
        )

        audit_df["Invalid Dimensions"] = (
            (audit_df["Width"] <= 0) |
            (audit_df["Height"] <= 0)
        )

        audit_df["Outside Image"] = audit_df.apply(
            lambda row: (
                row["X"] < 0 or
                row["Y"] < 0 or
                row["X"] + row["Width"] >
                image_map.get(row["Image ID"], {}).get("width", 0) or
                row["Y"] + row["Height"] >
                image_map.get(row["Image ID"], {}).get("height", 0)
            ),
            axis=1
        )

        small_count = int(audit_df["Small Box"].sum())

        invalid_count = int(
            audit_df["Invalid Dimensions"].sum()
        )

        outside_count = int(
            audit_df["Outside Image"].sum()
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            metric_card("Small Boxes", small_count)

        with col2:
            metric_card("Invalid Dimensions", invalid_count)

        with col3:
            metric_card("Outside Image Bounds", outside_count)

        st.markdown("---")

        st.markdown("### Bounding Box Area Distribution")

        fig = px.histogram(
            audit_df,
            x="Bounding Box Area",
            nbins=30,
            title="Distribution of Bounding Box Areas"
        )

        fig.add_vline(
            x=threshold,
            line_dash="dash",
            annotation_text="Selected Threshold"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Suspicious Annotations")

        suspicious_df = audit_df[
            audit_df["Small Box"] |
            audit_df["Invalid Dimensions"] |
            audit_df["Outside Image"]
        ]

        if suspicious_df.empty:

            st.success(
                "No annotations were flagged using the "
                "selected audit rules."
            )

        else:

            st.warning(
                f"{len(suspicious_df)} annotation(s) flagged."
            )

            st.dataframe(
                suspicious_df,
                use_container_width=True,
                hide_index=True
            )

        csv = audit_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Audit Report (CSV)",
            data=csv,
            file_name="annotation_audit_report.csv",
            mime="text/csv"
        )

        st.caption(
            "Note: A flagged bounding box is a candidate for "
            "manual review, not proof that the annotation is incorrect."
        )


# --------------------------------------------------
# PAGE 4: TRAINING MONITOR
# --------------------------------------------------

elif page == "Training Monitor":

    st.markdown("## 📈 Model Training Monitor")

    st.write(
        "Monitor training and validation loss recorded "
        "during model training."
    )

    if metrics_df.empty:

        st.warning(
            "No training metrics found. Add your actual "
            "epoch logs to training_metrics.txt."
        )

        st.code(
            "Epoch 1/3 train_loss=1.8942 val_loss=1.5050\n"
            "Epoch 2/3 train_loss=1.7889 val_loss=1.5818\n"
            "Epoch 3/3 train_loss=1.7749 val_loss=1.5173",
            language="text"
        )

    else:

        col1, col2, col3 = st.columns(3)

        with col1:

            metric_card(
                "Completed Epochs",
                len(metrics_df)
            )

        with col2:

            metric_card(
                "Latest Training Loss",
                f'{metrics_df.iloc[-1]["Training Loss"]:.4f}'
            )

        with col3:

            metric_card(
                "Latest Validation Loss",
                f'{metrics_df.iloc[-1]["Validation Loss"]:.4f}'
            )

        st.markdown("---")

        st.markdown("### Training and Validation Loss")

        chart_df = metrics_df.melt(
            id_vars=["Epoch"],
            value_vars=[
                "Training Loss",
                "Validation Loss"
            ],
            var_name="Metric",
            value_name="Loss"
        )

        fig = px.line(
            chart_df,
            x="Epoch",
            y="Loss",
            color="Metric",
            markers=True,
            title="Model Loss Across Epochs"
        )

        fig.update_layout(
            xaxis_title="Epoch",
            yaxis_title="Loss"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Training History")

        st.dataframe(
            metrics_df,
            use_container_width=True,
            hide_index=True
        )

    st.markdown("---")

    st.markdown("### Model Checkpoint")

    if CHECKPOINT_FILE.exists():

        size_mb = CHECKPOINT_FILE.stat().st_size / (
            1024 * 1024
        )

        st.success("Model checkpoint found.")

        st.write("**File:** best_detector.pt")

        st.write("**Size:**", f"{size_mb:.2f} MB")

    else:

        st.warning("Model checkpoint not found.")


# --------------------------------------------------
# PAGE 5: PROJECT HEALTH
# --------------------------------------------------

elif page == "Project Health":

    st.markdown("## 🛠️ Project Health")

    st.write(
        "Check the availability of important project files "
        "and resources."
    )

    project_files = {
        "COCO Annotations": ANNOTATION_FILE,
        "Dataset Images Folder": IMAGE_DIR,
        "Training Metrics": METRICS_FILE,
        "Model Checkpoint": CHECKPOINT_FILE,
        "README": README_FILE,
        "Training Script": BASE_DIR / "train.py",
        "Dataset Script": BASE_DIR / "dataset.py",
        "Annotation Script": BASE_DIR / "collect_and_annotate.py",
        "LLM Auditor": BASE_DIR / "llm_auditor.py",
        "Requirements": BASE_DIR / "requirements.txt"
    }

    status_rows = []

    for name, path in project_files.items():

        exists = path.exists()

        if exists:
            status = "Available"
        else:
            status = "Missing"

        status_rows.append({
            "Project Component": name,
            "Status": status,
            "Path": str(path.relative_to(BASE_DIR))
        })

    status_df = pd.DataFrame(status_rows)

    available_count = sum(
        row["Status"] == "Available"
        for row in status_rows
    )

    col1, col2 = st.columns(2)

    with col1:
        metric_card(
            "Available Components",
            f"{available_count}/{len(status_rows)}"
        )

    with col2:
        metric_card(
            "Missing Components",
            len(status_rows) - available_count
        )

    st.markdown("---")

    st.markdown("### Component Status")

    st.dataframe(
        status_df,
        use_container_width=True,
        hide_index=True
    )

    if available_count == len(status_rows):

        st.success("All checked project components are available.")

    else:

        st.warning(
            "Some project components are missing. "
            "Check the paths shown in the table."
        )

    st.markdown("---")

    st.markdown("### Dataset Metadata")

    st.json(coco.get("info", {}))


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#64748B;">
        <b>AUGLE AI</b> | AI/ML Engineering Assignment<br>
        Automated Image Annotation • Object Detection • Dataset Auditing
    </div>
    """,
    unsafe_allow_html=True
)
