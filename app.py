
import streamlit as st
import pandas as pd
import plotly.express as px

from pathlib import Path
from PIL import Image

from utils.cnn_predict import (
    load_cnn_model,
    predict_cnn_image
)

from utils.yolo_predict import (
    load_yolo_model,
    predict_yolo_image
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Aerial Vision AI",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)
# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

CNN_DATA_DIR = BASE_DIR / "data"
YOLO_DATA_DIR = BASE_DIR / "yolo_dataset"

CNN_MODEL_PATH = BASE_DIR / "aerial_cnn_best.pth"

YOLO_MODEL_PATH = (
    BASE_DIR / "runs" / "detect" /
    "bird_drone_yolov8n" / "weights" / "best.pt"
)


# ============================================================
# MODEL LOADERS
# ============================================================

@st.cache_resource
def get_cnn_model():
    return load_cnn_model()


@st.cache_resource
def get_yolo_model():
    return load_yolo_model()


# ============================================================
# CUSTOM DARK THEME
# ============================================================

st.markdown("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
);

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #0b1120;
    color: #e2e8f0;
}

[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #263244;
}

[data-testid="stSidebar"] h1 {
    color: #f8fafc;
    font-size: 25px;
    font-weight: 800;
}

[data-testid="stSidebar"] p {
    color: #94a3b8;
}

h1, h2, h3 {
    color: #f8fafc !important;
    font-weight: 700 !important;
}

p, label, span {
    color: #cbd5e1;
}

[data-testid="stMetric"] {
    background-color: #151f32;
    border: 1px solid #263449;
    padding: 20px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
}

[data-testid="stMetricValue"] {
    color: #60a5fa !important;
}

.stButton > button {
    background-color: #2563eb;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 10px 22px;
    font-weight: 600;
    width: 100%;
}

.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
    border: none;
}

[data-testid="stFileUploader"] {
    background-color: #151f32;
    border: 1px dashed #475569;
    border-radius: 10px;
    padding: 15px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #263449;
    border-radius: 10px;
}

hr {
    border-color: #263449;
}

section[data-testid="stVerticalBlock"] {
    gap: 1rem;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def count_images(folder):
    """Count supported image files inside a folder."""

    if not folder.exists():
        return 0

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    return sum(
        1 for file in folder.rglob("*")
        if file.is_file() and file.suffix.lower() in extensions
    )


def count_label_files(folder):
    """Count YOLO label text files."""

    if not folder.exists():
        return 0

    return len(list(folder.rglob("*.txt")))


def find_class_folder(split_path, class_name):
    """Find a class folder without depending on letter case."""

    if not split_path.exists():
        return None

    for folder in split_path.iterdir():
        if folder.is_dir() and folder.name.lower() == class_name.lower():
            return folder

    return None



def get_cnn_dataset_stats():
    """Get CNN dataset statistics."""

    # Use actual folder counts when the dataset is available
    if CNN_DATA_DIR.exists():

        stats = {}

        for split in ["train", "valid", "test"]:
            split_path = CNN_DATA_DIR / split

            bird_count = count_images(split_path / "bird")
            drone_count = count_images(split_path / "drone")

            stats[split] = {
                "Bird": bird_count,
                "Drone": drone_count,
                "Total": bird_count + drone_count
            }

        return stats

    # Recorded dataset statistics for cloud deployment
    return {
        "train": {
            "Bird": 1414,
            "Drone": 1248,
            "Total": 2662
        },
        "valid": {
            "Bird": 217,
            "Drone": 225,
            "Total": 442
        },
        "test": {
            "Bird": 121,
            "Drone": 94,
            "Total": 215
        }
    }



def get_yolo_dataset_stats():
    """Get image and label counts for YOLO dataset."""

    stats = {}

    for split in ["train", "valid", "test"]:
        split_path = YOLO_DATA_DIR / split

        image_count = count_images(split_path / "images")
        label_count = count_label_files(split_path / "labels")

        stats[split] = {
            "Images": image_count,
            "Labels": label_count
        }

    return stats


def create_dark_chart(fig):
    """Apply consistent dark styling to Plotly charts."""

    fig.update_layout(
        paper_bgcolor="#151f32",
        plot_bgcolor="#151f32",
        font_color="#cbd5e1",
        title_font_color="#f8fafc",
        legend_title_font_color="#cbd5e1",
        margin=dict(l=20, r=20, t=50, b=20)
    )

    fig.update_xaxes(
        gridcolor="#263449",
        zerolinecolor="#263449"
    )

    fig.update_yaxes(
        gridcolor="#263449",
        zerolinecolor="#263449"
    )

    return fig


def show_model_status(name, path):
    """Display whether model weights are available."""

    if path.exists():
        st.success(f"{name}: Model available")
    else:
        st.error(f"{name}: Model weights not found")


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.title("Aerial Vision AI")

    st.caption("Bird and Drone Detection System")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Datasets",
            "CNN Classification",
            "YOLO Detection",
            "Model Evaluation",
            "Model Comparison"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.caption("MODEL STATUS")

    show_model_status("CNN", CNN_MODEL_PATH)
    show_model_status("YOLOv8", YOLO_MODEL_PATH)

    st.divider()

    st.caption("Aerial Vision AI | Deep Learning Project")


# ============================================================
# PAGE 1: DASHBOARD
# ============================================================

if page == "Dashboard":

    st.title("Aerial Vision AI")

    st.write(
        "An AI-powered aerial image analysis system "
        "for bird and drone classification and detection."
    )

    st.divider()

    with st.expander("CNN dataset diagnostics"):
        st.write("Expected dataset path:", str(CNN_DATA_DIR))
        st.write("Dataset folder exists:", CNN_DATA_DIR.exists())

        if CNN_DATA_DIR.exists():
            root_items = list(CNN_DATA_DIR.iterdir())
            st.write(
                "Items inside data/:",
                [item.name for item in root_items]
            )

            for split in ["train", "valid", "test"]:
                split_path = CNN_DATA_DIR / split
                st.write(f"{split} folder exists:", split_path.exists())

                if split_path.exists():
                    st.write(
                        f"{split} contents:",
                        [item.name for item in split_path.iterdir()]
                    )
        else:
            st.warning(
                "The CNN data/ folder is not present in the deployed "
                "repository. The CNN model can still predict using its "
                "saved weights, but dataset image counts will remain zero."
            )

    cnn_stats = get_cnn_dataset_stats()
    yolo_stats = get_yolo_dataset_stats()

    cnn_total = sum(
        split["Total"] for split in cnn_stats.values()
    )

    yolo_total = sum(
        split["Images"] for split in yolo_stats.values()
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("CNN Dataset Images", cnn_total)

    with col2:
        st.metric("YOLO Dataset Images", yolo_total)

    with col3:
        st.metric("CNN Test Accuracy", "77.67%")

    with col4:
        st.metric("YOLO Test mAP50", "80.98%")

    st.divider()

    st.subheader("Project Overview")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### CNN Classification")

        st.write(
            "A custom Convolutional Neural Network that "
            "classifies an uploaded aerial image as either "
            "a bird or a drone."
        )

        st.markdown(
            "**Output:** Predicted class and confidence score."
        )

    with col2:

        st.markdown("### YOLOv8 Object Detection")

        st.write(
            "A fine-tuned YOLOv8 model that identifies and "
            "localizes birds and drones in an image using "
            "bounding boxes."
        )

        st.markdown(
            "**Output:** Object class, confidence and location."
        )

    st.divider()

    st.subheader("CNN Dataset Distribution")

    cnn_chart_data = []

    for split, values in cnn_stats.items():

        for class_name in ["Bird", "Drone"]:

            cnn_chart_data.append({
                "Dataset Split": split.capitalize(),
                "Class": class_name,
                "Images": values[class_name]
            })

    if cnn_chart_data:

        df = pd.DataFrame(cnn_chart_data)

        fig = px.bar(
            df,
            x="Dataset Split",
            y="Images",
            color="Class",
            barmode="group",
            title="CNN Dataset Distribution"
        )

        st.plotly_chart(
            create_dark_chart(fig),
            use_container_width=True
        )


# ============================================================
# PAGE 2: DATASETS
# ============================================================

elif page == "Datasets":

    st.title("Dataset Overview")

    st.write(
        "Explore the datasets used to train and evaluate "
        "the CNN classification and YOLO detection models."
    )

    st.divider()

    st.subheader("CNN Classification Dataset")

    cnn_stats = get_cnn_dataset_stats()

    cnn_df = pd.DataFrame.from_dict(
        cnn_stats,
        orient="index"
    )

    cnn_df.index = [
        split.capitalize() for split in cnn_df.index
    ]

    st.dataframe(
        cnn_df,
        use_container_width=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Training Images",
            cnn_stats["train"]["Total"]
        )

    with col2:
        st.metric(
            "Validation Images",
            cnn_stats["valid"]["Total"]
        )

    with col3:
        st.metric(
            "Testing Images",
            cnn_stats["test"]["Total"]
        )

    st.divider()

    st.subheader("YOLO Object Detection Dataset")

    yolo_stats = get_yolo_dataset_stats()

    yolo_df = pd.DataFrame.from_dict(
        yolo_stats,
        orient="index"
    )

    yolo_df.index = [
        split.capitalize() for split in yolo_df.index
    ]

    st.dataframe(
        yolo_df,
        use_container_width=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Training Images",
            yolo_stats["train"]["Images"]
        )

    with col2:
        st.metric(
            "Validation Images",
            yolo_stats["valid"]["Images"]
        )

    with col3:
        st.metric(
            "Testing Images",
            yolo_stats["test"]["Images"]
        )

    st.divider()

    st.subheader("Dataset Information")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**CNN Dataset**")

        st.write("""
        - Image classification dataset
        - Two classes: Bird and Drone
        - RGB images
        - Image size: 416 × 416
        - Folder-based class labels
        """)

    with col2:

        st.markdown("**YOLO Dataset**")

        st.write("""
        - Object detection dataset
        - Two classes: Bird and Drone
        - YOLO-format bounding-box annotations
        - Image size: 416 × 416
        - Separate image and label folders
        """)


# ============================================================
# PAGE 3: CNN CLASSIFICATION
# ============================================================

elif page == "CNN Classification":

    st.title("CNN Image Classification")

    st.write(
        "Upload an image to classify it as a bird or drone "
        "using the custom-trained CNN model."
    )

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload an aerial image",
        type=["jpg", "jpeg", "png"],
        key="cnn_upload"
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns([1, 1])

        with col1:

            st.subheader("Uploaded Image")

            st.image(
                image,
                use_container_width=True
            )

        with col2:

            st.subheader("Classification")

            if st.button(
                "Classify Image",
                key="cnn_predict"
            ):

                with st.spinner("Classifying image..."):

                    model = get_cnn_model()

                    result = predict_cnn_image(
                        model,
                        image
                    )

                st.session_state["cnn_result"] = result

        if "cnn_result" in st.session_state:

            result = st.session_state["cnn_result"]

            st.divider()

            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Predicted Class",
                    result["predicted_class"]
                )

            with col2:

                st.metric(
                    "Confidence Score",
                    f'{result["confidence"]:.2f}%'
                )

            st.subheader("Class Probabilities")

            probabilities = result["probabilities"]

            st.write(
                f'Bird: {probabilities["Bird"]:.2f}%'
            )

            st.progress(
                probabilities["Bird"] / 100
            )

            st.write(
                f'Drone: {probabilities["Drone"]:.2f}%'
            )

            st.progress(
                probabilities["Drone"] / 100
            )


# ============================================================
# PAGE 4: YOLO DETECTION
# ============================================================

elif page == "YOLO Detection":

    st.title("YOLOv8 Object Detection")

    st.write(
        "Upload an image to detect and localize birds and drones "
        "using the fine-tuned YOLOv8 model."
    )

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload an aerial image",
        type=["jpg", "jpeg", "png"],
        key="yolo_upload"
    )

    confidence_threshold = st.slider(
        "Detection Confidence Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.subheader("Uploaded Image")

        st.image(
            image,
            use_container_width=True
        )

        if st.button(
            "Run Detection",
            key="yolo_predict"
        ):

            with st.spinner("Detecting objects..."):

                model = get_yolo_model()

                result = predict_yolo_image(
                    model,
                    image,
                    confidence=confidence_threshold
                )

                st.session_state["yolo_result"] = result

        if "yolo_result" in st.session_state:

            result = st.session_state["yolo_result"]

            st.divider()

            st.subheader("Detection Results")

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Total Objects",
                    result["total_objects"]
                )

            with col2:

                st.metric(
                    "Birds",
                    result["object_counts"].get("Bird", 0)
                )

            with col3:

                st.metric(
                    "Drones",
                    result["object_counts"].get("drone", 0)
                )

            st.subheader("Detected Image")

            st.image(
                result["annotated_image"],
                use_container_width=True
            )

            if result["detections"]:

                st.subheader("Detection Details")

                detection_df = pd.DataFrame([
                    {
                        "Class": item["class"],
                        "Confidence": (
                            f'{item["confidence"]:.2f}%'
                        ),
                        "Bounding Box": ", ".join(
                            f"{value:.2f}"
                            for value in item["box"]
                        )
                    }
                    for item in result["detections"]
                ])

                st.dataframe(
                    detection_df,
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info(
                    "No objects detected. Try lowering "
                    "the confidence threshold."
                )


# ============================================================
# PAGE 5: MODEL EVALUATION
# ============================================================

elif page == "Model Evaluation":

    st.title("Model Evaluation")

    st.write(
        "Performance metrics of the trained CNN and YOLOv8 "
        "models on their respective test datasets."
    )

    st.divider()

    st.subheader("CNN Classification Results")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Test Accuracy", "77.67%")

    with col2:
        st.metric("Bird Recall", "96.69%")

    with col3:
        st.metric("Drone Recall", "53.19%")

    cnn_report = pd.DataFrame({
        "Class": ["Bird", "Drone"],
        "Precision": [0.73, 0.93],
        "Recall": [0.97, 0.53],
        "F1-Score": [0.83, 0.68],
        "Support": [121, 94]
    })

    st.dataframe(
        cnn_report,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("CNN Confusion Matrix")

    cnn_cm = pd.DataFrame(
        [[117, 4], [44, 50]],
        index=["Actual Bird", "Actual Drone"],
        columns=["Predicted Bird", "Predicted Drone"]
    )

    fig = px.imshow(
        cnn_cm,
        text_auto=True,
        aspect="auto",
        title="CNN Test Confusion Matrix",
        labels={
            "x": "Predicted Class",
            "y": "Actual Class",
            "color": "Images"
        }
    )

    st.plotly_chart(
        create_dark_chart(fig),
        use_container_width=True
    )

    st.divider()

    st.subheader("YOLOv8 Object Detection Results")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Precision", "85.10%")

    with col2:
        st.metric("Recall", "76.20%")

    with col3:
        st.metric("mAP50", "80.98%")

    with col4:
        st.metric("mAP50-95", "51.50%")

    yolo_report = pd.DataFrame({
        "Class": ["Bird", "Drone"],
        "Precision": [0.798, 0.904],
        "Recall": [0.638, 0.885],
        "mAP50": [0.701, 0.918],
        "mAP50-95": [0.426, 0.604]
    })

    st.dataframe(
        yolo_report,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "CNN classification metrics and YOLO object detection "
        "metrics measure different tasks and should not be "
        "interpreted as directly equivalent."
    )


# ============================================================
# PAGE 6: MODEL COMPARISON
# ============================================================

elif page == "Model Comparison":

    st.title("Model Comparison")

    st.write(
        "Compare the performance and capabilities of the "
        "custom CNN classifier and fine-tuned YOLOv8 detector."
    )

    st.divider()

    comparison_data = pd.DataFrame({
        "Metric": [
            "Test Accuracy",
            "Precision",
            "Recall",
            "mAP50",
            "mAP50-95"
        ],
        "CNN": [
            "77.67%",
            "83.00% (Macro Avg.)",
            "75.00% (Macro Avg.)",
            "Not applicable",
            "Not applicable"
        ],
        "YOLOv8": [
            "Not applicable",
            "85.10%",
            "76.20%",
            "80.98%",
            "51.50%"
        ]
    })
    st.dataframe(
        comparison_data,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("CNN Classifier")

        st.markdown("""
        **Architecture:** Custom CNN

        **Task:** Image classification

        **Output:**
        - One predicted class
        - Class probabilities
        - Confidence score

        **Best suited for:** Determining whether an
        uploaded image contains a bird or drone.
        """)

    with col2:

        st.subheader("YOLOv8 Detector")

        st.markdown("""
        **Architecture:** Fine-tuned YOLOv8n

        **Task:** Object detection

        **Output:**
        - Multiple detected objects
        - Bounding boxes
        - Class labels
        - Confidence scores

        **Best suited for:** Locating birds and drones
        within an uploaded image.
        """)

    st.divider()

    st.subheader("Key Difference")

    st.write(
        "The CNN predicts the overall class of an image, "
        "whereas YOLOv8 detects individual objects and "
        "identifies their positions using bounding boxes."
    )

    st.info(
        "CNN accuracy and YOLO mAP50 are different evaluation "
        "metrics. A direct numerical comparison between them "
        "would not be meaningful."
    )
