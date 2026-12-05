# Automated Curation, Vision Training & LLM Data Auditing

An end-to-end AI/ML engineering project that collects and annotates images, trains a custom CNN-based object detection model, audits dataset annotations using semantic retrieval and Python analysis tools, and provides an interactive Streamlit dashboard for visualizing project results.

---

## Project Overview

This project is divided into three main phases, with an additional interactive dashboard for project visualization.

- **Phase 1 – Data Collection and Annotation:** Collect images using the Wikimedia Commons API, detect objects using Grounding DINO, and generate COCO-format bounding-box annotations.
- **Phase 2 – Vision Model Training:** Build a PyTorch dataset pipeline, train a custom CNN backbone with a Faster R-CNN detection framework, and monitor training using TensorBoard.
- **Phase 3 – LLM Data Auditing:** Embed annotation records, retrieve relevant evidence using FAISS, and use Python tools to inspect suspicious bounding boxes and class distribution.
- **Interactive Dashboard:** Use Streamlit to explore dataset statistics, visualize bounding boxes, audit annotations, monitor training results, and check project components.

## Technologies Used

- Python
- PyTorch and Torchvision
- OpenCV
- Grounding DINO
- Hugging Face Transformers
- Playwright
- Sentence Transformers
- FAISS
- TensorBoard
- OpenAI Python SDK (optional API integration)
- Streamlit
- Plotly
- Pandas
- Pillow (PIL)

---

## Project Structure

```text
Augle_AI_Assessment_Complete_Implementation/
│
├── app.py
├── collect_and_annotate.py
├── dataset.py
├── train.py
├── llm_auditor.py
├── requirements.txt
├── README.md
├── training_metrics.txt
│
├── data/
│   ├── images/
│   └── annotations.json
│
├── checkpoints/
│   └── best_detector.pt
│
├── runs/
│   └── robot_arm_detection/
│       └── TensorBoard event files
│
└── docs/
    └── images/
        ├── dashboard-overview.png
        ├── dataset-explorer.png
        ├── annotation-auditor.png
        └── training-monitor.png
```

*Note: Dataset images, virtual environment files, training logs, and model checkpoints may be excluded from GitHub through `.gitignore`.*

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_PRIVATE_GITHUB_REPOSITORY_URL
cd Augle_AI_Assessment_Complete_Implementation
```

### 2. Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install the Playwright browser:

```powershell
python -m playwright install chromium
```

---

## Execution Instructions

### Phase 1: Image Collection and Annotation

Run:

```powershell
python collect_and_annotate.py --max-images 150 --threshold 0.25
```

This phase:

- Searches and collects image candidates.
- Downloads 150 images successfully.
- Uses Grounding DINO for object detection.
- Generates bounding-box annotations.
- Saves annotations in COCO JSON format.
- Validates the generated annotation file.

**Generated output:**

- `data/images/`
- `data/annotations.json`

### Phase 2: Model Training

Run:

```powershell
python train.py --epochs 3 --batch-size 2 --image-size 512
```

The training pipeline includes:

- A custom CNN backbone.
- A Faster R-CNN detection framework.
- A custom PyTorch Dataset and DataLoader.
- Image preprocessing and augmentation.
- Bounding-box coordinate transformations.
- AdamW optimizer.
- ReduceLROnPlateau learning-rate scheduling.
- Early stopping.
- TensorBoard logging and model checkpoint saving.

**Training results from the executed run:**

| Epoch | Training Loss | Validation Loss |
|---|---:|---:|
| 1 | 1.8942 | 1.5050 |
| 2 | 1.7889 | 1.5818 |
| 3 | 1.7749 | 1.5173 |

Training loss decreased over the three epochs. Validation loss fluctuated, so further training and evaluation are needed before drawing conclusions about generalization.

**Generated output:**

- `checkpoints/best_detector.pt`
- `runs/robot_arm_detection/`

### TensorBoard Visualization

Run:

```powershell
tensorboard --logdir runs
```

Open the displayed local TensorBoard address in your browser to view training metrics.

### Phase 3: LLM-Based Data Auditing

Run:

```powershell
python llm_auditor.py
```

This phase:

- Reads COCO annotations and available training metrics.
- Generates sentence embeddings.
- Builds a FAISS vector index.
- Retrieves relevant annotation evidence.
- Provides Python tools for suspicious bounding-box analysis.
- Checks annotation class distribution.

**Demonstrated audit scenarios:**

1. Identify suspiciously small bounding boxes and inspect their areas.
2. Analyze annotation class distribution and check for imbalance.

The executed fallback demonstration successfully ran both scenarios and retrieved relevant evidence.

An OpenAI API key can be configured for optional live LLM integration. Without an API key, the project runs its retrieval-and-tool demonstration without live LLM function calling.

---

# Interactive Streamlit Dashboard

An interactive dashboard has been developed using Streamlit to provide a visual interface for exploring the dataset, inspecting annotations, monitoring training results, and checking project resources.

The dashboard reads the existing project outputs and presents them through an easy-to-use web interface.

## Dashboard Features

### 1. Project Overview

Displays important project statistics:

- Total collected images.
- Total bounding-box annotations.
- Number of object categories.
- Number of recorded training epochs.
- Category distribution.
- Recent annotation records.

![Dashboard Overview](docs/images/dashboard-overview.png)

### 2. Dataset Explorer

Allows users to:

- Select an image from the COCO dataset.
- View image dimensions and image details.
- Display automatically generated bounding boxes.
- Enable or disable bounding-box visualization.
- Inspect annotations associated with an individual image.
- View the image source URL.

![Dataset Explorer](docs/images/dataset-explorer.png)

### 3. Annotation Auditor

Provides interactive checks for annotation quality:

- Identify bounding boxes below a configurable area threshold.
- Detect invalid bounding-box dimensions.
- Detect bounding boxes extending outside image boundaries.
- Visualize bounding-box area distribution.
- Display potentially suspicious annotations.
- Download the annotation audit report as a CSV file.

Flagged annotations are candidates for manual review and are not automatically classified as incorrect.

![Annotation Auditor](docs/images/annotation-auditor.png)

### 4. Training Monitor

Displays the recorded training and validation losses across epochs.

Features include:

- Completed epoch count.
- Latest training loss.
- Latest validation loss.
- Interactive training and validation loss graph.
- Training history table.
- Model checkpoint availability and file size.

![Training Monitor](docs/images/training-monitor.png)

### 5. Project Health

Checks the availability of important project components:

- COCO annotation file.
- Dataset images folder.
- Training metrics file.
- Model checkpoint.
- README file.
- Training script.
- Dataset script.
- Image collection and annotation script.
- LLM auditing script.
- Requirements file.

The dashboard also displays dataset metadata.

## Running the Streamlit Dashboard

### Install Dashboard Dependencies

Activate the project's virtual environment:

```powershell
.venv\Scripts\Activate.ps1
```

Install the dashboard libraries:

```powershell
pip install streamlit plotly pandas
```

### Launch the Dashboard

From the project root directory, run:

```powershell
streamlit run app.py
```

The dashboard will open in your browser.

Local dashboard address:

```text
http://localhost:8501
```

### Dashboard Technologies

| Technology | Purpose |
|---|---|
| Streamlit | Interactive web dashboard |
| Plotly | Interactive charts and graphs |
| Pandas | Dataset and metrics processing |
| Pillow (PIL) | Image loading and bounding-box visualization |
| Python | Dashboard logic and data analysis |

**Note:** The dashboard reads existing annotations, images, training metrics, and model checkpoint information. It does not automatically retrain the model or modify the original annotation dataset.

---

## Results

| Component | Result |
|---|---|
| Successfully downloaded images | 150 |
| Bounding-box annotations | 463 |
| Annotation format | COCO JSON |
| Object categories | 1 |
| Training epochs executed | 3 |
| Model checkpoint | Generated |
| TensorBoard logs | Generated |
| FAISS vector index | Built during audit execution |
| Audit scenarios | 2 demonstrated |
| Interactive dashboard | Implemented using Streamlit |
| Dashboard pages | 5 |

---

## Current Implementation Scope and Limitations

- Grounding DINO generates bounding-box annotations; segmentation masks are not generated in the current implementation.
- The detector uses a custom CNN backbone with the Torchvision Faster R-CNN detection framework. The detection head is not implemented entirely from scratch.
- The current annotation dataset contains one category. Therefore, cross-category class imbalance cannot be meaningfully evaluated.
- The suspicious-box audit uses a configurable area threshold. A zero count below a particular threshold does not establish that all annotations are correct.
- The three-epoch training run is an initial demonstration, not a complete model-performance benchmark.
- Live OpenAI function calling requires a configured API key. The no-key fallback demonstrates retrieval and deterministic Python tool execution.
- The Streamlit dashboard depends on the availability of the corresponding local dataset and project output files.

---

## Future Improvements

- Add segmentation masks using a segmentation model.
- Improve image filtering and manually review annotation quality.
- Expand the dataset to multiple object categories.
- Train for more epochs and evaluate using detection metrics such as mAP and IoU.
- Add more robust annotation-quality checks.
- Enable and demonstrate live LLM function calling with an API key.
- Extend the dashboard with additional model evaluation metrics and visualizations.

---

## Conclusion

This project demonstrates an end-to-end AI/ML workflow involving image collection, object annotation, custom CNN-based model training, experiment monitoring, semantic retrieval, and annotation auditing tools.

The addition of the Streamlit dashboard makes the project outputs easier to explore and understand through interactive visualizations.

It combines computer vision, deep learning, data engineering, retrieval-based auditing, and dashboard development in one Python project.

---

## GitHub Repository

**Project Repository:** [Augle AI Intern Assignment](https://github.com/priyankatapkir16/Augle-AI-Intern-Assignment)

