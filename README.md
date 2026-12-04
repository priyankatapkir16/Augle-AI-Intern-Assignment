# Automated Curation, Vision Training & LLM Data Auditing

An end-to-end AI/ML engineering project that collects and annotates images, trains a custom CNN-based object detection model, and audits dataset annotations using semantic retrieval and Python analysis tools.

## Project Overview

This project is divided into three phases:

- **Phase 1 – Data Collection and Annotation:** Collect images using the Wikimedia Commons API, detect objects using Grounding DINO, and generate COCO-format bounding-box annotations.
- **Phase 2 – Vision Model Training:** Build a PyTorch dataset pipeline, train a custom CNN backbone with a Faster R-CNN detection framework, and monitor training using TensorBoard.
- **Phase 3 – LLM Data Auditing:** Embed annotation records, retrieve relevant evidence using FAISS, and use Python tools to inspect suspicious bounding boxes and class distribution.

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

## Project Structure

```text
Augle_AI_Assessment_Complete_Implementation/
│
├── collect_and_annotate.py
├── dataset.py
├── train.py
├── llm_auditor.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── images/
│   └── annotations.json
│
├── checkpoints/
│   └── best_detector.pt
│
└── runs/
    └── robot_arm_detection/
        └── TensorBoard event files
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_PRIVATE_GITHUB_REPOSITORY_URL
cd Augle_AI_Assessment_Complete_Implementation
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install the Playwright browser:

```powershell
python -m playwright install chromium
```

## Execution Instructions

### Phase 1: Image Collection and Annotation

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

An OpenAI API key can be configured for the optional live LLM integration. Without an API key, the project runs its retrieval-and-tool demonstration without live LLM function calling.

## Results

| Component | Result |
|---|---|
| Successfully downloaded images | 150 |
| Bounding-box annotations | 463 |
| Annotation format | COCO JSON |
| Training epochs executed | 3 |
| Model checkpoint | Generated |
| TensorBoard logs | Generated |
| FAISS vector index | Built during audit execution |
| Audit scenarios | 2 demonstrated |

## Current Implementation Scope and Limitations

- Grounding DINO generates bounding-box annotations; segmentation masks are not generated in the current implementation.
- The detector uses a custom CNN backbone with the Torchvision Faster R-CNN detection framework. The detection head is not implemented entirely from scratch.
- The current annotation dataset contains one category. Therefore, cross-category class imbalance cannot be meaningfully evaluated.
- The suspicious-box audit uses a configurable area threshold. A zero count below a particular threshold does not establish that all annotations are correct.
- The three-epoch training run is an initial demonstration, not a complete model-performance benchmark.
- Live OpenAI function calling requires a configured API key. The no-key fallback demonstrates retrieval and deterministic Python tool execution.

## Future Improvements

- Add segmentation masks using a segmentation model.
- Improve image filtering and manually review annotation quality.
- Expand the dataset to multiple object categories.
- Train for more epochs and evaluate using detection metrics such as mAP and IoU.
- Add more robust annotation-quality checks.
- Enable and demonstrate live LLM function calling with an API key.

## Conclusion

This project demonstrates an end-to-end AI/ML workflow involving image collection, object annotation, custom CNN-based model training, experiment monitoring, semantic retrieval, and annotation auditing tools.

It combines computer vision, deep learning, data engineering, and retrieval-based auditing in one Python project.

