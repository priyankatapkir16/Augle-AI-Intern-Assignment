
"""Phase 1: Wikimedia API image collection, Grounding DINO detection, COCO export."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from io import BytesIO
from pathlib import Path

import requests
import torch
from PIL import Image
from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection,
)

# ---------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "data" / "images"
OUT_JSON = ROOT / "data" / "annotations.json"

SEARCH_TERM = "industrial robotic arm"
MODEL_ID = "IDEA-Research/grounding-dino-tiny"

# Replace the contact placeholder with a real contact address
# if you have one, and follow Wikimedia's API usage policy.
USER_AGENT = (
    "AugleAIInternAssessment/1.0 "
    "(educational image collection; contact: student@example.com)"
)

API_URL = "https://commons.wikimedia.org/w/api.php"

SEARCH_TERMS = [
    "industrial robotic arm",
    "robotic arm",
    "robot arm",
    "industrial robot manipulator",
]


# ---------------------------------------------------------
# PHASE 1A: COLLECT IMAGE CANDIDATES USING WIKIMEDIA API
# ---------------------------------------------------------

def scrape_image_candidates(target: int) -> list[dict]:
    """Collect image URLs and source metadata from Wikimedia Commons."""

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    candidates = []
    seen_urls = set()

    print("\nConnecting to Wikimedia Commons API...")

    for search_term in SEARCH_TERMS:

        if len(candidates) >= target * 4:
            break

        print(f"\nSearching: {search_term}")

        continue_params = {}
        pages_checked = 0

        while len(candidates) < target * 4 and pages_checked < 20:

            params = {
                "action": "query",
                "generator": "search",
                "gsrsearch": search_term,
                "gsrnamespace": 6,
                "gsrlimit": 50,
                "prop": "imageinfo",
                "iiprop": "url|size|mime",
                "iiurlwidth": 1200,
                "format": "json",
                **continue_params,
            }

            try:
                response = session.get(
                    API_URL,
                    params=params,
                    timeout=40,
                )
                response.raise_for_status()
                data = response.json()

            except requests.RequestException as exc:
                print(f"Wikimedia request failed: {exc}")
                break

            pages = data.get("query", {}).get("pages", {})

            for page_data in pages.values():

                image_info = page_data.get("imageinfo", [])

                if not image_info:
                    continue

                info = image_info[0]

                mime = info.get("mime", "")

                # Ignore videos and non-image files.
                if not mime.startswith("image/"):
                    continue

                original_width = info.get("width", 0)
                original_height = info.get("height", 0)

                if original_width < 512 or original_height < 512:
                    continue

                image_url = info.get("thumburl") or info.get("url")

                if not image_url:
                    continue

                if image_url in seen_urls:
                    continue

                seen_urls.add(image_url)

                candidates.append({
                    "image_url": image_url,
                    "source_url": info.get("descriptionurl", ""),
                    "alt": page_data.get("title", "Robotic arm"),
                })

                print(
                    f"Candidates found: {len(candidates)}"
                )

                if len(candidates) >= target * 4:
                    break

            pages_checked += 1

            if "continue" not in data:
                break

            continue_params = data["continue"]

            time.sleep(0.5)

    print(
        f"\nTotal unique image candidates: {len(candidates)}"
    )

    return candidates


# ---------------------------------------------------------
# PHASE 1B: DOWNLOAD AND VALIDATE IMAGES
# ---------------------------------------------------------

def download_candidates(
    candidates: list[dict],
    target: int,
) -> list[dict]:

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    hashes = set()

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    print("\nStarting image downloads...")

    for item in candidates:

        if len(records) >= target:
            break

        try:
            response = session.get(
                item["image_url"],
                timeout=40,
            )
            response.raise_for_status()

            raw = response.content

            digest = hashlib.sha256(raw).hexdigest()

            if digest in hashes:
                continue

            image = Image.open(BytesIO(raw)).convert("RGB")

            if image.width < 512 or image.height < 512:
                print("Skipped: image resolution too small")
                continue

            hashes.add(digest)

            name = f"robot_arm_{len(records) + 1:04d}.jpg"

            image_path = IMAGE_DIR / name

            image.save(
                image_path,
                format="JPEG",
                quality=94,
            )

            records.append({
                "file_name": name,
                "width": image.width,
                "height": image.height,
                "source_url": item["source_url"],
                "image_url": item["image_url"],
                "alt": item["alt"],
            })

            print(
                f"Downloaded {len(records)}/{target}: "
                f"{name} ({image.width}x{image.height})"
            )

            time.sleep(0.3)

        except Exception as exc:
            print(f"Skipped candidate: {exc}")

    print(
        f"\nSuccessfully downloaded {len(records)} images."
    )

    return records


# ---------------------------------------------------------
# PHASE 1C: LOAD GROUNDING DINO
# ---------------------------------------------------------

def load_detector():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\nLoading Grounding DINO on: {device}")

    processor = AutoProcessor.from_pretrained(MODEL_ID)

    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL_ID
    ).to(device)

    model.eval()

    return processor, model, device


# ---------------------------------------------------------
# PHASE 1D: GENERATE COCO ANNOTATIONS
# ---------------------------------------------------------

@torch.inference_mode()
def create_coco(
    records: list[dict],
    threshold: float,
) -> dict:

    if not records:
        raise RuntimeError(
            "No downloaded images available for annotation."
        )

    processor, model, device = load_detector()

    images = []
    annotations = []

    annotation_id = 1

    prompt = "industrial robotic arm. robot arm."

    for image_id, rec in enumerate(records, start=1):

        image_path = IMAGE_DIR / rec["file_name"]

        image = Image.open(image_path).convert("RGB")

        inputs = processor(
            images=image,
            text=prompt,
            return_tensors="pt",
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        outputs = model(**inputs)

        # Grounding DINO expects image dimensions as (height, width).
        target_sizes = [(image.height, image.width)]

        result = processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            box_threshold=threshold,
            text_threshold=threshold,
            target_sizes=target_sizes,
        )[0]

        images.append({
            "id": image_id,
            "file_name": rec["file_name"],
            "width": image.width,
            "height": image.height,
            "source_url": rec.get("source_url", ""),
        })

        boxes = result["boxes"]
        scores = result["scores"]
        labels = result["labels"]

        for box, score, label in zip(boxes, scores, labels):

            x1, y1, x2, y2 = [
                float(value)
                for value in box.tolist()
            ]

            # Clip bounding boxes to image boundaries.
            x1 = max(0.0, min(x1, float(image.width)))
            y1 = max(0.0, min(y1, float(image.height)))

            x2 = max(0.0, min(x2, float(image.width)))
            y2 = max(0.0, min(y2, float(image.height)))

            width = x2 - x1
            height = y2 - y1

            if width <= 1 or height <= 1:
                continue

            annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [
                    round(x1, 2),
                    round(y1, 2),
                    round(width, 2),
                    round(height, 2),
                ],
                "area": round(width * height, 2),
                "iscrowd": 0,
                "score": round(float(score), 5),
                "label": str(label),
            })

            annotation_id += 1

        print(
            f"Annotated image {image_id}/{len(records)} "
            f"| Boxes: {len(annotations)}"
        )

    coco = {
        "info": {
            "description": (
                "Industrial robotic arms annotated "
                "using Grounding DINO"
            ),
            "version": "1.0",
            "year": 2026,
        },
        "licenses": [
            {
                "id": 1,
                "name": (
                    "See individual Wikimedia Commons "
                    "source pages for license information"
                ),
            }
        ],
        "images": images,
        "annotations": annotations,
        "categories": [
            {
                "id": 1,
                "name": SEARCH_TERM,
                "supercategory": "industrial equipment",
            }
        ],
    }

    return coco


# ---------------------------------------------------------
# PHASE 1E: VALIDATE COCO JSON
# ---------------------------------------------------------

def validate_coco(
    coco: dict,
    minimum_images: int = 1,
) -> None:

    assert {
        "images",
        "annotations",
        "categories",
    }.issubset(coco.keys())

    assert len(coco["images"]) >= minimum_images, (
        f"Expected at least {minimum_images} images"
    )

    image_map = {
        image["id"]: image
        for image in coco["images"]
    }

    assert len(image_map) == len(coco["images"]), (
        "Duplicate image IDs"
    )

    annotation_ids = set()

    for annotation in coco["annotations"]:

        assert annotation["id"] not in annotation_ids, (
            "Duplicate annotation ID"
        )

        annotation_ids.add(annotation["id"])

        assert annotation["image_id"] in image_map, (
            "Annotation references missing image"
        )

        x, y, width, height = annotation["bbox"]

        image = image_map[annotation["image_id"]]

        assert width > 0 and height > 0
        assert x >= 0 and y >= 0

        assert x + width <= image["width"] + 1
        assert y + height <= image["height"] + 1

        expected_area = width * height

        assert abs(
            annotation["area"] - expected_area
        ) < max(1.0, 0.01 * expected_area)

    print("\nCOCO validation successful!")
    print(f"Images: {len(coco['images'])}")
    print(f"Annotations: {len(coco['annotations'])}")
    print(f"Categories: {len(coco['categories'])}")


# ---------------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Augle AI image collection and annotation"
    )

    parser.add_argument(
        "--max-images",
        type=int,
        default=150,
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.25,
    )

    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow fewer images for testing only.",
    )

    args = parser.parse_args()

    if args.max_images < 150:
        print(
            "\nWARNING: Assignment requires at least "
            "150 images. This is a smaller test run."
        )

    # Step 1: Collect candidates.
    candidates = scrape_image_candidates(
        args.max_images
    )

    if not candidates:
        raise RuntimeError(
            "Wikimedia returned zero suitable image candidates."
        )

    # Step 2: Download images.
    records = download_candidates(
        candidates,
        args.max_images,
    )

    if not records:
        raise RuntimeError(
            "No valid images were downloaded."
        )

    if (
        len(records) < args.max_images
        and not args.allow_partial
    ):
        raise RuntimeError(
            f"Only {len(records)} images downloaded; "
            f"target was {args.max_images}. "
            "Run with --allow-partial only for testing."
        )

    # Step 3: Generate annotations.
    coco = create_coco(
        records,
        args.threshold,
    )

    # Step 4: Validate COCO.
    minimum = (
        1 if args.allow_partial else args.max_images
    )

    validate_coco(
        coco,
        minimum_images=minimum,
    )

    # Step 5: Save JSON.
    OUT_JSON.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUT_JSON.write_text(
        json.dumps(coco, indent=2),
        encoding="utf-8",
    )

    print("\n======================================")
    print("PHASE 1 COMPLETED")
    print("======================================")
    print(f"Images folder: {IMAGE_DIR}")
    print(f"COCO JSON: {OUT_JSON}")
    print(f"Total images: {len(records)}")
    print(f"Total annotations: {len(coco['annotations'])}")


if __name__ == "__main__":
    main()
