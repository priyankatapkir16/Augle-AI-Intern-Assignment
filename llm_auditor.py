"""RAG auditor: COCO/metrics ingestion, sentence embeddings, FAISS retrieval and LLM tool calling."""
import os, json, argparse
from pathlib import Path
from collections import Counter
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from openai import OpenAI

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def read_inputs(coco_path, metrics_path):
    coco = json.loads(Path(coco_path).read_text(encoding="utf-8"))
    metrics = Path(metrics_path).read_text(encoding="utf-8") if Path(metrics_path).exists() else ""
    return coco, metrics


def compute_statistics(coco):
    counts = Counter(str(a["category_id"]) for a in coco["annotations"])
    areas = [float(a.get("area", a["bbox"][2]*a["bbox"][3])) for a in coco["annotations"]]
    return {"image_count": len(coco["images"]), "annotation_count": len(coco["annotations"]),
            "category_annotation_counts": dict(counts),
            "mean_box_area_px2": float(np.mean(areas)) if areas else 0.0}


def find_suspicious_boxes(coco, min_area=32.0):
    rows = []
    for ann in coco["annotations"]:
        area = float(ann.get("area", ann["bbox"][2]*ann["bbox"][3]))
        if area < min_area:
            rows.append({"annotation_id": ann["id"], "image_id": ann["image_id"], "area": area})
    return {"threshold_px2": min_area, "count": len(rows), "examples": rows[:50]}


def detect_class_imbalance(coco, ratio_threshold=3.0):
    counts = Counter(str(a["category_id"]) for a in coco["annotations"])
    if not counts:
        return {"counts": {}, "ratio": None, "warning": "No annotations found."}
    ratio = max(counts.values()) / max(1, min(counts.values()))
    return {"counts": dict(counts), "max_min_ratio": ratio,
            "warning": "Potential class imbalance" if ratio >= ratio_threshold else "No severe imbalance by threshold"}


def make_chunks(coco, metrics_text, chunk_size=25):
    chunks = [
        "COCO dataset summary: " + json.dumps(compute_statistics(coco)),
        "COCO categories: " + json.dumps(coco.get("categories", [])),
        "Training metrics log: " + (metrics_text or "No training metrics log found yet.")
    ]
    anns = coco.get("annotations", [])
    for start in range(0, len(anns), chunk_size):
        chunks.append("COCO annotations records: " + json.dumps(anns[start:start+chunk_size]))
    return chunks


class VectorKnowledgeBase:
    def __init__(self, chunks):
        self.chunks = chunks
        self.encoder = SentenceTransformer(EMBED_MODEL)
        vectors = self.encoder.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors.astype("float32"))

    def search(self, query, k=4):
        vector = self.encoder.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        scores, ids = self.index.search(vector.astype("float32"), min(k, len(self.chunks)))
        return [{"score": float(score), "text": self.chunks[idx]}
                for score, idx in zip(scores[0], ids[0]) if idx >= 0]


def tool_dispatch(name, arguments, coco):
    if name == "find_suspicious_boxes":
        return find_suspicious_boxes(coco, float(arguments.get("min_area", 32)))
    if name == "detect_class_imbalance":
        return detect_class_imbalance(coco, float(arguments.get("ratio_threshold", 3)))
    if name == "compute_statistics":
        return compute_statistics(coco)
    raise ValueError(f"Unknown tool: {name}")


TOOLS = [
    {"type": "function", "function": {
        "name": "find_suspicious_boxes",
        "description": "Find very small bounding boxes in the COCO annotations.",
        "parameters": {"type": "object", "properties": {
            "min_area": {"type": "number", "description": "Area threshold in pixels squared"}
        }, "required": []}
    }},
    {"type": "function", "function": {
        "name": "detect_class_imbalance",
        "description": "Compute category annotation counts and max/min imbalance ratio.",
        "parameters": {"type": "object", "properties": {
            "ratio_threshold": {"type": "number"}
        }, "required": []}
    }},
    {"type": "function", "function": {
        "name": "compute_statistics",
        "description": "Compute total images, annotations and mean bounding-box area.",
        "parameters": {"type": "object", "properties": {}, "required": []}
    }}
]


def ask_auditor(question, coco, kb, model_name="gpt-4o-mini"):
    evidence = kb.search(question)
    if not os.getenv("OPENAI_API_KEY"):
        return {
            "mode": "retrieval-and-tool-demo (OPENAI_API_KEY not configured)",
            "retrieved_evidence": evidence,
            "suggested_tool_scenarios": [
                tool_dispatch("find_suspicious_boxes", {"min_area": 32}, coco),
                tool_dispatch("detect_class_imbalance", {"ratio_threshold": 3}, coco)
            ]
        }
    client = OpenAI()
    messages = [
        {"role": "system", "content":
         "You are a dataset quality auditor. Use retrieved evidence and Python tools. "
         "Never invent statistics. Cite evidence by referring to its chunk text."},
        {"role": "user", "content": f"Question: {question}\nRetrieved evidence:\n{json.dumps(evidence)}"}
    ]
    response = client.chat.completions.create(
        model=model_name, messages=messages, tools=TOOLS, tool_choice="auto"
    )
    tool_outputs = []
    while response.choices[0].finish_reason == "tool_calls":
        assistant_message = response.choices[0].message
        messages.append(assistant_message)
        for call in assistant_message.tool_calls:
            args = json.loads(call.function.arguments or "{}")
            result = tool_dispatch(call.function.name, args, coco)
            tool_outputs.append({"tool": call.function.name, "result": result})
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": json.dumps(result)})
        response = client.chat.completions.create(
            model=model_name, messages=messages, tools=TOOLS, tool_choice="auto"
        )
    return {"answer": response.choices[0].message.content,
            "retrieved_evidence": evidence, "tool_calls": tool_outputs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", default="data/annotations.json")
    parser.add_argument("--metrics", default="training_metrics.txt")
    parser.add_argument("--query", default=None)
    args = parser.parse_args()
    coco, metrics = read_inputs(args.annotations, args.metrics)
    chunks = make_chunks(coco, metrics)
    print("Building sentence embeddings and FAISS vector index...")
    kb = VectorKnowledgeBase(chunks)
    questions = [args.query] if args.query else [
        "Identify suspiciously small bounding boxes and show their areas.",
        "Is the annotation class distribution imbalanced?"
    ]
    for question in questions:
        print(json.dumps({"question": question, **ask_auditor(question, coco, kb)}, indent=2))


if __name__ == "__main__":
    main()
