"""COCO Dataset and OpenCV geometry-safe preprocessing for object detection."""
import json, random
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset


class CocoDetectionDataset(Dataset):
    def __init__(self, annotation_file="data/annotations.json", image_root="data/images",
                 image_size=512, augment=False):
        data = json.loads(Path(annotation_file).read_text(encoding="utf-8"))
        self.image_root = Path(image_root)
        self.images = data["images"]
        self.annotations = {}
        for ann in data["annotations"]:
            self.annotations.setdefault(ann["image_id"], []).append(ann)
        self.image_size, self.augment = image_size, augment

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        info = self.images[idx]
        image = cv2.imread(str(self.image_root / info["file_name"]))
        if image is None:
            raise FileNotFoundError(info["file_name"])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        old_h, old_w = image.shape[:2]
        size = self.image_size
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        sx, sy = size / old_w, size / old_h
        boxes = []
        for ann in self.annotations.get(info["id"], []):
            x, y, w, h = ann["bbox"]
            boxes.append([x*sx, y*sy, (x+w)*sx, (y+h)*sy])
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)

        if self.augment:
            if random.random() < 0.5:
                image = cv2.flip(image, 1)
                if len(boxes):
                    x1, x2 = boxes[:, 0].copy(), boxes[:, 2].copy()
                    boxes[:, 0], boxes[:, 2] = size-x2, size-x1
            angle = random.uniform(-8, 8)
            tx, ty = random.uniform(-0.03, 0.03)*size, random.uniform(-0.03, 0.03)*size
            matrix = cv2.getRotationMatrix2D((size/2, size/2), angle, 1.0)
            matrix[0, 2] += tx
            matrix[1, 2] += ty
            image = cv2.warpAffine(image, matrix, (size, size), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REFLECT_101)
            if len(boxes):
                for i, (x1, y1, x2, y2) in enumerate(boxes.copy()):
                    corners = np.array([[x1,y1,1], [x2,y1,1], [x1,y2,1], [x2,y2,1]])
                    points = corners @ matrix.T
                    boxes[i] = [points[:,0].min(), points[:,1].min(),
                                points[:,0].max(), points[:,1].max()]
            boxes[:, [0,2]] = boxes[:, [0,2]].clip(0, size)
            boxes[:, [1,3]] = boxes[:, [1,3]].clip(0, size)
            if len(boxes):
                keep = (boxes[:,2] > boxes[:,0]) & (boxes[:,3] > boxes[:,1])
                boxes = boxes[keep]

        image = image.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], np.float32)
        std = np.array([0.229, 0.224, 0.225], np.float32)
        image = (image - mean) / std
        tensor = torch.from_numpy(image.transpose(2,0,1)).float()
        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32),
            "labels": torch.ones((len(boxes),), dtype=torch.int64),
            "image_id": torch.tensor([info["id"]], dtype=torch.int64),
            "area": torch.as_tensor(
                (boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1]) if len(boxes) else [],
                dtype=torch.float32),
            "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64)
        }
        return tensor, target


def detection_collate(batch):
    return tuple(zip(*batch))


def make_loaders(annotation_file="data/annotations.json", image_root="data/images",
                 batch_size=4, image_size=512, seed=42):
    train_ds = CocoDetectionDataset(annotation_file, image_root, image_size, augment=True)
    val_ds = CocoDetectionDataset(annotation_file, image_root, image_size, augment=False)
    if len(train_ds) < 2:
        raise ValueError("At least two images are required.")
    order = torch.randperm(len(train_ds), generator=torch.Generator().manual_seed(seed)).tolist()
    n_val = max(1, int(0.2*len(order)))
    train_loader = DataLoader(Subset(train_ds, order[n_val:]), batch_size=batch_size,
                              shuffle=True, num_workers=0, collate_fn=detection_collate)
    val_loader = DataLoader(Subset(val_ds, order[:n_val]), batch_size=batch_size,
                            shuffle=False, num_workers=0, collate_fn=detection_collate)
    return train_loader, val_loader
