"""Manual PyTorch detection training with a custom CNN backbone and Faster R-CNN head."""
import argparse
from pathlib import Path
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from dataset import make_loaders


class ConvNormAct(nn.Sequential):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)
        )


class CustomCNNBackbone(nn.Module):
    """Four-stage CNN built from scratch; no pretrained/off-the-shelf backbone."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(ConvNormAct(3, 32, 2), ConvNormAct(32, 32))
        self.stage1 = nn.Sequential(ConvNormAct(32, 64, 2), ConvNormAct(64, 64))
        self.stage2 = nn.Sequential(ConvNormAct(64, 128, 2), ConvNormAct(128, 128))
        self.stage3 = nn.Sequential(ConvNormAct(128, 256, 2), ConvNormAct(256, 256))
        self.out_channels = 256

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        return self.stage3(x)


def build_model(num_classes=2):
    backbone = CustomCNNBackbone()
    anchors = AnchorGenerator(
        sizes=((16, 32, 64, 128, 256),),
        aspect_ratios=((0.5, 1.0, 2.0),)
    )
    return FasterRCNN(backbone, num_classes=num_classes,
                      rpn_anchor_generator=anchors,
                      min_size=512, max_size=512,
                      box_detections_per_img=100)


def move_targets(targets, device):
    return [{k: v.to(device) for k, v in t.items()} for t in targets]


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total, steps = 0.0, 0
    for images, targets in loader:
        images = [im.to(device) for im in images]
        targets = move_targets(targets, device)
        optimizer.zero_grad(set_to_none=True)
        loss_dict = model(images, targets)
        # Custom composite objective: sum of RPN objectness/box regression and ROI class/box losses.
        loss = sum(loss_dict.values())
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss: {loss_dict}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total += float(loss.detach())
        steps += 1
    return total / max(steps, 1)


@torch.no_grad()
def validate_loss(model, loader, device):
    # FasterRCNN returns losses in train mode; gradients remain disabled.
    model.train()
    total, steps = 0.0, 0
    for images, targets in loader:
        images = [im.to(device) for im in images]
        targets = move_targets(targets, device)
        losses = model(images, targets)
        total += float(sum(losses.values()))
        steps += 1
    model.eval()
    return total / max(steps, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--image-size", type=int, default=512)
    args = parser.parse_args()
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = make_loaders(batch_size=args.batch_size, image_size=args.image_size)
    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    writer = SummaryWriter("runs/robot_arm_detection")
    Path("checkpoints").mkdir(exist_ok=True)
    best_loss, stale, early_stop_patience = float("inf"), 0, 5

    for epoch in range(1, args.epochs+1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss = validate_loss(model, val_loader, device)
        scheduler.step(val_loss)
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/validation", val_loss, epoch)
        writer.add_scalar("learning_rate", optimizer.param_groups[0]["lr"], epoch)
        # Log an augmented input sample at every epoch checkpoint.
        sample_images, _ = next(iter(train_loader))
        sample = sample_images[0].detach().cpu()
        mean = torch.tensor([0.485,0.456,0.406]).view(3,1,1)
        std = torch.tensor([0.229,0.224,0.225]).view(3,1,1)
        writer.add_image("augmented_training_sample", (sample*std+mean).clamp(0,1), epoch)
        print(f"Epoch {epoch}/{args.epochs} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
        if val_loss < best_loss:
            best_loss, stale = val_loss, 0
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_val_loss": best_loss}, "checkpoints/best_detector.pt")
        else:
            stale += 1
            if stale >= early_stop_patience:
                print("Early stopping: validation loss did not improve.")
                break
    writer.close()
    print("Training finished. TensorBoard logs: runs/robot_arm_detection")


if __name__ == "__main__":
    main()
