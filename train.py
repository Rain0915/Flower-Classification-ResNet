import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from torchvision import datasets, transforms, models
from torchvision.datasets.folder import default_loader
from tqdm import tqdm

TRAIN_DIR = "all_flowers/train"   # 已按类别分好
TEST_DIR  = "all_flowers/test"    # 无标签，只有图片
OUT_CSV   = "predictions.csv"
MODEL_OUT = "model.pt"

IMG_SIZE = 224
BATCH_SIZE = 32

# 先训练分类头，再微调整个网络
EPOCHS_HEAD = 2
EPOCHS_FT = 5

LR_HEAD = 1e-3
LR_FT = 1e-4
WEIGHT_DECAY = 1e-4

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(folder: str):
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"找不到目录: {folder.resolve()}")
    files = [p for p in folder.iterdir()
             if p.is_file() and p.suffix.lower() in IMG_EXTS]
    files.sort()
    return files


def main():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    # 路径检查
    if not os.path.isdir(TRAIN_DIR):
        raise FileNotFoundError(
            f"找不到训练目录: {TRAIN_DIR}\n"
            "请确认你的目录结构是：all_flowers/train/类别名/图片"
        )
    if not os.path.isdir(TEST_DIR):
        raise FileNotFoundError(
            f"找不到测试目录: {TEST_DIR}\n"
            "请确认你的目录结构是：all_flowers/test/图片(无标签)"
        )

    # 1) 数据增强与预处理
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ])

    test_tf = transforms.Compose([
        transforms.Resize(int(IMG_SIZE * 1.15)),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ])

    train_data = datasets.ImageFolder(TRAIN_DIR, transform=train_tf)
    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    class_names = train_data.classes
    num_classes = len(class_names)
    print("classes:", class_names)
    print("num_train:", len(train_data))

    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)

    loss_fn = nn.CrossEntropyLoss()

    # =========================
    # 阶段A：冻结骨干，只训练fc
    # =========================
    for p in model.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = True

    optimizer = optim.Adam(model.fc.parameters(), lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    print(f"\n[Stage A] train head only: epochs={EPOCHS_HEAD}, lr={LR_HEAD}")

    model.train()
    for epoch in range(EPOCHS_HEAD):
        total_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"Head {epoch+1}/{EPOCHS_HEAD}"):
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * y.size(0)

        avg_loss = total_loss / len(train_data)
        print(f"head_epoch {epoch+1}: train_loss={avg_loss:.4f}")

    # =========================
    # 阶段B：解冻全网微调
    # =========================
    for p in model.parameters():
        p.requires_grad = True

    optimizer = optim.Adam(model.parameters(), lr=LR_FT, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.3)

    print(f"\n[Stage B] fine-tune all: epochs={EPOCHS_FT}, lr={LR_FT}")

    model.train()
    for epoch in range(EPOCHS_FT):
        total_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"FT {epoch+1}/{EPOCHS_FT}"):
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * y.size(0)

        scheduler.step()
        avg_loss = total_loss / len(train_data)
        print(f"ft_epoch {epoch+1}: train_loss={avg_loss:.4f}")

    # 4) 保存模型
    torch.save({"model": model.state_dict(), "classes": class_names}, MODEL_OUT)
    print("\nsaved:", MODEL_OUT)

    # 5) 无标签 test 预测输出 CSV
    test_files = list_images(TEST_DIR)
    if not test_files:
        raise RuntimeError("test 目录下没有可识别的图片文件（jpg/png 等）")

    model.eval()
    lines = ["filename,pred_label\n"]

    with torch.no_grad():
        for img_path in tqdm(test_files, desc="Predict"):
            img = default_loader(str(img_path))
            x = test_tf(img).unsqueeze(0).to(device)  # [1,3,224,224]
            logits = model(x)
            pred = logits.argmax(dim=1).item()
            pred_name = class_names[pred]
            lines.append(f"{img_path.name},{pred_name}\n")

    with open(OUT_CSV, "w", encoding="utf-8") as f:
        f.writelines(lines)

    print("saved:", OUT_CSV)
    print("done.")


if __name__ == "__main__":
    main()
