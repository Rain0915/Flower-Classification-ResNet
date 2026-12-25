import os
import time
import random
import argparse
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from tqdm import tqdm
import matplotlib.pyplot as plt


# ------------------------
# 1) 工具
# ------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EarlyStopping:
    def __init__(self, patience=5, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.best_state = None
        self.count = 0

    def step(self, val_loss: float, model: nn.Module) -> bool:
        # True => stop
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            self.count = 0
            return False
        self.count += 1
        return self.count >= self.patience

    def restore_best(self, model: nn.Module):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def plot_curves(history: dict, out_path: str):
    plt.figure()
    plt.plot(history["train_loss"], label="train_loss")
    plt.plot(history["val_loss"], label="val_loss")
    plt.plot(history["train_acc"], label="train_acc")
    plt.plot(history["val_acc"], label="val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# ------------------------
# 2) 数据：从 all_flowers/train 自动划分 train/val
# ------------------------
def build_dataloaders(data_dir: str, img_size: int, batch_size: int, num_workers: int, val_ratio: float, seed: int):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406),
                             (0.229, 0.224, 0.225)),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.15)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406),
                             (0.229, 0.224, 0.225)),
    ])

    # 用同一目录构建两份 dataset（transform 不同）
    full_train = datasets.ImageFolder(data_dir, transform=train_tf)
    full_val = datasets.ImageFolder(data_dir, transform=val_tf)
    class_names = full_train.classes

    n = len(full_train)
    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)

    n_val = int(val_ratio * n)
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]

    train_set = Subset(full_train, train_idx)
    val_set = Subset(full_val, val_idx)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=torch.cuda.is_available())

    return train_loader, val_loader, class_names, len(train_set), len(val_set)


# ------------------------
# 3) 模型：ResNet18 + 可选 Dropout/BN 分类头
# ------------------------
def build_model(num_classes: int, use_dropout: bool, dropout_p: float, use_bn: bool, freeze_backbone: bool, pretrained=True):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)

    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False

    in_features = model.fc.in_features

    head = []
    head.append(nn.Linear(in_features, 256))
    if use_bn:
        head.append(nn.BatchNorm1d(256))
    head.append(nn.ReLU(inplace=True))
    if use_dropout:
        head.append(nn.Dropout(p=dropout_p))
    head.append(nn.Linear(256, num_classes))

    model.fc = nn.Sequential(*head)
    return model


def run_one_epoch(model, loader, criterion, optimizer, device, train=True):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, leave=False)
    for x, y in pbar:
        x, y = x.to(device), y.to(device)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                loss.backward()
                optimizer.step()

        bs = y.size(0)
        total_loss += loss.item() * bs
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += bs

    return total_loss / total, correct / total


# ------------------------
# 4) 主程序
# ------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Exp3: Optimization & Regularization (L2, Dropout, BN, EarlyStopping)")

    p.add_argument("--data_dir", type=str, default="all_flowers/train", help="训练数据目录（按类别文件夹）")
    p.add_argument("--out_dir", type=str, default="runs", help="输出目录")
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_ratio", type=float, default=0.2)

    # 正则化与优化
    p.add_argument("--wd", type=float, default=0.0, help="L2正则化 weight_decay，例如 1e-4 或 5e-4")
    p.add_argument("--dropout", action="store_true", help="启用 Dropout")
    p.add_argument("--dropout_p", type=float, default=0.5, help="Dropout 概率")
    p.add_argument("--bn", action="store_true", help="启用 BatchNorm")

    p.add_argument("--early_stop", action="store_true", help="启用 Early Stopping")
    p.add_argument("--patience", type=int, default=5, help="EarlyStopping 容忍轮数")
    p.add_argument("--min_delta", type=float, default=1e-4, help="最小改善幅度")

    p.add_argument("--freeze_backbone", action="store_true", help="冻结 backbone（数据少时可用）")

    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)

    if not os.path.isdir(args.data_dir):
        raise FileNotFoundError(
            f"找不到 data_dir: {args.data_dir}\n"
            "请确认目录结构：all_flowers/train/类别名/图片"
        )

    train_loader, val_loader, class_names, n_train, n_val = build_dataloaders(
        data_dir=args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_ratio=args.val_ratio,
        seed=args.seed
    )

    num_classes = len(class_names)
    print("device:", device)
    print("classes:", class_names)
    print(f"split: train={n_train}, val={n_val}")
    print("cfg:",
          f"epochs={args.epochs}",
          f"lr={args.lr}",
          f"wd={args.wd}",
          f"dropout={args.dropout}(p={args.dropout_p})",
          f"bn={args.bn}",
          f"early_stop={args.early_stop}(patience={args.patience})",
          f"freeze_backbone={args.freeze_backbone}",
          sep=" | "
    )

    model = build_model(
        num_classes=num_classes,
        use_dropout=args.dropout,
        dropout_p=args.dropout_p,
        use_bn=args.bn,
        freeze_backbone=args.freeze_backbone
    ).to(device)

    # 只优化 requires_grad=True 的参数
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.Adam(params, lr=args.lr, weight_decay=args.wd)
    criterion = nn.CrossEntropyLoss()

    early = EarlyStopping(patience=args.patience, min_delta=args.min_delta) if args.early_stop else None

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0
    best_epoch = -1

    # tag 用于区分不同实验输出文件
    tag = f"WD{args.wd}_DO{int(args.dropout)}_BN{int(args.bn)}_ES{int(args.early_stop)}"
    curve_path = os.path.join(args.out_dir, f"curve_{tag}.png")
    model_path = os.path.join(args.out_dir, f"model_{tag}.pt")
    result_path = os.path.join(args.out_dir, f"result_{tag}.txt")

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_one_epoch(model, train_loader, criterion, optimizer, device, train=True)
        va_loss, va_acc = run_one_epoch(model, val_loader, criterion, optimizer, device, train=False)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_epoch = epoch

        print(f"Epoch {epoch:02d} | train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | val_loss={va_loss:.4f} val_acc={va_acc:.4f}")

        if early is not None:
            if early.step(va_loss, model):
                print(f"[EarlyStopping] stop at epoch {epoch}, best_val_loss={early.best_loss:.4f}")
                early.restore_best(model)
                break

    dt = time.time() - t0

    # 保存结果
    plot_curves(history, curve_path)
    torch.save({"model": model.state_dict(), "classes": class_names, "args": vars(args)}, model_path)

    with open(result_path, "w", encoding="utf-8") as f:
        f.write(f"tag: {tag}\n")
        f.write(f"best_val_acc: {best_val_acc:.4f}\n")
        f.write(f"best_epoch_by_acc: {best_epoch}\n")
        f.write(f"last_train_loss: {history['train_loss'][-1]:.4f}\n")
        f.write(f"last_val_loss: {history['val_loss'][-1]:.4f}\n")
        f.write(f"time_sec: {dt:.1f}\n")

    print("saved:", curve_path)
    print("saved:", result_path)
    print("saved:", model_path)
    print("done.")


if __name__ == "__main__":
    main()
