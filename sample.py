import csv
import random
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

TEST_DIR = Path("all_flowers/test")
CSV_FILE = Path("predictions.csv")
OUT_IMG = "pred_samples.png"

N = 16
random.seed(42)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    if not CSV_FILE.exists():
        raise FileNotFoundError(f"找不到 {CSV_FILE}，请确认 predictions.csv 在当前目录")

    if not TEST_DIR.exists():
        raise FileNotFoundError(f"找不到 {TEST_DIR}，请确认 all_flowers/test 存在")

    # 读取预测结果：filename -> label
    pred = {}
    with open(CSV_FILE, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pred[row["filename"]] = row["pred_label"]

    # 从 test 文件夹找图片，并且必须能在 pred 里匹配到
    files = [
        p for p in TEST_DIR.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMG_EXTS
        and p.name in pred
    ]

    if len(files) == 0:
        raise RuntimeError("test 目录里没有可用图片，或图片文件名与 predictions.csv 对不上")

    sample_files = random.sample(files, min(N, len(files)))

    plt.figure(figsize=(8, 8))
    for i, img_path in enumerate(sample_files):
        img = Image.open(img_path).convert("RGB")
        label = pred[img_path.name]

        plt.subplot(4, 4, i + 1)
        plt.imshow(img)
        plt.title(label, fontsize=10)
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(OUT_IMG, dpi=200)
    plt.close()

    print("已生成:", OUT_IMG)


if __name__ == "__main__":
    main()
