"""Run a single image or evaluate a saved ablation on its original split."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from torchvision import models, transforms
from experiment import build_model, build_dataloaders


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path, nargs="?")
    parser.add_argument("--weights", default="model.pt")
    args = parser.parse_args()
    checkpoint = torch.load(args.weights, weights_only=True, map_location="cpu")
    names = checkpoint["classes"]
    cfg = checkpoint.get("args")
    if cfg:
        model = build_model(len(names), cfg["dropout"], cfg["dropout_p"],
                            cfg["bn"], False, pretrained=False)
    else:
        model = models.resnet18(weights=None, num_classes=len(names))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    size = cfg["img_size"] if cfg else 224
    with torch.inference_mode():
        if args.image:
            tf = transforms.Compose([transforms.Resize(int(size * 1.15)),
                                     transforms.CenterCrop(size), transforms.ToTensor(),
                                     transforms.Normalize((.485, .456, .406), (.229, .224, .225))])
            probs = model(tf(Image.open(args.image).convert("RGB"))[None]).softmax(1)[0]
            print(names[int(probs.argmax())], float(probs.max()))
            return
        if not cfg:
            parser.error("Provide an image or an experiment checkpoint with split metadata")
        _, loader, classes, _, _ = build_dataloaders(cfg["data_dir"], size, 16, 0,
                                                     cfg["val_ratio"], cfg["seed"])
        if names != classes:
            raise ValueError("Class order differs from checkpoint")
        truth, pred = [], []
        for x, y in loader:
            truth.extend(y.tolist())
            pred.extend(model(x).argmax(1).tolist())
    out = Path("results")
    out.mkdir(exist_ok=True)
    report = classification_report(truth, pred, labels=range(len(names)), target_names=names,
                                   digits=4, zero_division=0)
    print(report)
    (out / "report.txt").write_text(Path(args.weights).name + "\n" + report, encoding="utf8")
    ConfusionMatrixDisplay.from_predictions(truth, pred, labels=range(len(names)), display_labels=names, cmap="Blues")
    plt.xticks(rotation=25)
    plt.tight_layout()
    plt.savefig(out / "confusion.png", dpi=150)


if __name__ == "__main__":
    main()
