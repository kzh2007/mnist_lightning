import argparse

import matplotlib
import matplotlib.pyplot as plt
import pytorch_lightning as pl
import torch
from torchvision import transforms
from torchvision.datasets import MNIST

matplotlib.use("Agg")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, help="checkpoint路径")
    parser.add_argument("--num", type=int, default=10, help="展示测试集前N张图片")
    parser.add_argument("--random", action="store_true", help="从测试集随机抽取N张")
    parser.add_argument("--image", default=None, help="单张自定义图片路径（可选）")
    parser.add_argument("--out", default="pred_vis.png", help="输出图片路径")
    return parser.parse_args()


def load_model(ckpt_path):
    import models

    candidates = [
        obj
        for obj in vars(models).values()
        if isinstance(obj, type) and issubclass(obj, pl.LightningModule)
    ]
    for cls in candidates:
        try:
            model = cls.load_from_checkpoint(ckpt_path, map_location="cpu")
            print(f"模型类: {cls.__name__}")
            return model
        except Exception:
            continue
    raise RuntimeError(f"没有模型类能匹配该checkpoint: {ckpt_path}")


def build_test_set(data_dir="./datasets"):
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    return MNIST(data_dir, train=False, transform=transform)


def predict(model, x):
    with torch.no_grad():
        logits = model(x.unsqueeze(0))
        prob = torch.softmax(logits, dim=1).squeeze(0)
    return int(prob.argmax()), float(prob.max())


def denormalize(t):
    return t * 0.3081 + 0.1307


def show_grid(images, preds, targets, confs, out_path):
    n = len(images)
    cols = 5
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2.4))
    axes = axes.flatten()
    for i in range(n):
        axes[i].imshow(images[i].squeeze(), cmap="gray")
        correct = preds[i] == targets[i]
        color = "green" if correct else "red"
        axes[i].set_title(
            f"pred={preds[i]} true={targets[i]}\nconf={confs[i]:.2f}",
            color=color,
            fontsize=10,
        )
        axes[i].axis("off")
    for j in range(n, len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    print(f"saved to {out_path}")


def run_on_test_set(args, model):
    import random

    test_set = build_test_set()
    if args.random:
        indices = random.sample(range(len(test_set)), args.num)
        print("随机抽取的索引:", indices)
    else:
        indices = range(args.num)

    images, preds, targets, confs = [], [], [], []
    n_correct = 0
    for n, i in enumerate(indices):
        x, y = test_set[i]
        pred, conf = predict(model, x)
        images.append(denormalize(x))
        preds.append(pred)
        targets.append(y)
        confs.append(conf)
        n_correct += int(pred == y)
        tag = "OK " if pred == y else "ERR"
        print(f"[{tag}] 第{n}张(索引{i})  预测={pred}  真实={y}  置信度={conf:.3f}")

    print(f"\n这 {args.num} 张里识别正确 {n_correct} 张")
    show_grid(images, preds, targets, confs, args.out)


def run_on_custom_image(args, model):
    from PIL import Image, ImageOps
    from pathlib import Path

    img = Image.open(args.image).convert("L")
    img = ImageOps.expand(img, border=0)
    img = img.resize((28, 28))
    if img.getpixel((5, 5)) > 127:
        img = ImageOps.invert(img)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    x = transform(img)
    pred, conf = predict(model, x)

    print(f"图片: {args.image}")
    print(f"预测数字: {pred}  置信度: {conf:.3f}")
    show_grid([x * 0.3081 + 0.1307], [pred], [pred], [conf], args.out)


def main():
    args = get_args()
    model = load_model(args.ckpt)
    if args.image:
        run_on_custom_image(args, model)
    else:
        run_on_test_set(args, model)


if __name__ == "__main__":
    main()
