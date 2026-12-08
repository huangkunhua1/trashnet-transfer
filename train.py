import argparse, csv, json, random
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
import yaml

# ---------- 基础工具 ----------
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

class CSVDataset(Dataset):
    def __init__(self, csv_path, transform, class_to_idx=None):
        self.rows = []
        with open(csv_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                self.rows.append((r["path"], r["label"]))
        self.class_to_idx = class_to_idx or {c: i for i, c in enumerate(CLASSES)}
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        path, label = self.rows[idx]
        from PIL import Image
        img = Image.open(path).convert("RGB")
        return self.transform(img), self.class_to_idx[label]
def build_transforms(img_size, augment: bool):
    normalize = transforms.Normalize(
        mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
    )
    if augment:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(), normalize,
        ])
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(), normalize,
    ])

def build_model(backbone: str, num_classes: int, strategy: str):
    weights = "IMAGENET1K_V1"
    if backbone == "resnet18":
        model = models.resnet18(weights=weights)
        in_f = model.fc.in_features
        model.fc = nn.Linear(in_f, num_classes)
        if strategy == "head_only":
            for p in model.parameters(): p.requires_grad = False
            for p in model.fc.parameters(): p.requires_grad = True
        elif strategy == "unfreeze_layer4":
            for p in model.parameters(): p.requires_grad = False
            for p in model.layer4.parameters(): p.requires_grad = True
            for p in model.fc.parameters(): p.requires_grad = True
        return model

    if backbone == "resnet50":
        model = models.resnet50(weights=weights)
        in_f = model.fc.in_features
        model.fc = nn.Linear(in_f, num_classes)
        if strategy == "head_only":
            for p in model.parameters(): p.requires_grad = False
            for p in model.fc.parameters(): p.requires_grad = True
        elif strategy == "unfreeze_layer4":
            for p in model.parameters(): p.requires_grad = False
            for p in model.layer4.parameters(): p.requires_grad = True
            for p in model.fc.parameters(): p.requires_grad = True
        return model

    if backbone == "mobilenetv2":
        model = models.mobilenet_v2(weights=weights)
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
        if strategy == "head_only":
            for p in model.parameters(): p.requires_grad = False
            for p in model.classifier.parameters(): p.requires_grad = True
        elif strategy == "unfreeze_last":
            for p in model.parameters(): p.requires_grad = False
            for p in model.features[-1].parameters(): p.requires_grad = True
            for p in model.classifier.parameters(): p.requires_grad = True
        return model

    raise ValueError(backbone)

def make_optimizer(model, cfg, strategy):
    head_params = [p for n, p in model.named_parameters()
                   if p.requires_grad and ("fc" in n or "classifier" in n)]
    backbone_params = [p for n, p in model.named_parameters()
                       if p.requires_grad and not ("fc" in n or "classifier" in n)]
    groups = [{"params": head_params, "lr": cfg["lr_head"]}]
    if backbone_params:
        groups.append({"params": backbone_params, "lr": cfg["lr_backbone"]})
    return torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, targets = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        preds.extend(model(x).argmax(1).cpu().tolist())
        targets.extend(y.cpu().tolist())
    return {
        "acc": accuracy_score(targets, preds),
        "macro_f1": f1_score(targets, preds, average="macro", zero_division=0),
        "preds": preds,
        "targets": targets,
    }

# ---------- 主训练循环 ----------
def train_one(exp_name, seed, backbone, strategy, augment, cfg):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = CSVDataset("data/split/train.csv", build_transforms(cfg["img_size"], augment))
    val_ds   = CSVDataset("data/split/val.csv",   build_transforms(cfg["img_size"], False))
    test_ds  = CSVDataset("data/split/test.csv",  build_transforms(cfg["img_size"], False))

    if cfg["use_weighted_sampler"]:
        labels = [y for _, y in train_ds.rows]
        counts = Counter(labels)
        weights = [1.0 / counts[y] for y in labels]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"],
                                  sampler=sampler, num_workers=cfg["num_workers"])
    else:
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"],
                                  shuffle=True, num_workers=cfg["num_workers"])

    val_loader  = DataLoader(val_ds,  batch_size=cfg["batch_size"], shuffle=False,
                             num_workers=cfg["num_workers"])
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False,
                             num_workers=cfg["num_workers"])

    model = build_model(backbone, cfg["num_classes"], strategy).to(device)
    optimizer = make_optimizer(model, cfg, strategy)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])

    out_dir = Path("runs") / exp_name / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    best_f1, best_state, wait = -1.0, None, 0
    log_rows = []

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total_loss, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward(); optimizer.step()
            total_loss += loss.item() * x.size(0); n += x.size(0)

        val = evaluate(model, val_loader, device)
        log_rows.append({"epoch": epoch, "train_loss": total_loss / n,
                         "val_acc": val["acc"], "val_macro_f1": val["macro_f1"]})
        print(f"[{exp_name}|seed{seed}] ep{epoch:02d} loss={total_loss/n:.4f} "
              f"val_acc={val['acc']:.4f} val_f1={val['macro_f1']:.4f}")

        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= cfg["patience"]:
                print(f"Early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    test = evaluate(model, test_loader, device)

    with open(out_dir / "metrics.json", "w") as f:
        json.dump({"exp": exp_name, "seed": seed, "backbone": backbone,
                   "strategy": strategy, "augment": augment,
                   "best_val_macro_f1": best_f1,
                   "test_acc": test["acc"], "test_macro_f1": test["macro_f1"]}, f, indent=2)
    with open(out_dir / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=log_rows[0].keys()); w.writeheader(); w.writerows(log_rows)

    cm = confusion_matrix(test["targets"], test["preds"])
    np.savetxt(out_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    print(f"==> TEST {exp_name}|seed{seed}: acc={test['acc']:.4f} macro_f1={test['macro_f1']:.4f}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="resnet18",
                        choices=["resnet18", "resnet50", "mobilenetv2"])
    parser.add_argument("--strategy", default="unfreeze_layer4",
                        choices=["head_only", "unfreeze_layer4", "unfreeze_last"])
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        full = yaml.safe_load(f)
    cfg = {**full["data"], **full["training"]}

    exp_name = f"{args.backbone}_{args.strategy}_aug{int(args.augment)}"
    train_one(exp_name, args.seed, args.backbone, args.strategy, args.augment, cfg)