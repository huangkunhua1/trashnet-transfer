import os, random, csv
from pathlib import Path
from collections import defaultdict

DATA_ROOT = Path("data/dataset-resized")
SPLIT_DIR = Path("data/split")
SPLIT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
RATIOS = (0.70, 0.15, 0.15)  # train / val / test

random.seed(SEED)

by_class = defaultdict(list)
for cls_dir in DATA_ROOT.iterdir():
    if not cls_dir.is_dir():
        continue
    for p in cls_dir.glob("*.jpg"):
        by_class[cls_dir.name].append(str(p))

splits = {"train": [], "val": [], "test": []}
for cls, paths in by_class.items():
    random.shuffle(paths)
    n = len(paths)
    n_train = int(n * RATIOS[0])
    n_val = int(n * RATIOS[1])
    splits["train"].extend([(p, cls) for p in paths[:n_train]])
    splits["val"].extend([(p, cls) for p in paths[n_train:n_train + n_val]])
    splits["test"].extend([(p, cls) for p in paths[n_train + n_val:]])

for name, rows in splits.items():
    with open(SPLIT_DIR / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label"])
        w.writerows(rows)
    print(f"{name}: {len(rows)} 张")