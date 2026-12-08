import json
from pathlib import Path
from collections import defaultdict
import numpy as np

groups = defaultdict(list)
for p in Path("runs").rglob("metrics.json"):
    m = json.loads(p.read_text())
    groups[m["exp"]].append(m)

print(f"{'Experiment':<38} {'Acc (mean±std)':<20} {'Macro-F1 (mean±std)'}")
for exp, ms in sorted(groups.items()):
    accs = [m["test_acc"] for m in ms]
    f1s  = [m["test_macro_f1"] for m in ms]
    print(f"{exp:<38} {np.mean(accs):.4f}±{np.std(accs):.4f}      "
          f"{np.mean(f1s):.4f}±{np.std(f1s):.4f}  (n={len(ms)})")