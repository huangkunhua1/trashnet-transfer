@echo off
for %%B in (resnet18 resnet50) do (
  for %%S in (head_only unfreeze_layer4) do (
    for %%D in (42 123 2026) do (
      python train.py --backbone %%B --strategy %%S --seed %%D
    )
  )
)
for %%D in (42 123 2026) do (
  python train.py --backbone mobilenetv2 --strategy head_only --seed %%D
  python train.py --backbone mobilenetv2 --strategy unfreeze_last --seed %%D
)
for %%D in (42 123 2026) do (
  python train.py --backbone resnet18 --strategy unfreeze_layer4 --augment --seed %%D
)
echo ALL DONE
pause