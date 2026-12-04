# Archived training configurations

Run these commands from the repository root after downloading LoveDA and unpacking the summary archive. Fresh training writes to `replicated/runs/` and uses the archived tile assignment. The original results and checkpoints remain in `runs/`.

The shared defaults resolve images under `data/LoveDA` and read `splits/loveda_tile_split_seed42.json`. The archived run configurations and histories are in the summary archive. Training and qualitative inference were tested on an NVIDIA RTX 4070 Laptop GPU (8 GB) with bfloat16.

## A_s42

```bash
python -m attn_rs_lab.train --preset A --seed 42 --epochs 50 --batch-size 8 --grad-accum 2 --crop-size 448 --eval-interval 5 --backbone-lr 5e-05 --head-lr 0.0005 --adapter-lr 0.0005 --weight-decay 0.01 --warmup-epochs 2 --lora-rank 8 --lora-alpha 16.0 --gate-init-bias 3.0 --num-workers 4 --output-dir replicated/runs/pilot_seed42_ep50_v1 --run-name A_seed42_r8_b3.0
```

## B_s42

```bash
python -m attn_rs_lab.train --preset B --seed 42 --epochs 50 --batch-size 8 --grad-accum 2 --crop-size 448 --eval-interval 5 --backbone-lr 5e-05 --head-lr 0.0005 --adapter-lr 0.0005 --weight-decay 0.01 --warmup-epochs 2 --lora-rank 8 --lora-alpha 16.0 --gate-init-bias 3.0 --num-workers 4 --output-dir replicated/runs/pilot_seed42_ep50_v1 --run-name B_seed42_r8_b3.0
```

## C_s42

```bash
python -m attn_rs_lab.train --preset C --seed 42 --epochs 50 --batch-size 8 --grad-accum 2 --crop-size 448 --eval-interval 5 --backbone-lr 5e-05 --head-lr 0.0005 --adapter-lr 0.0005 --weight-decay 0.01 --warmup-epochs 2 --lora-rank 8 --lora-alpha 16.0 --gate-init-bias 3.0 --num-workers 4 --output-dir replicated/runs/pilot_seed42_ep50_v1 --run-name C_seed42_r8_b3.0
```

## D_s42

```bash
python -m attn_rs_lab.train --preset D --seed 42 --epochs 50 --batch-size 8 --grad-accum 2 --crop-size 448 --eval-interval 5 --backbone-lr 5e-05 --head-lr 0.0005 --adapter-lr 0.0005 --weight-decay 0.01 --warmup-epochs 2 --lora-rank 8 --lora-alpha 16.0 --gate-init-bias 3.0 --num-workers 4 --output-dir replicated/runs/pilot_seed42_ep50_v1 --run-name D_seed42_r8_b3.0
```

## B_matched_alr5e4_s42

```bash
python -m attn_rs_lab.train --preset B --seed 42 --epochs 50 --batch-size 8 --grad-accum 2 --crop-size 448 --eval-interval 5 --backbone-lr 5e-05 --head-lr 0.0005 --adapter-lr 0.0005 --weight-decay 0.01 --warmup-epochs 2 --lora-rank 56 --lora-alpha 112.0 --gate-init-bias 3.0 --num-workers 4 --output-dir replicated/runs/controls_seed42_ep50_v1 --run-name B_matched_seed42_r56_a112
```

## B_matched_alr15e4_s42

```bash
python -m attn_rs_lab.train --preset B --seed 42 --epochs 50 --batch-size 8 --grad-accum 2 --crop-size 448 --eval-interval 5 --backbone-lr 5e-05 --head-lr 0.0005 --adapter-lr 0.00015 --weight-decay 0.01 --warmup-epochs 2 --lora-rank 56 --lora-alpha 112.0 --gate-init-bias 3.0 --num-workers 4 --output-dir replicated/runs/controls_seed42_bmatched_lr15e4_ep50_v1 --run-name B_matched_seed42_r56_a112_alr_1p50em4
```

## D_HEAD_s42

```bash
python -m attn_rs_lab.train --preset D_HEAD --seed 42 --epochs 50 --batch-size 8 --grad-accum 2 --crop-size 448 --eval-interval 5 --backbone-lr 5e-05 --head-lr 0.0005 --adapter-lr 0.0005 --weight-decay 0.01 --warmup-epochs 2 --lora-rank 8 --lora-alpha 16.0 --gate-init-bias 3.0 --num-workers 4 --output-dir replicated/runs/controls_seed42_ep50_v1 --run-name D_HEAD_seed42_r8_b3.0
```

## D_MODE_k6_s42

```bash
python -m attn_rs_lab.train --preset D_MODE --seed 42 --epochs 50 --batch-size 8 --grad-accum 2 --crop-size 448 --eval-interval 5 --backbone-lr 5e-05 --head-lr 0.0005 --adapter-lr 0.0005 --weight-decay 0.01 --warmup-epochs 2 --lora-rank 8 --lora-alpha 16.0 --gate-init-bias 3.0 --num-workers 4 --gate-rank 6 --output-dir replicated/runs/d_mode_seed42_ep50_v1 --run-name D_MODE_k6_seed42_r8_b3.0
```

## D_MODE_k16_s42

```bash
python -m attn_rs_lab.train --preset D_MODE --seed 42 --epochs 50 --batch-size 8 --grad-accum 2 --crop-size 448 --eval-interval 5 --backbone-lr 5e-05 --head-lr 0.0005 --adapter-lr 0.0005 --weight-decay 0.01 --warmup-epochs 2 --lora-rank 8 --lora-alpha 16.0 --gate-init-bias 3.0 --num-workers 4 --gate-rank 16 --output-dir replicated/runs/d_mode_seed42_ep50_v1 --run-name D_MODE_k16_seed42_r8_b3.0
```

## A_s1024

```bash
python -m attn_rs_lab.train --preset A --seed 1024 --epochs 50 --batch-size 8 --grad-accum 2 --crop-size 448 --eval-interval 5 --backbone-lr 5e-05 --head-lr 0.0005 --adapter-lr 0.0005 --weight-decay 0.01 --warmup-epochs 2 --lora-rank 8 --lora-alpha 16.0 --gate-init-bias 3.0 --num-workers 4 --output-dir replicated/runs/pilot_seed1024_ep50_v1 --run-name A_seed1024_r8_b3.0
```

## B_s1024

```bash
python -m attn_rs_lab.train --preset B --seed 1024 --epochs 50 --batch-size 8 --grad-accum 2 --crop-size 448 --eval-interval 5 --backbone-lr 5e-05 --head-lr 0.0005 --adapter-lr 0.0005 --weight-decay 0.01 --warmup-epochs 2 --lora-rank 8 --lora-alpha 16.0 --gate-init-bias 3.0 --num-workers 4 --output-dir replicated/runs/pilot_seed1024_ep50_v1 --run-name B_seed1024_r8_b3.0
```

## C_s1024

```bash
python -m attn_rs_lab.train --preset C --seed 1024 --epochs 50 --batch-size 8 --grad-accum 2 --crop-size 448 --eval-interval 5 --backbone-lr 5e-05 --head-lr 0.0005 --adapter-lr 0.0005 --weight-decay 0.01 --warmup-epochs 2 --lora-rank 8 --lora-alpha 16.0 --gate-init-bias 3.0 --num-workers 4 --output-dir replicated/runs/pilot_seed1024_ep50_v1 --run-name C_seed1024_r8_b3.0
```

## D_s1024

```bash
python -m attn_rs_lab.train --preset D --seed 1024 --epochs 50 --batch-size 8 --grad-accum 2 --crop-size 448 --eval-interval 5 --backbone-lr 5e-05 --head-lr 0.0005 --adapter-lr 0.0005 --weight-decay 0.01 --warmup-epochs 2 --lora-rank 8 --lora-alpha 16.0 --gate-init-bias 3.0 --num-workers 4 --output-dir replicated/runs/pilot_seed1024_ep50_v1 --run-name D_seed1024_r8_b3.0
```

## B_matched_alr5e4_s1024

```bash
python -m attn_rs_lab.train --preset B --seed 1024 --epochs 50 --batch-size 8 --grad-accum 2 --crop-size 448 --eval-interval 5 --backbone-lr 5e-05 --head-lr 0.0005 --adapter-lr 0.0005 --weight-decay 0.01 --warmup-epochs 2 --lora-rank 56 --lora-alpha 112.0 --gate-init-bias 3.0 --num-workers 4 --output-dir replicated/runs/controls_seed1024_ep50_v1 --run-name B_matched_seed1024_r56_a112
```

## B_matched_alr15e4_s1024

```bash
python -m attn_rs_lab.train --preset B --seed 1024 --epochs 50 --batch-size 8 --grad-accum 2 --crop-size 448 --eval-interval 5 --backbone-lr 5e-05 --head-lr 0.0005 --adapter-lr 0.00015 --weight-decay 0.01 --warmup-epochs 2 --lora-rank 56 --lora-alpha 112.0 --gate-init-bias 3.0 --num-workers 4 --output-dir replicated/runs/controls_seed1024_bmatched_lr15e4_ep50_v1 --run-name B_matched_seed1024_r56_a112_alr_1p50em4
```
