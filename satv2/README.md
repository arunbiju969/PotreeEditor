# SegmentAnyTreeV2 — reimplementation

A from-scratch, faithful reimplementation of **SegmentAnyTreeV2** (Wielgosz,
Puliti, Astrup, NIBIO — arXiv:2606.08206v2), built to run on this project's
existing CUDA environment with **zero new dependencies**.

> Status: **architecture built and validated end-to-end.** It trains and
> segments correctly on a controlled scene (5/5 trees recovered). It is **not**
> a trained forest model yet — paper-level accuracy needs real labelled data
> and a long training run (see *Limits* below).

## Why this is buildable

The paper's model is **PTv3** (open-source, Pointcept) + a Mask2Former-style
tree-focused decoder. We vendored the *official* PTv3 source and decoupled it
from the Pointcept framework (its serialization is pure PyTorch — no CUDA
compilation). The only deps are `torch`, `spconv`, `torch_scatter`,
`torch_cluster`, all already in `~/.venvs/ff3d`.

## Layout

```
satv2/
├── config.py            # Satv2Config — every value from paper Table A.5 / Sec 3
├── backbone/ptv3/       # vendored official PTv3 (serialization, structure,
│   │                    #   modules, ptv3) + compat.py (Dict/DropPath/PDNorm stubs)
├── heads.py             # semantic head, 5-D embedding head, ISA query init (FPS)
├── decoder.py           # tree-focused cross-attention decoder (6 layers, iterative
│                        #   masking, asymmetric dual memory) + mask/score heads
├── model.py             # SegmentAnyTreeV2 assembly
├── losses.py            # semantic CE+Lovász, instance dice+focal+score (one-to-many
│                        #   ISA matching), discriminative var/dist/reg
├── inference.py         # cylinder-level inference + greedy confidence merge
└── tests/
    ├── test_ptv3_forward.py    # backbone forward
    ├── test_model_forward.py   # full model forward + loss + backward
    └── test_overfit.py         # trains on a synthetic 5-tree scene
```

## Architecture → paper mapping

| Component | Paper | File |
|---|---|---|
| PTv3 backbone, depths (3,3,3,12,3), ch (48,96,192,384,192), 4 serialization orders, patch 1024 | §3.3, Table A.5 | `backbone/ptv3/ptv3.py` |
| Decoupled lightweight semantic head (ground/wood/leaf) | §3.4 | `heads.py:SemanticHead` |
| 5-D discriminative embedding (Eq 6) | §3.5 | `heads.py:EmbeddingHead` |
| ISA: Q=400 FPS seeds in embedding space | §3.5 | `heads.py:ISAQueryInit` |
| Tree-point filtering + asymmetric dual memory (Eq 7) | §3.6.1 | `decoder.py:InstanceDecoder` |
| 6 cross-attn layers, iterative masking (Eqs 8–11) | §3.6.2 | `decoder.py:DecoderLayer` |
| Mask head (Eq 13) + score head (Eq 14) | §3.6.3 | `decoder.py:MaskHead/ScoreHead` |
| Losses (Eqs 15–27) | §3.7 | `losses.py` |
| Greedy confidence-ordered global merge | §3.9 | `inference.py` |

## Run the tests

```bash
~/.venvs/ff3d/bin/python satv2/tests/test_ptv3_forward.py
~/.venvs/ff3d/bin/python satv2/tests/test_model_forward.py
~/.venvs/ff3d/bin/python satv2/tests/test_overfit.py
```

## Verified results (this machine, RTX 5090 Laptop)

- **Backbone forward**: 4096 pts → correct per-voxel features.
- **Full model forward + loss + backward**: shapes correct, gradients flow.
- **Full Table A.5 config**: **103.1 M parameters**, forward runs (400 queries).
- **Overfit test**: loss **27.29 → 0.010**, semantic acc **99.8 %**,
  **5/5 GT trees recovered (IoU ≥ 0.5)**, exactly 5 instances accepted.
- **Real-tile inference**: 50 k points from a real LAS tile in **4.3 s**
  (random weights — confirms scale + I/O, not accuracy).

## Limits / honest caveats

1. **No pretrained weights.** The paper releases weights + FOR-instance v3
   *upon acceptance*; neither is public yet. This model starts from random
   weights, so it must be trained to do anything useful on real forests.
2. **Training data.** ~70 % of the paper's F1 gain came from the v3 dataset
   (427 scenes / 26 496 trees), which is not public. FOR-instance **v2** is
   public (Zenodo) and is the realistic starting point.
3. **Memory.** The full PTv3-Large used **~14 GB at 50 k points**; a full
   650 k-point crop will not fit in 24 GB. The paper benchmarks on A100 80 GB.
   For this GPU: smaller crops, a reduced config, or gradient checkpointing.
4. **Compute.** 1000 epochs at effective batch 24 on a single laptop GPU is a
   long train (days+). The overfit test validates correctness, not benchmark
   accuracy.

## Next steps to real accuracy

1. Download FOR-instance v2 (public), build a Pointcept-style data loader
   (cylinder crops + semantic/instance labels).
2. Train the full config (or a memory-fitting variant) with the curriculum
   ISA warm-up (τ = 30 epochs) and the paper's AdamW / one-cycle schedule.
3. Evaluate with the paper's protocol (IoU 0.5; precision/recall/F1/coverage).
4. Plug trained weights into `inference.py` and the existing cylinder/canvas
   merge pipeline (already largely shared with ForestFormer3D).