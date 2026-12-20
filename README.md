# VLM_Spatial_SpaceQwen

**Phase 2 item `SpatialVLM` - S-verification (works + converges on simple data) on FL36 test images + generated left / right questions**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| SpatialVLM | M06 semantics.semantic_relation_reasoning | none here (public pretrained weights) | inference only | pass | 0.795 (1 seed) |

## Method

SpatialVLM-style model (remyxai/SpaceQwen2.5-VL-3B-Instruct, community reproduction trained on synthetic spatial VQA; NF4 4-bit, greedy) answers 'is X left of Y' questions generated from the FL36 boxes (balanced yes / no, chance 0.5). The original SpatialVLM weights are not public. Weights are not redistributed.

Paper: Chen et al., SpatialVLM, CVPR 2024 (arXiv:2401.12168); model: remyxai/SpaceQwen2.5-VL-3B-Instruct

## Results (FL36 test images, left-of questions generated from the GT boxes)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| vlm_spatialvlm_v2 | 777 | pass | left_right_acc_FL36 | 0.795 | - -> - | 0.37 | parse_rate=1.000, questions=293, peak_vram_gb=3.140 |

S verdict rule (S-infer / S-run): loads, runs on every sample with finite output, and the value is at least the job's minimum (stored in `results/<run>/result.json`); nothing is trained.

## Weights (Release v1.0)

No trained weights: the public pretrained weights named under Method are downloaded at run time and are not redistributed here.

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code
python vlm_count.py --item SpatialVLM --hf remyxai/SpaceQwen2.5-VL-3B-Instruct --task spatial --load-4bit --name vlm_spatialvlm_v2
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. The FL36 generator comes from the OD repository cloned above; the other data are named in the Results heading.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
