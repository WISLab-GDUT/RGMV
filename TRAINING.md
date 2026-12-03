# Training

This repository includes the MV-Adapter-based Stage 1 and Stage 2 training runner, their configurations, and optional reliability-estimator training scripts. Dataset files, pretrained base models, and checkpoints are not included.

## Environment

Use Python 3.10 or 3.11 and install a PyTorch build matching your CUDA runtime from the [official PyTorch selector](https://pytorch.org/get-started/locally/). Then install the project and training dependencies:

```bash
pip install -r requirements.txt -r requirements-training.txt
```

The configs expect the prepared multi-view training data and metadata under one data root. Set it before training; it must contain the scene list, caption metadata, and the `texture_ortho10view_easylight_objaverse/` and `texture_rand_easylight_objaverse/` datasets in the layout expected by `mvadapter/data/multiview.py`. These datasets are not redistributed here.

```bash
export RGMV_DATA_ROOT=/path/to/prepared/data
```

## Stage 1

```bash
python launch.py \
  --config configs/geometry-guidance/train_stage1_normals_sd21.yaml \
  --train --gpu 0
```

## Stage 2

```bash
python launch.py \
  --config configs/geometry-guidance/train_stage2_joint.yaml \
  --train --gpu 0
```

To resume a Lightning checkpoint, add `--resume path/to/checkpoint.ckpt`. The configs use the pretrained model identifiers declared in their YAML files; review the upstream model cards and license terms before downloading or using those weights.

## Learned reliability estimator (optional)

The scripts `scripts/train_reliability_estimator.py`, `scripts/train_reliability_estimator_v2.py`, and `scripts/train_reliability_classifier.py` train the reliability module from precomputed cache directories. The cache data is not included. For example:

```bash
python scripts/train_reliability_estimator.py \
  --cache_dir outputs/rgmv2_learned_reliability/cache \
  --output_dir outputs/rgmv2_learned_reliability/train
```

Do not commit dataset contents, model checkpoints, or generated outputs.
