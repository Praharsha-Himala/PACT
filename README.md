# PACT: Partial-Annotation Segmentation in Renal Histopathology, Evaluated Beyond the Annotations

Code for **PACT** (Partial-Annotation Class-conditioned Transformer) and for the baselines, ablations
and evaluation protocol of our study.

PACT conditions a **frozen pathology foundation-model encoder** (PLIP, CONCH or UNI) on the queried
class through a one-hot vector and **FiLM**, injects convolutional spatial priors with a **CNN adapter**
(ViT-Adapter-style spatial prior module and deformable-attention interaction blocks), and decodes with
a **lightweight Transformer decoder** (CLIPSeg-style). It predicts one binary mask per queried class, so
each training image is supervised only for the class annotated in it.

Predictions are scored in three settings: **annotated pixels**, **tissue footprint** and **whole image**.

> This repository contains code only. It does **not** include datasets, trained models or pretrained
> encoder weights; see [Pretrained encoders](#pretrained-encoders) and [Data](#data).

---

## Repository layout

```
src/
  pact.py                  PACT: encoders (PLIP / CONCH / UNI, with or without CNN adapter),
                           Transformer and CNN decoders, build_pact() factory
  ms_deform_attn.py        multi-scale deformable attention (CNN adapter)
  omniseg.py               Omni-Seg baseline (dynamic head conditioned on a one-hot class vector)
  omniseg_lunit.py         Omni-Seg with a frozen Lunit MoCo v2 ResNet-50 encoder (ablation)
  multi_head_unet.py       multi-head U-Net baseline
  conemos.py, res_conemos.py   CoNeMOS and Res-CoNeMOS baselines
  train_pact.py            trains PACT and all PACT ablations
  train_omniseg.py         trains Omni-Seg, Omni-Seg (Lunit) and the multi-head U-Net
  train_conemos.py         trains CoNeMOS and Res-CoNeMOS
  predict_neptune_pact.py  sliding-window inference on whole NEPTUNE ROIs (PACT)
  predict_neptune_cnn.py   sliding-window inference on whole NEPTUNE ROIs (CNN baselines)
  predict_cmil.py          whole-slide inference on CMIL .svs slides (all models)
  dataset.py, engine.py, loss_functions/, utils/    data loading, loss (Dice + CE), helpers
configs/
  neptune/*.cfg            main comparison on NEPTUNE
  neptune/ablations/*.cfg  ablations on NEPTUNE
  cmil/*.cfg               main comparison on CMIL
evaluation/
  evaluate_neptune.py      F1 / precision / recall, three settings
  evaluate_cmil.py         argmax label map + F1 / precision / recall, three settings
  surface_metrics.py       HD95 and mean surface distance on NEPTUNE
  size_crowding_analysis.py   structure size / crowding analysis
  aggregate_runs.py        mean ± sample standard deviation over runs
scripts/
  train.sh                 train one run of any config
  predict_neptune.sh       predict + evaluate one NEPTUNE run
```

## Installation

```bash
conda create -n pact python=3.9 -y
conda activate pact
pip install -r requirements.txt
```

A CUDA GPU is required for training (a 24 GB GPU was used; PACT-UNI uses batch size 1).
CMIL whole-slide inference also needs the [OpenSlide](https://openslide.org/) C library.

## Pretrained encoders

Weights are downloaded from their official sources and are subject to their own licences and
access conditions. They are not redistributed here.

| Encoder | Used by | How to obtain |
|---|---|---|
| PLIP (`vinid/plip`) | PACT-PLIP | downloaded automatically by `transformers` from the Hugging Face Hub |
| CONCH (`MahmoodLab/conch`) | PACT-CONCH | gated model: request access on Hugging Face, then `export HF_TOKEN=<your token>` (never commit it) |
| UNI (`MahmoodLab/UNI`) | PACT-UNI | gated model: request access, download `pytorch_model.bin` to `pretrained/UNI/pytorch_model.bin` |
| Lunit MoCo v2 ResNet-50 | Omni-Seg (Lunit) ablation | `mocov2_rn50_ep200.torch` from [lunit-io/benchmark-ssl-pathology](https://github.com/lunit-io/benchmark-ssl-pathology/releases) to `pretrained/lunit/` |

Paths are set in the configs (`encoder_checkpoint`) and can be changed there.

## Data

The datasets are not distributed with this code. Data extraction, splitting and patch extraction
are not part of this repository; prepare the data in the layout below.

**NEPTUNE**: ROIs annotated and released by Jayapandian et al. (Kidney International, 2021).
**CMIL**: renal whole-slide images of the Computational Microscopy Imaging Laboratory (CMIL), University of Florida.

The class index `k` is the folder name `k_0`:

| k | NEPTUNE | CMIL |
|---|---|---|
| 0 | distal tubules (DT) | tubules |
| 1 | glomeruli (GLOM) | glomeruli |
| 2 | proximal tubules (PT) | cortical interstitium |
| 3 | blood vessels (VES) | medullary interstitium |
| 4 | peritubular capillaries (PTC) | vessels |

```
data/NEPTUNE/
  patches/train/<k>_0/<name>.png + <name>_mask.png   512x512 patches, each annotated for class k only
  patches/val/<k>_0/...
  test/<k>_0/<roi>.png                                whole test ROIs
  test_gt/<k>_0/<roi>_mask.png                        binary ground truth of class k
  test_tissue/<k>_0/<roi>.png                         binary tissue mask of the ROI
data/CMIL/
  patches/train/<k>_0/..., patches/val/<k>_0/...      512x512 patches at 20x, one class each
  wsi/<slide>.svs                                     test whole-slide images
  test_masks/<class>/<slide>.png                      complete GT per class (any resolution,
                                                      class folder names as in src/predict_cmil.py)
  test_tissue/<slide>.png                             binary tissue mask
```

Masks are binary PNGs (0 / 255). A patch and its mask share the same name, with `_mask` appended for
the mask. We extracted patches with 25% overlap and kept NEPTUNE patches with at least 5% of
pixels in the annotated class. CMIL patch centres were sampled from each class's annotated pixels.

## Training

All configs use the settings of our experiments: 100 epochs of 250 iterations, Omni-Seg-style class image
pooling, Dice + cross-entropy with boundary pixels weighted 1.2×, and checkpoint selection on mean
validation F1. PACT uses AdamW (lr 1e-3, weight decay 1e-4) with a cosine schedule and a 10-epoch
warm-up. The baselines use SGD with Nesterov momentum 0.99 and lr 1e-3 with polynomial decay.

```bash
# bash scripts/train.sh CONFIG RUN [GPU]     (RUN 1, 2, 3 -> seeds 1234, 2234, 3234)
for run in 1 2 3; do bash scripts/train.sh configs/neptune/pact_uni.cfg $run 0; done
```

The best checkpoint is written to `runs/<dataset>/<method>/run<RUN>/best_val_f1.pth`.

## Inference and evaluation

### NEPTUNE

```bash
# predict the whole test ROIs (512 px tiles, 50% overlap), then score all settings + HD95/MSD
bash scripts/predict_neptune.sh configs/neptune/pact_uni.cfg 1 0
# -> eval/neptune/pact_uni/run1/{whole_image,tissue_footprint,annotated,surface}/summary.csv

# mean ± s.d. over the three runs
python evaluation/aggregate_runs.py eval/neptune/pact_uni/run{1,2,3}/tissue_footprint/summary.csv
```

### CMIL

```bash
python src/predict_cmil.py --model pact --config configs/cmil/pact_conch.cfg \
    --checkpoint runs/cmil/pact_conch/run1/best_val_f1.pth \
    --wsi-dir data/CMIL/wsi --slides <slide ids> --output predictions/cmil/pact_conch/run1
#   baselines: --model omniseg | multi_head_unet | conemos | resconemos  (no --config)

python evaluation/evaluate_cmil.py --pred-root predictions/cmil/pact_conch/run1 \
    --gt-dir data/CMIL/test_masks --tissue-dir data/CMIL/test_tissue \
    --output eval/cmil/pact_conch/run1
```

CMIL predictions of all classes are merged into one label per pixel: background if no class
probability exceeds 0.5, otherwise the class with the highest probability. Inference runs at 20x
(`--input-scale 2` from SVS level 1), the magnification of the training patches.

### Size and crowding analysis

```bash
python evaluation/size_crowding_analysis.py --data-root data/NEPTUNE \
    --model-a runs/neptune/pact_uni/run{1,2,3}/results \
    --model-b runs/neptune/omniseg/run{1,2,3}/results \
    --output eval/crowding/pact_uni_vs_omniseg
```

## Configs for each experiment

| Experiment | Config |
|---|---|
| Multi-head U-Net | `configs/{neptune,cmil}/multi_head_unet.cfg` |
| CoNeMOS / Res-CoNeMOS | `configs/{neptune,cmil}/conemos.cfg`, `res_conemos.cfg` |
| Omni-Seg | `configs/{neptune,cmil}/omniseg.cfg` |
| PACT-PLIP / -CONCH / -UNI | `configs/{neptune,cmil}/pact_plip.cfg`, `pact_conch.cfg`, `pact_uni.cfg` |
| Ablation: no adapter | `configs/neptune/ablations/pact_{plip,conch,uni}_no_adapter.cfg` |
| Ablation: CNN decoder (no adapter) | `configs/neptune/ablations/pact_{plip,conch,uni}_cnn_decoder.cfg` |
| Ablation: Omni-Seg, Lunit (frozen) | `configs/neptune/ablations/omniseg_lunit.cfg` |
| Ablation: PACT-PLIP, random frozen encoder | `configs/neptune/ablations/pact_plip_random_encoder.cfg` |
| Ablation: PACT-UNI, multi-class head | `configs/neptune/ablations/pact_uni_multiclass_head.cfg` |

## Acknowledgements

Funded by ANR HistoGraph \url{https://doi.org/10.67599/ANR-23-CE45-0038}; ENACT Cluster (Grants ENACT ANR-23-
IACL-0004) funded by the French program France 2030, the Région Grand Est, the
European Union; and the Interdisciplinary Thematic Institute HealthTech, as part of the ITI 2021-2028 program of the University of Strasbourg, CNRS and Inserm, which was supported by IdEx Unistra (ANR-10-IDEX-0002) and SFRI (STRAT’US project, ANR-20-SFRI-0012) within the framework of France 2030.

## License

Released under the [MIT License](LICENSE).
