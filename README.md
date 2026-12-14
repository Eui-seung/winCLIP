# WinCLIP
Unofficial Implementation of CVPR'23 paper ["WinCLIP: Zero-/few-shot anomaly classification and segmentation"](https://openaccess.thecvf.com/content/CVPR2023/papers/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_Classification_and_Segmentation_CVPR_2023_paper.pdf). 

## Setup
- python >= 3.10.11
- torch >= 1.13.0
- torchvision >= 0.14.0
- scipy >= 1.10.1
- scikit-image >= 0.21.0
- numpy >= 1.24.3
- tqdm >= 4.64.0

## Device
Single NVIDIA GeForce RTX 3090

## Run
#### Step 1. Setup the Anomaly Detection dataset

Download the Anomaly Detection Dataset and convert it to MVTec AD format. (For datasets we used in the paper, we provided [the convert script](https://github.com/mala-lab/InCTRL/tree/main/datasets/preprocess)) 

The dataset folder structure should look like:

```
DATA_PATH/
    subset_1/
        train/
            good/
        test/
            good/
            defect_class_1/
            defect_class_2/
            defect_class_3/
            ...
    ...
```
#### Step 2. Quick Start

Change the values of dataset_root_dir, datasetname, shot (in [main.py](https://github.com/mala-lab/WinCLIP/blob/main/main.py)) and OBJECT_TYPE (in [mvtec_dataset.py](https://github.com/mala-lab/WinCLIP/blob/main/datasets/mvtec_dataset.py)). 
For example, if run on the category candle of visa with k=2:
```
dataset_root_dir = "/visa_anomaly_detection"
datasetname = "visa"
shot = 0

OBJECT_TYPE = ["candle"]
```
and run
```bash
python main.py --dataset-root-dir /visa_anomaly_detection --datasetname visa --class-name candle --shot 0
```

Choose the benchmark with `--dataset mvtec` (default) or `--dataset visa`. Each dataset is read
from `<--dataset-root-dir>/<folder>`, where the folder defaults to `mvtec_anomaly_detection` or
`visa_anomaly_detection` (override with `--datasetname`). `--class-name` takes one class of that
dataset (default: its first class) or `all` to evaluate every class and report the average.

```bash
python main.py --dataset mvtec --class-name all --shot 1
python main.py --dataset visa --dataset-root-dir datasets --class-name candle --shot 1
```

For few-shot evaluation, set `--shot` to the number of normal reference images. The default
`--few-shot-selection random` samples distinct images from the class's `train/good` folder.
Use `--few-shot-selection diverse` to encode all normal training candidates with the WinCLIP
image encoder, then greedily select references that are farthest from the selected set by
cosine similarity. Selection is reproducible with `--selection-seed` (default: `10`). The
selected reference paths are printed before evaluation; both selection modes use the same
WinCLIP few-shot scoring path.

Example with four diverse normal references on MVTec AD:
```bash
python main.py --dataset-root-dir datasets --datasetname mvtec_anomaly_detection --class-name bottle --shot 4 --few-shot-selection diverse --selection-seed 10
```

## Reference augmentation

With few shots, the memory holds only the poses seen in the chosen reference(s), so a normal
image whose objects are placed or oriented differently is scored as anomalous. `--ref-augment`
adds geometric copies of every reference (each tile, for non-square images) to the few-shot
memory before scoring: `flip` (+ horizontal/vertical flip, 3 views), `rot` (+ 90/180/270°,
4 views) or `d4` (all 8 flips/rotations). `none` (default) is the WinCLIP baseline. Results go to
`results/<dataset>/shot<k>_<selection>_seed<s>_aug-<mode>/summary.csv`, next to the baseline run.

Rotations only make sense for classes without a fixed orientation (e.g. VisA macaroni, capsules);
for PCBs a rotated board is not a normal sample and can hide real defects. Each view is encoded
for every test image, so `d4` costs roughly 8x the reference encoding time.

```bash
python main.py --dataset visa --class-name all --shot 1 --ref-augment flip
python main.py --dataset visa --class-name all --shot 1 --ref-augment d4
```

## Reference reliability check

In 1-shot runs the visual AUROC depends strongly on which normal image is the reference.
`--ref-check N` measures, without any test label, how well the chosen reference represents
the normal class: after selecting the references it scores `N` held-out normal **train** images
(never a reference) with the same few-shot visual path used for evaluation (including
`--ref-augment`). A high mean score means the reference makes normal images look anomalous.
The held-out set is drawn with a fixed seed, so runs with different references are judged on
the same images.

Every few-shot run now also records `auroc_visual` and `auroc_text` (each half of the fused
score) and the reference file names in `<analysis-dir>/<dataset>/<run>/<class>/summary.json`;
`--ref-check` adds `ref_check_mean/std/max` there and the per-image scores in `ref_check.csv`.

Run several reference choices per class, then test whether `ref_check_mean` predicts the
visual AUROC (negative Spearman correlation) and what picking the lowest-scoring reference gives:

```bash
for seed in 10 20 30 40 50; do
  python main.py --dataset visa --class-name pcb4 --shot 1 --selection-seed $seed --ref-check 20
done
python ref_check_report.py --results-dir results --dataset visa
```

`ref_check_report.py` writes `ref_check_runs.csv` (one row per run) and `ref_check_report.csv`
(per class: correlation, and visual/fused AUROC of the picked reference vs. the mean over the
random choices and the best choice in hindsight). Each held-out image costs about as much as
one test image.

## Normal-calibrated score fusion

WinCLIP averages the visual and text scores, `(vis + text) / 2`. When the visual branch is
unreliable for a class (e.g. pcb4 in 1-shot) this average drags the fused score below the text
score alone. `--fusion zscore` calibrates each branch on the `--ref-check` held-out normal train
images (no test label) and averages their standardized values:

```
score = ((vis - mean_vis) / std_vis + (text - mean_text) / std_text) / 2
```

A branch whose scores spread widely over normal images is shrunk; there is no per-class
hyperparameter. Every run with `--ref-check N` stores the paired comparison in `summary.json`
(`auroc_text`, `auroc_fusion_mean`, `auroc_fusion_zscore`, and the `calib_*` statistics);
`--fusion` only chooses which one is reported as `auroc` (zscore runs get a `_fusion-zscore`
folder suffix). Every few-shot run also writes `scores.csv` (per test image: gt, visual and text
score) so other fusions can be evaluated offline.

```bash
for seed in 10 20 30 40 50; do
  python main.py --dataset visa --class-name all --shot 1 --selection-seed $seed --ref-check 20
done
python fusion_report.py --results-dir results --dataset visa
```

`fusion_report.py` writes `fusion_runs.csv` and `fusion_report.csv` and checks the criterion fixed
in advance: zscore beats mean on average and no class drops by more than `--max-class-drop`
(0.01). With `--fusion zscore`, the `--analyze-background` mask scores and the
`--visualize-failures` threshold still use the mean fusion.

### Leave-one-out calibration on the k references (`--fusion zscore-loo`)

`--fusion zscore` uses extra normal train images, so a 1-shot run with `--ref-check 20` really sees
21 normal images. `--fusion zscore-loo` needs no extra image: in a k-shot run (k >= 2) each
reference is scored against a memory of the other k - 1 references (visual) and by the text
prompts (text), and these k scores give the mean/std of each branch. The run therefore uses
exactly the images WinCLIP k-shot uses, and no test statistic. The leave-one-out memory has k - 1
images, so the calibration visual scores lean slightly high.

Every run with `--shot >= 2` computes it (k extra forward passes) and stores `auroc_fusion_zscore_loo`,
the `loo_*` statistics and `loo_calib.csv`, next to the paired `auroc_fusion_mean` baseline.

```bash
for seed in 10 20 30; do
  python main.py --dataset visa --class-name all --shot 4 --selection-seed $seed --fusion zscore-loo
done
python fusion_report.py --results-dir results --dataset visa --method zscore_loo
```

For `--method zscore_loo` the criterion is a mean gain over WinCLIP's mean fusion on the same
references; pass `--max-class-drop` to also require no class to drop by more than that.

## Background false-positive analysis

Requires `--shot >= 1` (it uses the few-shot anomaly map). Results go to
`results/<dataset>/shot<k>_<selection>_seed<s>/`: a per-class `analysis.csv` (one row per test
image), `summary.json`, `fg_examples/` (mask sanity-check figures) and a `summary.csv` across classes.

**Step 1: where does the anomaly-map peak land?** `--analyze-background` reports how often the peak
lies on background (Otsu foreground mask) for false positives at the F1-max threshold, for the 10%
highest-scoring normal images, and for anomalies, plus how often anomaly peaks hit the GT defect.

**Step 2: foreground-mask upper bound.** `--fg-mask otsu` reweights background patches by
`alpha` before taking the map maximum (`0` = hard mask, `1` = no change) and reports AUROC next to the
unmasked baseline from the same run. Masks are dilated by `--fg-dilate` patches; MVTec texture classes
are left unmasked unless `--no-fg-skip-textures` is given. `--fg-mask-dir` loads precomputed masks
(e.g. from rembg/SAM; same layout as the dataset, `.png`) instead of Otsu.

```bash
python main.py --dataset mvtec --class-name all --shot 1 --analyze-background --fg-mask otsu --fg-alpha 0 0.5
python main.py --dataset visa --class-name all --shot 1 --analyze-background --fg-mask otsu --fg-alpha 0 0.5
```

## Citation

This implementation is used to produce the WinCLIP results in our [CVPR'24 InCTRL paper](https://github.com/mala-lab/InCTRL). If you find the implementation useful, we would appreciate your acknowledgement via citing the InCTRL paper:

```bibtex
@inproceedings{zhu2024toward,
  title={Toward generalist anomaly detection via in-context residual learning with few-shot sample prompts},
  author={Zhu, Jiawen and Pang, Guansong},
  booktitle={Proceedings of the IEEE/CVF conference on computer vision and pattern recognition},
  pages={17826--17836},
  year={2024}
}
```
