import torch
from PIL import Image
import open_clip
from tqdm import tqdm
import numpy as np
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, f1_score
from binary_focal_loss import BinaryFocalLoss
from open_clip.model import get_cast_dtype
from open_clip.utils.env import checkpoint_pathmgr as pathmgr
import json
import sys
import os
import math
import argparse
from pathlib import Path
import cv2
import csv

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ['CUDA_VISIBLE_DEVICES'] = "0"
from datasets.mvtec_dataset import (mvtec_dataset, DATASET_CLASSES, DATASET_DIRS,
                                    TEXTURE_CLASSES, prompt_name)
import fg_analysis as fga

state_level = {
               "normal":["{}", "flawless {}", "perfect {}", "unblemished {}",
                         "{} without flaw", "{} without defect", "{} without damage"],
                "anomaly":["damaged {}", "{} with flaw", "{} with defect", "{} with damage"]
}
template_level = [
                  "a cropped photo of the {}.",
                  "a cropped photo of a {}.",
                  "a close-up photo of a {}.",
                  "a close-up photo of the {}.",
                  "a bright photo of a {}.",
                  "a bright photo of the {}.",
                  "a dark photo of a {}.",
                  "a dark photo of the {}.",
                  "a jpeg corrupted photo of a {}.",
                  "a jpeg corrupted photo of the {}.",
                  "a blurry photo of the {}.",
                  "a blurry photo of a {}.",
                  "a photo of the {}.",
                  "a photo of a {}.",
                  "a photo of a small {}.",
                  "a photo of the small {}.",
                  "a photo of a large {}.",
                  "a photo of the large {}.",
                  "a photo of a {} for visual inspection.",
                  "a photo of the {} for visual inspection.",
                  "a photo of a {} for anomaly detection.",
                  "a photo of the {} for anomaly detection."
]

def get_texts(obj_name):
    normal_states = [s.format(obj_name) for s in state_level["normal"]]
    anomaly_states = [s.format(obj_name) for s in state_level["anomaly"]]

    normal_texts = [t.format(state) for state in normal_states for t in template_level]
    anomaly_texts = [t.format(state) for state in anomaly_states for t in template_level]

    return normal_texts, anomaly_texts


def _normal_candidate_paths(data_dir, obj_type):
    if obj_type == 'all':
        raise ValueError('Few-shot reference selection requires one class, not --class-name all.')
    candidate_dir = Path(data_dir) / obj_type / 'train' / 'good'
    paths = sorted(str(path) for path in candidate_dir.glob('*.*') if path.is_file())
    if not paths:
        raise FileNotFoundError(f'No normal training images found in {candidate_dir}')
    return paths


def _image_global_embedding(model, transformed_image, device):
    # Dataset preprocessing can return multiple tiles for non-square images.
    tiles = transformed_image if isinstance(transformed_image, list) else [transformed_image]
    tile_features = []
    for tile in tiles:
        batch = tile.unsqueeze(0).to(device=device)
        _, _, global_features = model.encode_image(batch)
        tile_features.append(F.normalize(global_features.float(), dim=-1))
    return F.normalize(torch.cat(tile_features, dim=0).mean(dim=0), dim=0)


def _select_few_shot_references(model, dataset, candidate_paths, shot, mode, seed, device):
    count = min(shot, len(candidate_paths))
    if count < shot:
        print(f'Warning: requested {shot} shots, but only {count} normal candidates exist.')
    if mode == 'random':
        indices = np.random.RandomState(seed).choice(len(candidate_paths), count, replace=False)
        return [candidate_paths[int(index)] for index in indices]
    if mode != 'diverse':
        raise ValueError(f'Unknown few-shot selection mode: {mode}')

    embeddings = []
    with torch.inference_mode():
        for path in tqdm(candidate_paths, desc='Embed normal candidates'):
            transformed = dataset.transform_image(path, dataset.preprocess)
            embeddings.append(_image_global_embedding(model, transformed, device))
    embeddings = torch.stack(embeddings)
    similarities = embeddings @ embeddings.T

    # Seed the selection reproducibly, then repeatedly pick the candidate
    # least similar to its nearest selected neighbor (farthest-first).
    rng = np.random.RandomState(seed)
    selected = [int(rng.randint(len(candidate_paths)))]
    min_similarity = similarities[selected[0]].clone()
    while len(selected) < count:
        min_similarity[selected] = 1.0
        next_index = int(torch.argmin(min_similarity).item())
        selected.append(next_index)
        min_similarity = torch.minimum(min_similarity, similarities[next_index])
    return [candidate_paths[index] for index in selected]

REF_CHECK_SEED = 0  # fixed, so every reference choice is judged on the same held-out set


def _held_out_normal_paths(candidate_paths, ref_paths, count):
    """Normal train images used to judge the references, never a reference itself.

    The candidates are shuffled with a fixed seed and the first ``count``
    non-references are taken, so runs with different references share
    (almost) the same held-out set and their scores are comparable.
    """
    if count <= 0:
        return []
    excluded = {os.path.normcase(os.path.abspath(path)) for path in ref_paths}
    order = np.random.RandomState(REF_CHECK_SEED).permutation(len(candidate_paths))
    held_out = [candidate_paths[int(index)] for index in order
                if os.path.normcase(os.path.abspath(candidate_paths[int(index)])) not in excluded]
    if len(held_out) < count:
        print(f'Warning: requested {count} held-out normals, but only {len(held_out)} exist.')
    return held_out[:count]


def _text_score(model, image, text_features, device):
    """Zero-shot text anomaly probability; a tiled image averages its tiles."""
    tiles = image if isinstance(image, list) else [image]
    probs = []
    for tile in tiles:
        _, _, image_features = model.encode_image(tile.to(device=device))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        probs.append((100.0 * image_features @ text_features.T).softmax(dim=-1)[0, 1].cpu().numpy())
    return sum(probs) / len(probs)


def _reference_check(model, dataset, held_out_paths, text_features, device):
    """Visual and text scores of held-out normal train images (labels unused).

    The visual score judges the references: a reference that represents the
    normal class well gives these normal images low anomaly scores. Both
    scores also calibrate --fusion zscore. Inputs are batched exactly like the
    evaluation DataLoader (batch size 1) and go through the same code path,
    including --ref-augment.
    """
    collate = torch.utils.data.default_collate
    transform = dataset.preprocess if dataset.preprocess is not None else dataset.pre_transform
    refs = [collate([dataset.transform_image(path, transform)]) for path in dataset.ref_paths]
    rows = []
    for path in tqdm(held_out_paths, desc='Reference check'):
        query = collate([dataset.transform_image(path, transform)])
        vis_score = float(model.forward(image=[query] + refs))
        text_score = float(_text_score(model, query, text_features, device))
        rows.append({'image': path, 'vis_score': vis_score, 'text_score': text_score})
    return rows


def _loo_calibration(model, dataset, text_features, device):
    """Leave-one-out scores of the k few-shot references themselves (k >= 2).

    Each reference is scored against a memory of the other k - 1 references,
    so the calibration uses exactly the k normal images WinCLIP k-shot already
    uses: no extra train images and no test statistics. Inputs go through the
    same code path as the evaluation (including --ref-augment). The memory has
    k - 1 images instead of k, so these visual scores lean slightly high.
    """
    collate = torch.utils.data.default_collate
    transform = dataset.preprocess if dataset.preprocess is not None else dataset.pre_transform
    refs = [collate([dataset.transform_image(path, transform)]) for path in dataset.ref_paths]
    if len(refs) < 2:
        raise ValueError('--fusion zscore-loo needs at least 2 references: use --shot >= 2.')
    rows = []
    for i, path in enumerate(dataset.ref_paths):
        memory = refs[:i] + refs[i + 1:]
        vis_score = float(model.forward(image=[refs[i]] + memory))
        text_score = float(_text_score(model, refs[i], text_features, device))
        rows.append({'image': path, 'vis_score': vis_score, 'text_score': text_score})
    return rows


# mean: WinCLIP. zscore: calibrated on --ref-check held-out normal train images
# (extra images). zscore-loo: calibrated leave-one-out on the k references.
FUSION_MODES = ('mean', 'zscore', 'zscore-loo')
ZSCORE_MIN_STD = 1e-6  # guards a branch whose normal scores are (almost) constant


def _normal_stats(rows, key):
    """Mean and std of one branch's scores on normal calibration images."""
    values = np.array([row[key] for row in rows], dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 2:
        raise ValueError(f'z-score fusion needs at least 2 finite normal {key} values.')
    return float(values.mean()), max(float(values.std()), ZSCORE_MIN_STD)


def _calib_stats(rows):
    vis_mean, vis_std = _normal_stats(rows, 'vis_score')
    text_mean, text_std = _normal_stats(rows, 'text_score')
    return {'vis_mean': vis_mean, 'vis_std': vis_std, 'text_mean': text_mean, 'text_std': text_std}


def _fuse(vis, text, mode, stats=None):
    """Image score from the visual and text branches.

    mean:   WinCLIP's (vis + text) / 2.
    zscore / zscore-loo: each branch is expressed in standard deviations above
            its own mean on normal calibration images (``stats``), then
            averaged. A branch whose normal scores spread widely (an
            unreliable one) is shrunk.
    A non-finite visual score falls back to the text branch alone.
    """
    vis, text = float(vis), float(text)
    if mode == 'mean':
        score = (vis + text) / 2
        return 0.0 if math.isinf(score) else score
    z_text = (text - stats['text_mean']) / stats['text_std']
    if not math.isfinite(vis):
        return z_text
    return ((vis - stats['vis_mean']) / stats['vis_std'] + z_text) / 2


def load_model():
    device = torch.cuda.current_device()

    cf = './open_clip/model_configs/ViT-B-16-plus-240.json'
    with open(cf, 'r') as f:
        model_cfg = json.load(f)
    embed_dim = model_cfg["embed_dim"]
    vision_cfg = model_cfg["vision_cfg"]
    text_cfg = model_cfg["text_cfg"]
    cast_dtype = get_cast_dtype('fp32')
    quick_gelu = False

    model = open_clip.model.WinCLIP(embed_dim, vision_cfg, text_cfg, quick_gelu, cast_dtype=cast_dtype)
    model = model.cuda(device=device)

    with pathmgr.open("./vit_b_16_plus_240-laion400m_e31-8fb26589.pt", "rb") as f:
        checkpoint = torch.load(f, map_location="cpu")

    model.load_state_dict(checkpoint, strict=False)
    model.eval()
    return model


def _metrics(gt_list, score_list):
    auroc = roc_auc_score(gt_list, score_list)
    precision, recall, _ = precision_recall_curve(gt_list, score_list)
    aupr = auc(recall, precision)
    f1_max = 0
    for threshold in np.arange(0, 1, 0.01):
        y_pred = (np.asarray(score_list) > threshold).astype(int)
        f1 = f1_score(gt_list, y_pred)
        if f1 > f1_max:
            f1_max = f1
    return auroc, aupr, f1_max


def _write_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8-sig') as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run(config, model=None):
    # load model, preprocessor and tokenizer
    device = torch.cuda.current_device()
    tokenizer = open_clip.get_tokenizer('ViT-B-16-plus-240')
    _, _, preprocess = open_clip.create_model_and_transforms('ViT-B-16-plus-240')
    if model is None:
        model = load_model()

    # load dataset
    obj_type = config['obj_type']
    shot = config["shot"]
    # Construct preprocessing once, then choose references only from train/good.
    dataset = mvtec_dataset(
        config, config["data_dir"], mode='test', shot=shot,
        preprocess=preprocess, ref_paths=[] if shot > 0 else None,
    )
    if shot > 0:
        candidates = _normal_candidate_paths(config['data_dir'], obj_type)
        dataset.ref_paths = _select_few_shot_references(
            model, dataset, candidates, shot,
            config.get('few_shot_selection', 'random'),
            config.get('selection_seed', 10), device,
        )
        dataset._ref_cache = None
        print(f"Few-shot selection ({config.get('few_shot_selection', 'random')}):")
        for reference_path in dataset.ref_paths:
            print(f'  {reference_path}')
    # Geometric variants of the references are added inside model.forward.
    model.ref_augment = config.get('ref_augment', 'none')
    if shot > 0 and model.ref_augment != 'none':
        print(f'Reference augmentation: {model.ref_augment}')

    dataloader = DataLoader(dataset=dataset, batch_size=1, num_workers=8, shuffle=False)

    # load text template
    normal_texts, anomaly_texts = get_texts(prompt_name(obj_type))

    # Prompt features are constant for every image of this object category.
    with torch.inference_mode():
        pos_tokens = tokenizer(normal_texts).to(device)
        neg_tokens = tokenizer(anomaly_texts).to(device)
        pos_features = F.normalize(model.encode_text(pos_tokens), dim=-1).mean(dim=0, keepdim=True)
        neg_features = F.normalize(model.encode_text(neg_tokens), dim=-1).mean(dim=0, keepdim=True)
        text_features = F.normalize(torch.cat([pos_features, neg_features], dim=0), dim=-1)

    # Normal calibration images for z-score fusion (labels unused):
    #   zscore:     held-out normal train images (--ref-check N), also the
    #               reference reliability diagnostic;
    #   zscore-loo: the k references themselves, leave-one-out (shot >= 2).
    fusion = config.get('fusion', 'mean')
    ref_check_n = config.get('ref_check', 0)
    if shot > 0 and fusion == 'zscore' and ref_check_n <= 0:
        raise ValueError('--fusion zscore needs held-out normal images: set --ref-check N.')
    if shot > 0 and fusion == 'zscore-loo' and len(dataset.ref_paths) < 2:
        raise ValueError('--fusion zscore-loo needs at least 2 references: use --shot >= 2.')
    ref_check_rows = []
    loo_rows = []
    calib = {}  # fusion mode -> normal stats
    if shot > 0 and ref_check_n > 0:
        held_out = _held_out_normal_paths(candidates, dataset.ref_paths, ref_check_n)
        with torch.inference_mode():
            ref_check_rows = _reference_check(model, dataset, held_out, text_features, device)
        calib['zscore'] = _calib_stats(ref_check_rows)
    if shot > 0 and len(dataset.ref_paths) >= 2:
        # Costs k extra forward passes; always computed for k >= 2 so every
        # k-shot run also stores the paired zscore-loo AUROC.
        with torch.inference_mode():
            loo_rows = _loo_calibration(model, dataset, text_features, device)
        calib['zscore-loo'] = _calib_stats(loo_rows)
    if shot == 0 and fusion != 'mean':
        print('Zero-shot run: --fusion ignored (text score only).')
    fusion_stats = calib.get(fusion)

    score_list = []
    gt_list = []
    vis_list = []   # few-shot visual score per test image
    text_list = []  # zero-shot text score per test image
    path_list = []  # test image path, in evaluation order
    if config.get('visualize_failures'):
        if shot <= 0:
            raise ValueError('Qualitative visualizations require --shot >= 1.')
        for name in ('qualitative_results_1', 'qualitative_results_2', 'false_positive', 'false_negative'):
            os.makedirs(os.path.join(config['output_dir'], name), exist_ok=True)
        prediction_rows = []

    # Step 1 (background analysis) / Step 2 (foreground-mask upper bound).
    analyze = config.get('analyze_background', False)
    fg_mode = config.get('fg_mask', 'none')
    use_fg = analyze or fg_mode != 'none'
    alphas = list(config.get('fg_alpha', [])) if fg_mode != 'none' else []
    if use_fg:
        if shot <= 0:
            raise ValueError('--analyze-background / --fg-mask need few-shot maps: use --shot >= 1.')
        fg_disabled = config.get('fg_skip_textures', True) and obj_type in TEXTURE_CLASSES
        if fg_disabled:
            print(f'{obj_type} is a texture class: foreground mask disabled (whole image = object).')
        fg_provider = fga.ForegroundProvider(config['data_dir'], config.get('fg_mask_dir'),
                                             disabled=fg_disabled)
        analysis_dir = config['analysis_dir']
        examples_dir = os.path.join(analysis_dir, 'fg_examples')
        os.makedirs(examples_dir, exist_ok=True)
        analysis_rows = []
        masked_scores = {alpha: [] for alpha in alphas}
        n_examples = config.get('save_fg_examples', 0)
        example_alpha = alphas[0] if alphas else 0.0
    for data in tqdm(dataloader, desc="Eval: ", total=len(dataloader)):
        image, ref_list, mask, has_anomaly, indice = data

        if not isinstance(image, list):
            image = image.to(device=device)
        text_probs = _text_score(model, image, text_features, device)

        anomaly_map = None
        if shot == 0:
            # zero-shot classification score
            score = text_probs
            score_list.append(score)
            gt_list.append(has_anomaly[0].numpy())
        else:
            # few-shot classification score
            img = []
            img.append(image)
            for i in ref_list:
                img.append(i)

            # Obtain the localization map for the qualitative panels on every sample.
            vis_probs, anomaly_map, tile_maps = model.forward(image=img, return_tile_maps=True)
            score = _fuse(vis_probs, text_probs, fusion if shot > 0 else 'mean', fusion_stats)
            vis_list.append(float(vis_probs))
            text_list.append(float(text_probs))
            path_list.append(dataset.img_paths[int(indice[0].item())])
            score_list.append(score)
            gt_list.append(has_anomaly[0].numpy())

            if use_fg:
                sample_index = int(indice[0].item())
                image_path = dataset.img_paths[sample_index]
                tile_maps = [m.squeeze().float().cpu().numpy() for m in tile_maps]
                fg_fracs = fg_provider.fractions(image_path)
                gt_fracs = fga.gt_fractions(dataset.mask_path(image_path), image_path)
                row = {'index': sample_index, 'image': image_path,
                       'gt': int(has_anomaly[0].item()), 'score': float(score),
                       'vis_score': float(vis_probs), 'text_score': float(text_probs)}
                row.update(fga.peak_info(tile_maps, fg_fracs, gt_fracs))
                support = [fga.suppression_grid(f, dilate=config.get('fg_dilate', 1))
                           for f in fg_fracs]
                for alpha in alphas:
                    weights = [alpha + (1 - alpha) * g for g in support]
                    masked = (fga.masked_score(tile_maps, weights) + float(text_probs)) / 2
                    masked = 0.0 if math.isinf(masked) else masked
                    masked_scores[alpha].append(masked)
                    row[f'score_fg_alpha{alpha:g}'] = masked
                analysis_rows.append(row)
                if len(analysis_rows) <= n_examples:
                    weights = [example_alpha + (1 - example_alpha) * g for g in support]
                    fga.save_mask_example(image_path, tile_maps, fg_fracs, weights,
                                          os.path.join(examples_dir, f'{sample_index:05d}.png'))

        if config.get('visualize_failures'):
            gt = int(has_anomaly[0].item())
            threshold = config.get('failure_threshold', 0.5)
            score_value = float(score)
            predicted = int(score_value >= threshold)
            sample_index = int(indice[0].item())
            image_path = dataset.img_paths[sample_index]
            gt_mask = mask[0, 0].cpu().numpy()
            prediction_rows.append({
                'index': sample_index, 'image': image_path, 'ground_truth': gt,
                'score': score_value, 'threshold': threshold, 'prediction': predicted,
                'result': 'TP' if gt == 1 and predicted == 1 else
                          'TN' if gt == 0 and predicted == 0 else
                          'FP' if predicted == 1 else 'FN',
            })
            _save_qualitative_result(
                image_path, gt_mask, anomaly_map, score_value, gt, predicted,
                config['output_dir'], sample_index, threshold,
            )
            if predicted != gt:
                failure_dir = 'false_positive' if predicted == 1 else 'false_negative'
                _save_failure_visualization(
                    image_path, gt_mask, anomaly_map, score_value, gt, predicted,
                    os.path.join(config['output_dir'], failure_dir), sample_index, threshold,
                )

    if config.get('visualize_failures'):
        with open(os.path.join(config['output_dir'], 'predictions.csv'), 'w', newline='', encoding='utf-8-sig') as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=prediction_rows[0].keys())
            writer.writeheader()
            writer.writerows(prediction_rows)

    auroc, aupr, f1_max = _metrics(gt_list, score_list)

    extra = {}
    if shot > 0:
        extra['references'] = ';'.join(os.path.basename(path) for path in dataset.ref_paths)
        # Branch-wise AUROC: how much each half of the fused score contributes.
        finite = [i for i, v in enumerate(vis_list) if math.isfinite(v)]
        if len(finite) < len(vis_list):
            print(f'Warning: {len(vis_list) - len(finite)} non-finite visual scores skipped.')
        extra['auroc_visual'] = roc_auc_score([gt_list[i] for i in finite], [vis_list[i] for i in finite])
        extra['auroc_text'] = roc_auc_score(gt_list, text_list)
    if shot > 0 and config.get('analysis_dir'):
        # Per-image branch scores, so other fusions can be evaluated offline.
        os.makedirs(config['analysis_dir'], exist_ok=True)
        _write_csv(os.path.join(config['analysis_dir'], 'scores.csv'),
                   [{'image': path_list[i], 'gt': int(np.asarray(gt_list[i]).reshape(-1)[0]),
                     'vis_score': vis_list[i], 'text_score': text_list[i]}
                    for i in range(len(gt_list))])
    if calib:
        extra['fusion'] = fusion
        # calib_* : held-out (zscore) stats; loo_* : leave-one-out (zscore-loo) stats.
        for mode, prefix in (('zscore', 'calib'), ('zscore-loo', 'loo')):
            if mode in calib:
                extra.update({f'{prefix}_{key}': value for key, value in calib[mode].items()})
        extra['auroc_fusion_mean'] = roc_auc_score(gt_list, [_fuse(v, t, 'mean') for v, t in
                                                             zip(vis_list, text_list)])
        parts = [f"text {extra['auroc_text']:.4f}", f"mean {extra['auroc_fusion_mean']:.4f}"]
        for mode, stats in calib.items():
            key = 'auroc_fusion_' + mode.replace('-', '_')
            extra[key] = roc_auc_score(gt_list, [_fuse(v, t, mode, stats)
                                                 for v, t in zip(vis_list, text_list)])
            parts.append(f'{mode} {extra[key]:.4f} (normal std vis {stats["vis_std"]:.4f} / '
                         f'text {stats["text_std"]:.4f})')
        print(f"[Fusion] AUROC {' | '.join(parts)}; reported: {fusion}")
    if loo_rows and config.get('analysis_dir'):
        os.makedirs(config['analysis_dir'], exist_ok=True)
        _write_csv(os.path.join(config['analysis_dir'], 'loo_calib.csv'), loo_rows)
    if ref_check_rows:
        ref_scores = np.array([row['vis_score'] for row in ref_check_rows], dtype=np.float64)
        ref_scores = ref_scores[np.isfinite(ref_scores)]
        extra['ref_check_n'] = int(ref_scores.size)
        extra['ref_check_mean'] = float(ref_scores.mean()) if ref_scores.size else float('nan')
        extra['ref_check_std'] = float(ref_scores.std()) if ref_scores.size else float('nan')
        extra['ref_check_max'] = float(ref_scores.max()) if ref_scores.size else float('nan')
        os.makedirs(config['analysis_dir'], exist_ok=True)
        _write_csv(os.path.join(config['analysis_dir'], 'ref_check.csv'), ref_check_rows)
        print(f"[Ref check] held-out normals n={extra['ref_check_n']}: "
              f"mean visual score {extra['ref_check_mean']:.4f} (std {extra['ref_check_std']:.4f}); "
              f"test AUROC visual {extra['auroc_visual']:.4f} / text {extra['auroc_text']:.4f}")
    if use_fg:
        _, threshold = fga.best_f1_threshold(gt_list, score_list)
        extra.update(fga.background_summary(analysis_rows, threshold))
        extra['fg_mask_disabled'] = int(fg_disabled)
        extra['external_masks'] = fg_provider.external_hits
        for alpha in alphas:
            m_auroc, m_aupr, m_f1 = _metrics(gt_list, masked_scores[alpha])
            extra[f'auroc_fg_alpha{alpha:g}'] = m_auroc
            extra[f'aupr_fg_alpha{alpha:g}'] = m_aupr
            extra[f'f1_fg_alpha{alpha:g}'] = m_f1
        _write_csv(os.path.join(analysis_dir, 'analysis.csv'), analysis_rows)
        print('[Step 1] peak on background: FP {fp:.1%} (n={n}), top-10% normals {top:.1%}, '
              'anomalies {an:.1%}; anomaly peak hits GT {hit:.1%}'.format(
                  fp=extra['fp_peak_bg_rate'], n=extra['n_fp'],
                  top=extra['top10pct_normal_peak_bg_rate'],
                  an=extra['anomaly_peak_bg_rate'], hit=extra['anomaly_peak_hits_gt_rate']))
        for alpha in alphas:
            print(f'[Step 2] fg mask alpha={alpha:g}: AUROC {auroc:.4f} -> '
                  f"{extra[f'auroc_fg_alpha{alpha:g}']:.4f}")

    if extra and config.get('analysis_dir'):
        # Per-class record; ref_check_report.py collects these across runs.
        os.makedirs(config['analysis_dir'], exist_ok=True)
        record = {'class': obj_type, 'shot': shot,
                  'selection': config.get('few_shot_selection', 'random'),
                  'seed': config.get('selection_seed', 10),
                  'ref_augment': config.get('ref_augment', 'none'),
                  'fusion': config.get('fusion', 'mean'),
                  'auroc': auroc, 'aupr': aupr, 'f1_max': f1_max, **extra}
        with open(os.path.join(config['analysis_dir'], 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump(record, f, indent=2)

    return gt_list, score_list, auroc, aupr, f1_max, extra


def _save_qualitative_result(image_path, gt_mask, anomaly_map, score, gt, predicted,
                             output_dir, sample_index, threshold):
    import matplotlib.pyplot as plt

    image = np.asarray(Image.open(image_path).convert('RGB'))
    heatmap = anomaly_map.squeeze().detach().float().cpu().numpy()
    heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_CUBIC)
    safe_name = os.path.splitext(os.path.basename(image_path))[0]
    label = 'anomaly' if gt else 'normal'
    status = 'correct' if gt == predicted else 'incorrect'
    stem = f'{sample_index:05d}_{safe_name}'

    # Qualitative Result 1: image-level prediction examples, grouped by GT label.
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(image)
    ax.set_title(f'GT: {label} | Pred: {"anomaly" if predicted else "normal"} ({status})\nScore={score:.4f}, threshold={threshold:.2f}')
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, 'qualitative_results_1', f'{label}_{stem}.png'), dpi=150)
    plt.close(fig)

    # Qualitative Result 2: ground-truth mask and predicted localization map.
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(image)
    axes[0].set_title('Input image')
    axes[1].imshow(gt_mask, cmap='gray', vmin=0, vmax=1)
    axes[1].set_title('Ground-truth mask')
    axes[2].imshow(image)
    axes[2].imshow(heatmap, cmap='jet', alpha=0.45)
    axes[2].set_title('WinCLIP anomaly heatmap')
    for ax in axes:
        ax.axis('off')
    fig.suptitle(f'{os.path.basename(image_path)} | GT={label} | score={score:.4f}')
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, 'qualitative_results_2', f'{stem}.png'), dpi=150)
    plt.close(fig)


def _save_failure_visualization(image_path, gt_mask, anomaly_map, score, gt, predicted,
                                output_dir, sample_index, threshold):
    import matplotlib.pyplot as plt
    image = np.asarray(Image.open(image_path).convert('RGB'))
    heatmap = anomaly_map.squeeze().detach().float().cpu().numpy()
    heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_CUBIC)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(image); axes[0].set_title('Input image')
    axes[1].imshow(gt_mask, cmap='gray', vmin=0, vmax=1); axes[1].set_title('Ground-truth mask')
    axes[2].imshow(image); axes[2].imshow(heatmap, cmap='jet', alpha=0.45); axes[2].set_title('WinCLIP anomaly heatmap')
    for ax in axes: ax.axis('off')
    gt_label = 'anomaly' if gt else 'normal'
    pred_label = 'anomaly' if predicted else 'normal'
    fig.suptitle(f'{os.path.basename(image_path)} | {"FP" if predicted else "FN"} | GT={gt_label}, Pred={pred_label}, score={score:.4f}, threshold={threshold:.2f}')
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f'{sample_index:05d}_{os.path.splitext(os.path.basename(image_path))[0]}.png'), dpi=150)
    plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluate WinCLIP on MVTec AD or VisA.')
    parser.add_argument('--dataset', choices=sorted(DATASET_CLASSES), default='mvtec',
                        help='Benchmark to evaluate (default: mvtec).')
    parser.add_argument('--dataset-root-dir', default='datasets')
    parser.add_argument('--datasetname', default=None,
                        help='Dataset folder under --dataset-root-dir. Default: '
                             + ', '.join(f'{k} -> {v}' for k, v in DATASET_DIRS.items()))
    parser.add_argument('--class-name', default=None,
                        help="One class of the chosen dataset, or 'all' (default: first class).")
    parser.add_argument('--shot', type=int, default=0)
    parser.add_argument('--few-shot-selection', choices=('random', 'diverse'), default='random',
                        help='Choose random normal references or maximize embedding diversity.')
    parser.add_argument('--selection-seed', type=int, default=10,
                        help='Seed used for reproducible few-shot reference selection.')
    parser.add_argument('--ref-augment', choices=open_clip.model.WinCLIP.REF_AUGMENT_MODES,
                        default='none',
                        help='Add flipped/rotated copies of the normal references to the few-shot '
                             'memory: flip (3 views), rot (4), d4 (8). none = WinCLIP baseline.')
    parser.add_argument('--ref-check', type=int, default=0,
                        help='Score this many held-out normal train images against the chosen '
                             'references (reference reliability diagnostic; 0 = off).')
    parser.add_argument('--fusion', choices=FUSION_MODES, default='mean',
                        help='How the visual and text scores are combined: mean = WinCLIP '
                             '(vis + text) / 2; zscore = standardize each by its mean/std on the '
                             '--ref-check held-out normal train images, then average; '
                             'zscore-loo = standardize on the k references themselves, '
                             'leave-one-out (needs --shot >= 2, no extra images).')
    parser.add_argument('--visualize-failures', action='store_true')
    parser.add_argument('--output-dir', default='failure_visualizations')
    # Step 1 / Step 2: background false positives and foreground-mask upper bound.
    parser.add_argument('--analyze-background', action='store_true',
                        help='Step 1: measure how often the anomaly-map peak lies on background.')
    parser.add_argument('--fg-mask', choices=('none', 'otsu'), default='none',
                        help='Step 2: suppress background in the anomaly map before scoring.')
    parser.add_argument('--fg-mask-dir', default=None,
                        help='Optional precomputed foreground masks (same layout as the dataset, '
                             '.png); images without one fall back to Otsu.')
    parser.add_argument('--fg-alpha', type=float, nargs='+', default=[0.0, 0.5],
                        help='Background weight(s): 0 = hard mask, 1 = no masking.')
    parser.add_argument('--fg-dilate', type=int, default=1,
                        help='Grow the foreground mask by this many 16px patches.')
    parser.add_argument('--fg-skip-textures', action=argparse.BooleanOptionalAction, default=True,
                        help='Disable masking on MVTec texture classes.')
    parser.add_argument('--save-fg-examples', type=int, default=8,
                        help='Mask sanity-check figures saved per class.')
    parser.add_argument('--analysis-dir', default='results')
    args = parser.parse_args()

    classes = DATASET_CLASSES[args.dataset]
    class_name = args.class_name or classes[0]
    if class_name != 'all' and class_name not in classes:
        parser.error(f"--class-name {class_name} is not a {args.dataset} class. "
                     f"Choose from: {', '.join(classes)}, all")
    class_names = classes if class_name == 'all' else [class_name]
    datasetname = args.datasetname or DATASET_DIRS[args.dataset]
    run_tag = f'shot{args.shot}_{args.few_shot_selection}_seed{args.selection_seed}'
    if args.ref_augment != 'none':
        run_tag += f'_aug-{args.ref_augment}'
    if args.fusion != 'mean':
        run_tag += f'_fusion-{args.fusion}'
    analysis_root = os.path.join(args.analysis_dir, args.dataset, run_tag)

    np.random.seed(10)
    torch.manual_seed(10)
    summary_rows = []
    with torch.no_grad(), torch.cuda.amp.autocast():
        model = load_model()
        for obj_type in class_names:
            config = {
                'dataset': args.dataset,
                'datasetname': datasetname,
                'dataset_root_dir': args.dataset_root_dir,
                'data_dir': os.path.join(args.dataset_root_dir, datasetname),
                'obj_type': obj_type,
                'shot': args.shot,
                'few_shot_selection': args.few_shot_selection,
                'selection_seed': args.selection_seed,
                'ref_augment': args.ref_augment,
                'ref_check': args.ref_check,
                'fusion': args.fusion,
                'visualize_failures': args.visualize_failures,
                'output_dir': os.path.join(args.output_dir, args.dataset, obj_type),
                'failure_threshold': 0.5,
                'analyze_background': args.analyze_background,
                'fg_mask': args.fg_mask,
                'fg_mask_dir': args.fg_mask_dir,
                'fg_alpha': args.fg_alpha,
                'fg_dilate': args.fg_dilate,
                'fg_skip_textures': args.fg_skip_textures,
                'save_fg_examples': args.save_fg_examples,
                'analysis_dir': os.path.join(analysis_root, obj_type),
            }
            gt_list, score_list, auroc, aupr, f1_max, extra = run(config, model)
            summary_rows.append({'class': obj_type, 'auroc': auroc, 'aupr': aupr,
                                 'f1_max': f1_max, **extra})
            print("Obj Type: {}, AUROC={}, AUPR={}, F1-Max={}".format(obj_type, auroc, aupr, f1_max))

    mean_row = {'class': 'mean'}
    for key in [k for k in summary_rows[0] if k != 'class']:
        if not all(isinstance(row.get(key, 0.0), (int, float, np.number)) for row in summary_rows):
            continue  # text columns such as the reference file names
        values = [float(row[key]) for row in summary_rows
                  if key in row and not np.isnan(float(row[key]))]
        mean_row[key] = float(np.mean(values)) if values else float('nan')
    print(f'[{args.dataset}] Avg auroc: {mean_row["auroc"]}')
    print(f'[{args.dataset}] Avg aupr: {mean_row["aupr"]}')
    print(f'[{args.dataset}] Avg f1-max: {mean_row["f1_max"]}')
    for alpha in (args.fg_alpha if args.fg_mask != 'none' else []):
        print(f'[{args.dataset}] Avg auroc with fg mask alpha={alpha:g}: '
              f'{mean_row[f"auroc_fg_alpha{alpha:g}"]}')
    if summary_rows:
        os.makedirs(analysis_root, exist_ok=True)
        _write_csv(os.path.join(analysis_root, 'summary.csv'), summary_rows + [mean_row])
        print(f'Per-class summary saved to {os.path.join(analysis_root, "summary.csv")}')

    print('Failure visualizations saved under: {}'.format(
        os.path.join(args.output_dir, args.dataset)) if args.visualize_failures
        else 'Failure visualization disabled.')
