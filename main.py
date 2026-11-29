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
from datasets.mvtec_dataset import mvtec_dataset, OBJECT_TYPE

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

def run(config):
    # load model, preprocessor and tokenizer
    device = torch.cuda.current_device()
    tokenizer = open_clip.get_tokenizer('ViT-B-16-plus-240')
    _, _, preprocess = open_clip.create_model_and_transforms('ViT-B-16-plus-240')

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
    dataloader = DataLoader(dataset=dataset, batch_size=1, num_workers=8, shuffle=False)

    # load text template
    normal_texts, anomaly_texts = get_texts(obj_type.replace('_', " "))

    # Prompt features are constant for every image of this object category.
    with torch.inference_mode():
        pos_tokens = tokenizer(normal_texts).to(device)
        neg_tokens = tokenizer(anomaly_texts).to(device)
        pos_features = F.normalize(model.encode_text(pos_tokens), dim=-1).mean(dim=0, keepdim=True)
        neg_features = F.normalize(model.encode_text(neg_tokens), dim=-1).mean(dim=0, keepdim=True)
        text_features = F.normalize(torch.cat([pos_features, neg_features], dim=0), dim=-1)

    score_list = []
    gt_list = []
    if config.get('visualize_failures'):
        if shot <= 0:
            raise ValueError('Qualitative visualizations require --shot >= 1.')
        for name in ('qualitative_results_1', 'qualitative_results_2', 'false_positive', 'false_negative'):
            os.makedirs(os.path.join(config['output_dir'], name), exist_ok=True)
        prediction_rows = []
    for data in tqdm(dataloader, desc="Eval: ", total=len(dataloader)):
        image, ref_list, mask, has_anomaly, indice = data

        if isinstance(image, list):
            pred = []
            for i in range(len(image)):
                img = image[i]
                img = img.cuda(device=device)
                _, _, image_features = model.encode_image(img)
                image_features /= image_features.norm(dim=-1, keepdim=True)
                score = (100.0 * image_features @ text_features.T).softmax(dim=-1)
                score = score[0, 1].cpu().numpy()
                pred.append(score)
            text_probs = sum(pred) / len(pred)
        else:
            image = image.to(device=device)
            _, _, image_features = model.encode_image(image)

            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_probs = (100.0 * image_features @ text_features.T).softmax(dim=-1)
            text_probs = text_probs[0, 1].cpu().numpy()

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
            vis_probs, anomaly_map = model.forward(image=img, return_map=True)
            score = (vis_probs + text_probs)/2
            if math.isinf(score):
                score = float(0)
            score_list.append(score)
            gt_list.append(has_anomaly[0].numpy())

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

    auroc = roc_auc_score(gt_list, score_list)
    precision, recall, _ = precision_recall_curve(gt_list, score_list)
    aupr = auc(recall, precision)
    f1_max = 0
    for threshold in np.arange(0, 1, 0.01):
        y_pred = (np.asarray(score_list) > threshold).astype(int)
        f1 = f1_score(gt_list, y_pred)
        if f1 > f1_max:
            f1_max = f1

    return gt_list, score_list, auroc, aupr, f1_max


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
    parser = argparse.ArgumentParser(description='Evaluate WinCLIP and save few-shot qualitative results.')
    parser.add_argument('--dataset-root-dir', default='datasets')
    parser.add_argument('--datasetname', default='mvtec_anomaly_detection')
    parser.add_argument('--class-name', choices=OBJECT_TYPE[:-1], default='bottle')
    parser.add_argument('--shot', type=int, default=0)
    parser.add_argument('--few-shot-selection', choices=('random', 'diverse'), default='random',
                        help='Choose random normal references or maximize embedding diversity.')
    parser.add_argument('--selection-seed', type=int, default=10,
                        help='Seed used for reproducible few-shot reference selection.')
    parser.add_argument('--visualize-failures', action='store_true')
    parser.add_argument('--output-dir', default='failure_visualizations')
    args = parser.parse_args()
    np.random.seed(10)
    torch.manual_seed(10)
    dataset_root_dir = args.dataset_root_dir
    datasetname = args.datasetname
    config = {
        'datasetname': datasetname,
        'dataset_root_dir': dataset_root_dir,
        'data_dir': os.path.join(dataset_root_dir, datasetname),
        'obj_type': args.class_name,
        'shot': args.shot,
        'few_shot_selection': args.few_shot_selection,
        'selection_seed': args.selection_seed,
        'visualize_failures': args.visualize_failures,
        'output_dir': os.path.join(args.output_dir, args.class_name),
        'failure_threshold': 0.5,
    }
    all_auroc_list = []
    all_aupr_list = []
    all_f1_list = []
    all_gt_list = []    
    all_score_list = []
    with torch.no_grad(), torch.cuda.amp.autocast():
        obj_type = args.class_name
        gt_list, score_list, auroc, aupr, f1_max = run(config)
        all_auroc_list.append(auroc)
        all_aupr_list.append(aupr)
        all_f1_list.append(f1_max)
        all_gt_list += gt_list
        all_score_list += score_list
        print("Obj Type: {}, AUROC={}, AUPR={}, F1-Max={}".format(obj_type, auroc, aupr, f1_max))
    print('Avg auroc: {}'.format(np.mean(all_auroc_list)))
    print('Avg aupr: {}'.format(np.mean(all_aupr_list)))
    print('Avg f1-max: {}'.format(np.mean(all_f1_list)))

    print('Failure visualizations saved under: {}'.format(config['output_dir']) if args.visualize_failures else 'Failure visualization disabled.')
