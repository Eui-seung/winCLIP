"""Foreground masks and background false-positive analysis for WinCLIP.

Step 1 (analysis): locate the peak of each few-shot anomaly map and check
whether it falls on the background, so "WinCLIP fires on the background" can
be reported as a number instead of a qualitative observation.

Step 2 (upper bound): suppress the anomaly map on background patches with a
cheap foreground mask (Otsu, or precomputed masks from e.g. rembg/SAM) and
measure how much image-level AUROC can improve.

Everything here works on numpy arrays only, mirroring the dataset's geometry:
non-square images are split into the same tiles as ``mvtec_dataset`` and every
tile is resized to 240x240, i.e. a 15x15 grid of 16px ViT patches.
"""
import os

import cv2
import numpy as np
from PIL import Image

IMAGE_SIZE = 240
GRID = 15
PATCH = IMAGE_SIZE // GRID


def tile_boxes(size, stride_ratio=0.8):
    """Crop boxes used by ``mvtec_dataset.tile_image`` for a PIL ``size``.

    Square images yield one box covering the whole image.
    """
    width, height = size
    if width == height:
        return [(0, 0, width, height)]
    shorter_edge, larger_edge = min(width, height), max(width, height)
    tile_size = shorter_edge
    stride = int(tile_size * stride_ratio)
    boxes = []
    for x in range(0, larger_edge, stride):
        if x + tile_size >= larger_edge:
            boxes.append((larger_edge - tile_size, 0, larger_edge, tile_size))
        else:
            boxes.append((x, 0, x + tile_size, tile_size))
    return boxes


def _tiles(pil_image, resample):
    return [np.asarray(pil_image.crop(box).resize((IMAGE_SIZE, IMAGE_SIZE), resample))
            for box in tile_boxes(pil_image.size)]


def otsu_foreground(gray):
    """Binary foreground mask (bool, HxW) from a grayscale uint8 image.

    Otsu splits the image into two intensity classes; the class covering most
    of the image border is taken as background. Holes inside the object are
    filled so dark/bright object interiors are not marked as background.
    """
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([binary[:4].ravel(), binary[-4:].ravel(),
                             binary[:, :4].ravel(), binary[:, -4:].ravel()])
    foreground = (binary == 0) if border.mean() > 0.5 else (binary == 1)
    foreground = foreground.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel)
    # Fill holes: background is whatever is reachable from the image border.
    h, w = foreground.shape
    flood = np.zeros((h + 2, w + 2), np.uint8)
    flood[1:-1, 1:-1] = foreground
    cv2.floodFill(flood, None, (0, 0), 2)
    return flood[1:-1, 1:-1] != 2


def grid_fraction(mask):
    """Fraction of foreground pixels in each 16x16 patch -> GRIDxGRID float."""
    mask = np.asarray(mask, dtype=np.float32)
    return mask.reshape(GRID, PATCH, GRID, PATCH).mean(axis=(1, 3))


def suppression_grid(fraction, dilate=1, min_fraction=0.1, full_ratio=0.9):
    """Patch-level foreground weight (0/1) used to suppress the anomaly map.

    A patch counts as foreground if at least ``min_fraction`` of it is object;
    the mask is then dilated by ``dilate`` patches to protect defects on the
    object boundary. If almost the whole tile is foreground (textures), the
    mask is disabled (all ones).
    """
    grid = (fraction >= min_fraction).astype(np.uint8)
    if dilate > 0:
        kernel = np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8)
        grid = cv2.dilate(grid, kernel)
    if grid.mean() >= full_ratio:
        grid[:] = 1
    return grid.astype(np.float32)


class ForegroundProvider:
    """Builds per-tile foreground fractions for a test image.

    ``mask_dir`` (optional) holds precomputed binary masks laid out like the
    dataset, e.g. ``<mask_dir>/bottle/test/broken_large/000.png``; any image
    without one falls back to Otsu.
    """

    def __init__(self, data_dir, mask_dir=None, disabled=False):
        self.data_dir = data_dir
        self.mask_dir = mask_dir
        self.disabled = disabled
        self.external_hits = 0
        self.otsu_fallbacks = 0

    def _external_mask(self, image_path):
        if not self.mask_dir:
            return None
        relative = os.path.relpath(image_path, self.data_dir)
        candidate = os.path.join(self.mask_dir, os.path.splitext(relative)[0] + '.png')
        if not os.path.isfile(candidate):
            return None
        return Image.open(candidate).convert('L')

    def fractions(self, image_path):
        """List of GRIDxGRID foreground fractions, one per tile."""
        image = Image.open(image_path).convert('RGB')
        n_tiles = len(tile_boxes(image.size))
        if self.disabled:
            return [np.ones((GRID, GRID), np.float32)] * n_tiles
        external = self._external_mask(image_path)
        if external is not None:
            self.external_hits += 1
            return [grid_fraction(tile > 127) for tile in _tiles(external, Image.NEAREST)]
        self.otsu_fallbacks += 1
        gray_tiles = _tiles(image.convert('L'), Image.BILINEAR)
        return [grid_fraction(otsu_foreground(tile)) for tile in gray_tiles]


def gt_fractions(mask_path, image_path):
    """Per-tile GRIDxGRID ground-truth defect fractions (zeros for normals)."""
    image_size = Image.open(image_path).size
    n_tiles = len(tile_boxes(image_size))
    if mask_path is None:
        return [np.zeros((GRID, GRID), np.float32)] * n_tiles
    mask = Image.open(mask_path).convert('L')
    if mask.size != image_size:
        mask = mask.resize(image_size, Image.NEAREST)
    return [grid_fraction(tile > 0) for tile in _tiles(mask, Image.NEAREST)]


def masked_score(tile_maps, weights):
    """Image score as in WinCLIP (mean over tiles of the map maximum)."""
    return float(np.mean([np.max(m * w) for m, w in zip(tile_maps, weights)]))


def peak_info(tile_maps, fg_fractions, gt_fracs):
    """Where the strongest response is and what lies under it."""
    tile = int(np.argmax([m.max() for m in tile_maps]))
    row, col = np.unravel_index(int(np.argmax(tile_maps[tile])), tile_maps[tile].shape)
    fg = float(fg_fractions[tile][row, col])
    return {
        'peak_tile': tile,
        'peak_row': int(row),
        'peak_col': int(col),
        'peak_fg_fraction': fg,
        'peak_in_background': int(fg < 0.5),
        'peak_hits_gt': int(gt_fracs[tile][row, col] > 0),
        'tile_fg_ratio': float(np.mean([(f >= 0.5).mean() for f in fg_fractions])),
    }


def best_f1_threshold(gt, scores):
    """F1-max over the same threshold grid as main.py; returns (f1, threshold)."""
    gt = np.asarray(gt).astype(int).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    best_f1, best_threshold = 0.0, 0.5
    for threshold in np.arange(0, 1, 0.01):
        pred = scores > threshold
        tp = int(np.sum(pred & (gt == 1)))
        fp = int(np.sum(pred & (gt == 0)))
        fn = int(np.sum(~pred & (gt == 1)))
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best_f1:
            best_f1, best_threshold = f1, float(threshold)
    return best_f1, best_threshold


def background_summary(rows, threshold):
    """Step-1 numbers: how often the anomaly-map peak sits on background."""
    def rate(subset, key):
        values = [r[key] for r in subset]
        return float(np.mean(values)) if values else float('nan')

    normals = [r for r in rows if r['gt'] == 0]
    anomalies = [r for r in rows if r['gt'] == 1]
    false_pos = [r for r in normals if r['score'] > threshold]
    top_k = max(1, int(round(0.1 * len(normals))))
    hardest_normals = sorted(normals, key=lambda r: r['score'], reverse=True)[:top_k]
    return {
        'f1_threshold': threshold,
        'n_normal': len(normals),
        'n_anomaly': len(anomalies),
        'n_fp': len(false_pos),
        'fp_peak_bg_rate': rate(false_pos, 'peak_in_background'),
        'top10pct_normal_peak_bg_rate': rate(hardest_normals, 'peak_in_background'),
        'normal_peak_bg_rate': rate(normals, 'peak_in_background'),
        'anomaly_peak_bg_rate': rate(anomalies, 'peak_in_background'),
        'anomaly_peak_hits_gt_rate': rate(anomalies, 'peak_hits_gt'),
        'mean_fg_ratio': rate(rows, 'tile_fg_ratio'),
    }


def save_mask_example(image_path, tile_maps, fg_fractions, weights, out_path):
    """Sanity-check figure: first tile, its foreground and suppressed map."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    image = Image.open(image_path).convert('RGB')
    tile = _tiles(image, Image.BICUBIC)[0]
    up = lambda a: cv2.resize(np.asarray(a, np.float32), (IMAGE_SIZE, IMAGE_SIZE),
                              interpolation=cv2.INTER_NEAREST)
    panels = [('Input (tile 0)', None), ('Foreground fraction', up(fg_fractions[0])),
              ('Anomaly map', up(tile_maps[0])), ('Suppressed map', up(tile_maps[0] * weights[0]))]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, (title, overlay) in zip(axes, panels):
        ax.imshow(tile)
        if overlay is not None:
            ax.imshow(overlay, cmap='jet', alpha=0.5)
        ax.set_title(title)
        ax.axis('off')
    fig.suptitle(os.path.basename(image_path))
    fig.tight_layout()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
