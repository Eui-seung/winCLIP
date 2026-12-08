import torch
import glob
from pathlib import Path
import numpy as np
import cv2
from collections import OrderedDict
import os
import math
import glob
import yaml
import scipy.io as sio
import torch
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import joblib
from PIL import Image
import random
from torchvision import transforms
import json
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fg_analysis import tile_boxes

import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')

MVTEC_CLASSES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood",
    "zipper",
]
VISA_CLASSES = [
    "candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1",
    "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum",
]
DATASET_CLASSES = {"mvtec": MVTEC_CLASSES, "visa": VISA_CLASSES}
# Default folder (under --dataset-root-dir) for each dataset.
DATASET_DIRS = {"mvtec": "mvtec_anomaly_detection", "visa": "visa_anomaly_detection"}
# Classes that are pure texture: the whole image is the inspected surface.
TEXTURE_CLASSES = {"carpet", "grid", "leather", "tile", "wood"}
# Readable object names for the text prompts ("macaroni1" -> "macaroni").
PROMPT_NAMES = {
    "chewinggum": "chewing gum", "macaroni1": "macaroni", "macaroni2": "macaroni",
    "pcb1": "pcb", "pcb2": "pcb", "pcb3": "pcb", "pcb4": "pcb", "pipe_fryum": "pipe fryum",
}


def prompt_name(class_name):
    return PROMPT_NAMES.get(class_name, class_name.replace("_", " "))


# Kept for backward compatibility with older scripts.
OBJECT_TYPE = MVTEC_CLASSES + ['all']

def get_inputs(file_addr, read_flag=None):
    file_format = file_addr.split('.')[-1]
    if file_format == 'mat':
        return sio.loadmat(file_addr, verify_compressed_data_integrity=False)['uv']
    elif file_format == 'npy':
        return np.load(file_addr)
    else:
        if read_flag is not None:
            img = cv2.imread(file_addr, read_flag)
        else:
            img = cv2.imread(file_addr)
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img


def img_tensor2numpy(img):
    # mutual transformation between ndarray-like imgs and Tensor-like images
    # both intensity and rgb images are represented by 3-dim data
    if isinstance(img, np.ndarray):
        return torch.from_numpy(np.transpose(img, [2, 0, 1]))
    else:
        return np.transpose(img, [1, 2, 0]).numpy()


def img_batch_tensor2numpy(img_batch):
    # both intensity and rgb image batch are represented by 4-dim data
    if isinstance(img_batch, np.ndarray):
        if len(img_batch.shape) == 4:
            return torch.from_numpy(np.transpose(img_batch, [0, 3, 1, 2]))
        else:
            return torch.from_numpy(np.transpose(img_batch, [0, 1, 4, 2, 3]))
    else:
        if len(img_batch.numpy().shape) == 4:
            return np.transpose(img_batch, [0, 2, 3, 1]).numpy()
        else:
            return np.transpose(img_batch, [0, 1, 3, 4, 2]).numpy()

def _convert_to_rgb(image):
    return image.convert('RGB')

class mvtec_dataset(Dataset):
    def __init__(self, config, data_dir, spatial_size=240, mode="train", shot=0, preprocess=None,
                 ref_paths=None):
        super(mvtec_dataset, self).__init__()
        self.shot = shot
        self.data_dir = data_dir
        self.spatial_size = spatial_size
        self.mask_transform = transforms.ToTensor()
        self.pre_transform = transforms.Compose([
                transforms.Resize(size=240, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(size=(240, 240)),
                _convert_to_rgb,
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))
            ])
        self.post_transform = transforms.Compose([
                transforms.Resize(size=240, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))
            ])
        self.obj_type = config['obj_type']
        self.mode = mode
        self.preprocess = preprocess
        self.preprocess.transforms[0] = transforms.Resize(size=(240, 240),
                                                     interpolation=transforms.InterpolationMode.BICUBIC,
                                                     max_size=None, antialias=None)
        self.preprocess.transforms[1] = transforms.CenterCrop(size=(240, 240))
        self.dataset_init()
        self.resize_shape = (spatial_size, spatial_size)
        # Few-shot references are shared by every test sample. Resolve their
        # paths once, then lazily cache their transformed tensors per worker.
        self.ref_paths = []
        self._ref_cache = None
        if ref_paths is not None:
            self.ref_paths = list(ref_paths)
        elif self.shot != 0 and self.shot != 'zero' and self.obj_type != 'all':
            ref_dir = os.path.join(self.data_dir, self.obj_type, 'train', 'good')
            ref_files = sorted(glob.glob(os.path.join(ref_dir, '*.*')))
            if not ref_files:
                raise FileNotFoundError(f'No normal reference images found in {ref_dir}')
            chosen = np.random.RandomState(10).choice(
                ref_files, min(self.shot, len(ref_files)), replace=False
            )
            self.ref_paths = list(chosen)
        

    def dataset_init(self):
        if self.shot == 'zero':
            self.img_paths = []
            return
        if self.obj_type == 'all':
            if self.mode == 'train':
                self.img_paths = glob.glob(os.path.join(self.data_dir, '**', 'train', 'good', '*.*'))
            else:
                self.img_paths = glob.glob(os.path.join(self.data_dir, '**', 'test', '**', '*.*'))
        else:
            type_dir = os.path.join(self.data_dir, self.obj_type)
            if self.mode == 'train':
                img_dir = os.path.join(type_dir, 'train', 'good')
                self.img_paths = glob.glob(os.path.join(img_dir, '*.*'))
            else:
                self.img_paths = glob.glob(os.path.join(type_dir, 'test', '**', '*.*'))
        self.img_paths = sorted(self.img_paths)

    def __len__(self):
        return len(self.img_paths)

    def resize(self, sample):
        return np.array(cv2.resize(sample, (self.spatial_size, self.spatial_size)))

    def tile_image(self, img, stride_ratio=0.8):
        # Shared with fg_analysis so masks are cut into exactly the same tiles.
        return [img.crop(box) for box in tile_boxes(img.size, stride_ratio)]

    def mask_path(self, img_path):
        """Ground-truth mask for an anomalous test image (None for normals)."""
        dir_path, file_name = os.path.split(img_path)
        base_dir = os.path.basename(dir_path)
        if base_dir == 'good':
            return None
        category_dir = os.path.dirname(os.path.dirname(dir_path))
        mask_dir = os.path.join(category_dir, 'ground_truth', base_dir)
        image_stem = Path(file_name).stem
        # MVTec commonly uses ``<stem>_mask.png``; the ViSA conversion
        # script preserves the source mask filename (often ``<stem>.png``).
        candidates = [os.path.join(mask_dir, image_stem + suffix + ext)
                      for suffix in ('', '_mask')
                      for ext in ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')]
        found = next((path for path in candidates if os.path.isfile(path)), None)
        if found is None and os.path.isdir(mask_dir):
            matches = sorted(glob.glob(os.path.join(mask_dir, image_stem + '*')))
            found = matches[0] if matches else None
        return found

    def transform_image(self, image_path, preprocess = None):
        # load image
        image = Image.open(image_path)
        height, width = image.size

        if height == width:
            preprocessed_image = preprocess(image)
            transformed_image = preprocessed_image
            return transformed_image
        else:
            tile_image = self.tile_image(image, stride_ratio=0.8)
            transformed_image = []
            for img in tile_image:
                # pre-process
                preprocessed_image = preprocess(img)
                trans_img = preprocessed_image
                transformed_image.append(trans_img)

            return transformed_image

    def __getitem__(self, indice):
        """
            returns:
                image: 3,256,256
                mask:  1,256,256
                has_anomaly: 1
                defect_type: 3
                dice: 10
        """
        img_path = self.img_paths[indice]

        dir_path, file_name = os.path.split(img_path)
        base_dir = os.path.basename(dir_path)

        if base_dir == 'good':
            has_anomaly = np.array([0], dtype=np.float32)
            mask = np.zeros((self.spatial_size, self.spatial_size)) / 255.0
        else:
            has_anomaly = np.array([1], dtype=np.float32)
            mask_path = self.mask_path(img_path)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) if mask_path else None
            if mask is None:
                mask = np.zeros((self.spatial_size, self.spatial_size), dtype=np.uint8)
            else:
                mask = (mask > 0).astype(np.uint8) * 255
        
        transform = self.preprocess if self.preprocess is not None else self.pre_transform
        image = self.transform_image(img_path, transform)
        if self._ref_cache is None:
            self._ref_cache = [self.transform_image(path, transform) for path in self.ref_paths]
        ref_list = self._ref_cache


        mask = cv2.resize(mask, (self.spatial_size, self.spatial_size), interpolation=cv2.INTER_NEAREST)
        mask = self.mask_transform(mask)
        indice = np.array([indice], dtype=np.float32)

        return image, ref_list, mask, has_anomaly, indice
