from torchvision import transforms
from perlin import perlin_mask
from enum import Enum

import numpy as np
import pandas as pd

import PIL
import torch
import os
import glob
import logging
import random

logger = logging.getLogger(__name__)

# MVTec AD-2 categories - Official 8 categories from MVTec website
_CLASSNAMES = [
    "can",
    "fabric",
    "fruit_jelly",
    "rice",
    "sheet_metal",
    "vial",
    "wallplugs",
    "walnuts"
]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

NORMAL_FOLDER_NAMES = ["good", "normal", "ok"]


class DatasetSplit(Enum):
    TRAIN = "train"
    VAL = "validation"
    TEST = "test_public"
    TEST_PRIVATE = "test_private"
    TEST_PRIVATE_MIXED = "test_private_mixed"


class MVTec2Dataset(torch.utils.data.Dataset):
    """
    PyTorch Dataset for MVTec AD-2.
    """

    def __init__(
        self,
        source,
        anomaly_source_path='/root/dataset/dtd/images',
        dataset_name='mvtec_2',
        classname='sheet_metal',
        resize=224,
        imagesize=224,
        split=DatasetSplit.TRAIN,
        rotate_degrees=0,
        translate=0,
        brightness_factor=0,
        contrast_factor=0,
        saturation_factor=0,
        gray_p=0,
        h_flip_p=0,
        v_flip_p=0,
        distribution=0,
        mean=0.5,
        std=0.1,
        fg=0,
        rand_aug=1,
        downsampling=8,
        scale=0,
        batch_size=8,
        seed=None,
        diffusemix_image_dir=None, 
        **kwargs,
    ):
        """
        Args:
            source: [str]. Path to the MVTec AD-2 data folder.
            classname: [str or None]. Name of MVTec AD-2 class that should be
                      provided in this dataset. If None, the datasets
                      iterates over all available images.
            resize: [int]. (Square) Size the loaded image initially gets
                   resized to.
            imagesize: [int]. (Square) Size the resized loaded image gets
                      (center-)cropped to.
            split: [enum-option]. Indicates if training, validation or test split of the
                  data should be used. Has to be an option taken from
                  DatasetSplit, e.g. mvtec_2.DatasetSplit.TRAIN.
        """
        super().__init__()
        self.source = source
        self.split = split
        self.batch_size = batch_size
        self.distribution = distribution
        self.mean = mean
        self.std = std
        self.fg = fg
        self.rand_aug = rand_aug
        self.downsampling = downsampling
        self.resize = resize if self.distribution != 1 else [resize, resize]
        self.imgsize = imagesize
        self.imagesize = (3, self.imgsize, self.imgsize)
        self.classname = classname
        self.dataset_name = dataset_name

        if self.classname not in _CLASSNAMES:
            logger.warning(f"Warning: {self.classname} is not in official MVTec AD-2 categories: {_CLASSNAMES}")

        if self.distribution != 1 and (self.classname in ['sheet_metal', 'vial']):
            self.resize = round(self.imgsize * 329 / 224)

        xlsx_path = './datasets/excel/' + self.dataset_name + '_distribution.xlsx'
        if self.fg == 2:  # choose by file
            try:
                df = pd.read_excel(xlsx_path)
                self.class_fg = df.loc[df['Class'] == self.dataset_name + '_' + classname, 'Foreground'].values[0]
                logger.info(f"Loaded foreground config from Excel: {self.class_fg}")
            except Exception as e:
                logger.warning(f"Failed to load foreground config from Excel: {e}, using default")
                self.class_fg = 1
        elif self.fg == 1:  # with foreground mask
            self.class_fg = 1
        else:  # without foreground mask
            self.class_fg = 0

        # Loading images
        try:
            self.imgpaths_per_class, self.data_to_iterate = self.get_image_data()
            logger.info(f"Successfully loaded {len(self.data_to_iterate)} samples for {self.classname} ({self.split.value})")
        except Exception as e:
            logger.error(f"Failed to load image data for {self.classname}: {e}")
            raise

        try:
            if os.path.exists(anomaly_source_path):
                self.anomaly_source_paths = sorted(glob.glob(anomaly_source_path + "/*/*.jpg"))
                if not self.anomaly_source_paths:
                    logger.warning(f"No anomaly source images found in {anomaly_source_path}")
                    self.anomaly_source_paths = list(next(iter(self.imgpaths_per_class.values())).values())[0] if self.imgpaths_per_class else []
                else:
                    logger.info(f"Loaded {len(self.anomaly_source_paths)} DTD texture images for anomaly synthesis")
            else:
                logger.warning(f"DTD anomaly source path does not exist: {anomaly_source_path}")
                self.anomaly_source_paths = []
        except Exception as e:
            logger.error(f"Error loading DTD anomaly source paths: {e}")
            self.anomaly_source_paths = []

        # Image Transform
        self.transform_img = [
            transforms.Resize(self.resize),
            transforms.ColorJitter(brightness_factor, contrast_factor, saturation_factor),
            transforms.RandomHorizontalFlip(h_flip_p),
            transforms.RandomVerticalFlip(v_flip_p),
            transforms.RandomGrayscale(gray_p),
            transforms.RandomAffine(rotate_degrees,
                                   translate=(translate, translate),
                                   scale=(1.0 - scale, 1.0 + scale),
                                   interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(self.imgsize),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
        self.transform_img = transforms.Compose(self.transform_img)

        self.transform_mask = [
            transforms.Resize(self.resize),
            transforms.CenterCrop(self.imgsize),
            transforms.ToTensor(),
        ]
        self.transform_mask = transforms.Compose(self.transform_mask)

        self.diffusemix_image_dir = diffusemix_image_dir
        self.diffusemix_image_map = {}  # {original_image_path: [diffusemix_image_paths]}

        if self.diffusemix_image_dir is not None and os.path.exists(self.diffusemix_image_dir):
            class_diffusemix_dir = os.path.join(self.diffusemix_image_dir, classname)
            if os.path.exists(class_diffusemix_dir):
                diffusemix_images = glob.glob(os.path.join(class_diffusemix_dir, "*.png")) + \
                                   glob.glob(os.path.join(class_diffusemix_dir, "*.jpg"))
                logger.info(f"Found {len(diffusemix_images)} pre-generated DiffuseMix images in {class_diffusemix_dir}")

                for diffusemix_path in diffusemix_images:
                    filename = os.path.basename(diffusemix_path)
                    parts = filename.rsplit('_', 2)  
                    if len(parts) >= 2:
                        self.diffusemix_image_map.setdefault(filename, []).append(diffusemix_path)

                if self.diffusemix_image_map:
                    logger.info(f"Successfully loaded {len(diffusemix_images)} DiffuseMix images for training")
                else:
                    logger.warning(f"No valid DiffuseMix images found in {class_diffusemix_dir}")
            else:
                logger.warning(f"DiffuseMix directory not found: {class_diffusemix_dir}")
        elif self.diffusemix_image_dir is not None:
            logger.warning(f"DiffuseMix image directory does not exist: {self.diffusemix_image_dir}")

    def rand_augmenter(self):
        list_aug = [
            transforms.ColorJitter(contrast=(0.8, 1.2)),
            transforms.ColorJitter(brightness=(0.8, 1.2)),
            transforms.ColorJitter(saturation=(0.8, 1.2), hue=(-0.2, 0.2)),
            transforms.RandomHorizontalFlip(p=1),
            transforms.RandomVerticalFlip(p=1),
            transforms.RandomGrayscale(p=1),
            transforms.RandomAutocontrast(p=1),
            transforms.RandomEqualize(p=1),
            transforms.RandomAffine(degrees=(-45, 45)),
        ]
        aug_idx = np.random.choice(np.arange(len(list_aug)), 3, replace=False)

        transform_aug = [
            transforms.Resize(self.resize),
            list_aug[aug_idx[0]],
            list_aug[aug_idx[1]],
            list_aug[aug_idx[2]],
            transforms.CenterCrop(self.imgsize),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]

        transform_aug = transforms.Compose(transform_aug)
        return transform_aug

    def __getitem__(self, idx):
        try:
            classname, anomaly, image_path, mask_path = self.data_to_iterate[idx]
           
            if not os.path.exists(image_path):
                logger.error(f"Image path does not exist: {image_path}")
                raise FileNotFoundError(f"Image not found: {image_path}")
               
            image = PIL.Image.open(image_path)
            if image.mode != "RGB":
                image = image.convert("RGB")
            image = self.transform_img(image)

            mask_fg = mask_s = aug_image = torch.tensor([1])
           
            if self.split == DatasetSplit.TRAIN:
                if self.anomaly_source_paths:
                    aug_path = np.random.choice(self.anomaly_source_paths)
                    if os.path.exists(aug_path):
                        aug = PIL.Image.open(aug_path).convert("RGB")
                        if self.rand_aug:
                            transform_aug = self.rand_augmenter()
                            aug = transform_aug(aug)
                        else:
                            aug = self.transform_img(aug)
                    else:
                        logger.warning(f"DTD texture image not found: {aug_path}")
                        aug = torch.zeros_like(image)
                else:
                    logger.warning("No DTD texture paths available, using zero tensor")
                    aug = torch.zeros_like(image)

                if self.class_fg:
                    fgmask_path = image_path.split(classname)[0] + 'fg_mask/' + classname + '/' + os.path.split(image_path)[-1]
                    if os.path.exists(fgmask_path):
                        try:
                            mask_fg = PIL.Image.open(fgmask_path)
                            mask_fg = torch.ceil(self.transform_mask(mask_fg)[0])
                        except Exception as e:
                            logger.warning(f"Failed to load foreground mask from {fgmask_path}: {e}")
                            mask_fg = torch.ones((self.imgsize, self.imgsize))
                    else:
                        mask_fg = torch.ones((self.imgsize, self.imgsize))

                try:
                    mask_all = perlin_mask(image.shape, self.imgsize // self.downsampling, 0, 6, mask_fg, 1)
                    mask_s = torch.from_numpy(mask_all[0])
                    mask_l = torch.from_numpy(mask_all[1])

                    beta = np.random.normal(loc=self.mean, scale=self.std)
                    beta = np.clip(beta, .2, .8)
                    aug_image = image * (1 - mask_l) + (1 - beta) * aug * mask_l + beta * image * mask_l
                except Exception as e:
                    logger.warning(f"Failed to generate perlin mask: {e}")
                    mask_s = torch.zeros((self.imgsize, self.imgsize))
                    aug_image = image

            if self.split in [DatasetSplit.TEST, DatasetSplit.VAL, DatasetSplit.TEST_PRIVATE, DatasetSplit.TEST_PRIVATE_MIXED] and mask_path is not None:
                try:
                    if os.path.exists(mask_path):
                        mask_gt = PIL.Image.open(mask_path)
                        if mask_gt.mode != 'L':
                            mask_gt = mask_gt.convert('L')
                        mask_gt = self.transform_mask(mask_gt)
                    else:
                        logger.warning(f"Mask path does not exist: {mask_path}")
                        mask_gt = torch.zeros([1, *image.size()[1:]])
                except Exception as e:
                    logger.warning(f"Failed to load ground truth mask from {mask_path}: {e}")
                    mask_gt = torch.zeros([1, *image.size()[1:]])
            else:
                mask_gt = torch.zeros([1, *image.size()[1:]])

            is_anomaly = int(anomaly not in NORMAL_FOLDER_NAMES)

            image_diffusemix_aug = image.clone()  

            # Use DiffuseMix enhancement only during the training phase
            if self.split == DatasetSplit.TRAIN and self.diffusemix_image_map:
                try:
                    if self.diffusemix_image_map:
                        all_diffusemix_paths = []
                        for paths in self.diffusemix_image_map.values():
                            all_diffusemix_paths.extend(paths)

                        if all_diffusemix_paths:
                            diffusemix_path = random.choice(all_diffusemix_paths)

                            # Loading and transform DiffuseMix images
                            diffusemix_pil_image = PIL.Image.open(diffusemix_path)
                            if diffusemix_pil_image.mode != "RGB":
                                diffusemix_pil_image = diffusemix_pil_image.convert("RGB")

                            image_diffusemix_aug = self.transform_img(diffusemix_pil_image)

                except Exception as e:
                    logger.warning(f"Failed to load pre-generated DiffuseMix image: {e}. Using original image.")
                    image_diffusemix_aug = image.clone()

            return {
                "image": image,
                "aug": aug_image,
                "mask_s": mask_s,
                "mask_gt": mask_gt,
                "is_anomaly": is_anomaly,
                "image_path": image_path,
                "image_diffusemix_aug": image_diffusemix_aug,  
            }
       
        except Exception as e:
            logger.error(f"Error processing item {idx}: {e}")
            dummy_image = torch.zeros((3, self.imgsize, self.imgsize))
            return {
                "image": dummy_image,
                "aug": dummy_image,
                "mask_s": torch.zeros((self.imgsize, self.imgsize)),
                "mask_gt": torch.zeros([1, self.imgsize, self.imgsize]),
                "is_anomaly": 0,
                "image_path": "error",
                "image_diffusemix_aug": dummy_image, 
            }

    def __len__(self):
        return len(self.data_to_iterate)

    def get_image_data(self):
        imgpaths_per_class = {}
        maskpaths_per_class = {}

        if self.split == DatasetSplit.TRAIN:
            classpath = os.path.join(self.source, self.classname, "train")
            maskpath = None 
        elif self.split == DatasetSplit.VAL:
            validation_path = os.path.join(self.source, self.classname, "validation")
            if os.path.exists(validation_path):
                classpath = validation_path
                logger.info(f"Using dedicated validation folder: {validation_path}")
            else:
                classpath = os.path.join(self.source, self.classname, "train")
                logger.warning(f"Validation folder not found, using train folder: {classpath}")
            maskpath = None 
        elif self.split == DatasetSplit.TEST:
            classpath = os.path.join(self.source, self.classname, "test_public")
            maskpath = os.path.join(self.source, self.classname, "test_public", "ground_truth")
        elif self.split == DatasetSplit.TEST_PRIVATE:
            classpath = os.path.join(self.source, self.classname, "test_private")
            maskpath = None 
        elif self.split == DatasetSplit.TEST_PRIVATE_MIXED:
            classpath = os.path.join(self.source, self.classname, "test_private_mixed")
            maskpath = None 
       
        if not os.path.exists(classpath):
            raise ValueError(f"Class path does not exist: {classpath}")

        logger.info(f"Loading data from: {classpath}")
        if maskpath:
            logger.info(f"Looking for masks in: {maskpath}")
       
        imgpaths_per_class[self.classname] = {}
        maskpaths_per_class[self.classname] = {}

        if self.split in [DatasetSplit.TEST_PRIVATE, DatasetSplit.TEST_PRIVATE_MIXED]:
            image_files = sorted([f for f in os.listdir(classpath)
                                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))])
           
            if not image_files:
                logger.warning(f"No image files found in {classpath}")
           
            anomaly_type = "unknown"
            imgpaths_per_class[self.classname][anomaly_type] = [os.path.join(classpath, x) for x in image_files]
            maskpaths_per_class[self.classname][anomaly_type] = [None] * len(image_files)
           
        else:
            if os.path.isdir(classpath):
                all_subdirs = [d for d in os.listdir(classpath)
                              if os.path.isdir(os.path.join(classpath, d)) and not d.startswith('.')]
               
                potential_anomaly_types = [d for d in all_subdirs if d != 'ground_truth']
               
                if self.split in [DatasetSplit.TRAIN, DatasetSplit.VAL]:
                    anomaly_types = [d for d in potential_anomaly_types if d in NORMAL_FOLDER_NAMES]
                    if not anomaly_types:
                        logger.warning(f"No normal sample folders found in {classpath}. Looking for any of: {NORMAL_FOLDER_NAMES}")
                        image_files = sorted([f for f in os.listdir(classpath)
                                            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))])
                        if image_files:
                            anomaly_type = "good" 
                            imgpaths_per_class[self.classname][anomaly_type] = [os.path.join(classpath, x) for x in image_files]
                            maskpaths_per_class[self.classname][anomaly_type] = [None] * len(image_files)
                            logger.info(f"Found {len(image_files)} images directly in {classpath}, treating as normal samples")
                        else:
                            raise ValueError(f"No normal samples found for training in {classpath}")
                    else:
                        logger.info(f"Training/Validation - Found normal sample folders: {anomaly_types}")
                else:
                    anomaly_types = potential_anomaly_types
                    logger.info(f"Testing - Found all sample folders: {anomaly_types}")
               
                if not anomaly_types:
                    image_files = sorted([f for f in os.listdir(classpath)
                                        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))])
                    if image_files:
                        if self.split in [DatasetSplit.TRAIN, DatasetSplit.VAL]:
                            anomaly_type = "good" 
                        else:
                            anomaly_type = "unknown" 
                        imgpaths_per_class[self.classname][anomaly_type] = [os.path.join(classpath, x) for x in image_files]
                        maskpaths_per_class[self.classname][anomaly_type] = [None] * len(image_files)
                        logger.info(f"Found {len(image_files)} images in {classpath} (no subdirectories)")
                else:
                    for anomaly in anomaly_types:
                        anomaly_path = os.path.join(classpath, anomaly)
                        if not os.path.isdir(anomaly_path):
                            continue
                       
                        anomaly_files = sorted([f for f in os.listdir(anomaly_path)
                                              if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))])
                       
                        if not anomaly_files:
                            logger.warning(f"No image files found in {anomaly_path}")
                            continue
                           
                        imgpaths_per_class[self.classname][anomaly] = [os.path.join(anomaly_path, x) for x in anomaly_files]
                        logger.info(f"Found {len(anomaly_files)} images in {anomaly_path}")

                        if (self.split == DatasetSplit.TEST and
                            anomaly not in NORMAL_FOLDER_NAMES and
                            maskpath and
                            os.path.exists(maskpath)):
                           
                            anomaly_mask_path = os.path.join(maskpath, anomaly)
                            if os.path.exists(anomaly_mask_path):
                                anomaly_mask_files = sorted([f for f in os.listdir(anomaly_mask_path)
                                                           if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))])
                               
                                if len(anomaly_mask_files) == len(anomaly_files):
                                    maskpaths_per_class[self.classname][anomaly] = [os.path.join(anomaly_mask_path, x) for x in anomaly_mask_files]
                                    logger.info(f"Found matching {len(anomaly_mask_files)} mask files for {anomaly}")
                                else:
                                    logger.info(f"Mask count mismatch for {anomaly}: {len(anomaly_mask_files)} masks vs {len(anomaly_files)} images")
                                    logger.info("Attempting filename-based matching...")
                                   
                                    mask_dict = {}
                                    for mask_file in anomaly_mask_files:
                                        base_name = mask_file
                                        for suffix in ['_mask', '_gt', '_groundtruth']:
                                            if suffix in mask_file:
                                                base_name = mask_file.replace(suffix, '')
                                        mask_dict[base_name] = os.path.join(anomaly_mask_path, mask_file)
                                   
                                    matched_masks = []
                                    for img_file in anomaly_files:
                                        if img_file in mask_dict:
                                            matched_masks.append(mask_dict[img_file])
                                        else:
                                            base_img_name = os.path.splitext(img_file)[0]
                                            possible_mask_names = [
                                                f"{base_img_name}_mask.png",
                                                f"{base_img_name}_gt.png",
                                                f"{base_img_name}_groundtruth.png",
                                                f"{base_img_name}.png"
                                            ]
                                            matched = False
                                            for possible_name in possible_mask_names:
                                                mask_file_path = os.path.join(anomaly_mask_path, possible_name)
                                                if os.path.exists(mask_file_path):
                                                    matched_masks.append(mask_file_path)
                                                    matched = True
                                                    break
                                            if not matched:
                                                matched_masks.append(None)
                                                logger.warning(f"No mask found for image: {img_file}")
                                   
                                    maskpaths_per_class[self.classname][anomaly] = matched_masks
                                    matched_count = sum(1 for m in matched_masks if m is not None)
                                    logger.info(f"Successfully matched {matched_count}/{len(anomaly_files)} mask files for {anomaly}")
                            else:
                                logger.warning(f"Mask directory not found: {anomaly_mask_path}")
                                maskpaths_per_class[self.classname][anomaly] = [None] * len(anomaly_files)
                        else:
                            maskpaths_per_class[self.classname][anomaly] = [None] * len(anomaly_files)

        data_to_iterate = []
        for classname in sorted(imgpaths_per_class.keys()):
            for anomaly in sorted(imgpaths_per_class[classname].keys()):
                for i, image_path in enumerate(imgpaths_per_class[classname][anomaly]):
                    data_tuple = [classname, anomaly, image_path]

                    if (self.split == DatasetSplit.TEST and
                        anomaly not in NORMAL_FOLDER_NAMES and
                        classname in maskpaths_per_class and
                        anomaly in maskpaths_per_class[classname] and
                        i < len(maskpaths_per_class[classname][anomaly])):
                        mask_path = maskpaths_per_class[classname][anomaly][i]
                    else:
                        mask_path = None
                   
                    data_tuple.append(mask_path)
                    data_to_iterate.append(data_tuple)

        if not data_to_iterate:
            raise ValueError(f"No valid data found for class {self.classname} in split {self.split.value}")

        logger.info(f"Created dataset with {len(data_to_iterate)} samples")

        for classname in imgpaths_per_class:
            for anomaly_type in imgpaths_per_class[classname]:
                count = len(imgpaths_per_class[classname][anomaly_type])
                sample_type = "Normal" if anomaly_type in NORMAL_FOLDER_NAMES else "Abnormal"
                logger.info(f"  {anomaly_type} ({sample_type}): {count} samples")
       
        return imgpaths_per_class, data_to_iterate