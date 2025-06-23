import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from timm.data import create_transform
from timm.data.mixup import Mixup
from config import Config


class FlowerDataset(Dataset):
    """Flower dataset for classification"""

    def __init__(self, data_dir, csv_file, transform=None, is_training=False):
        """
        Args:
            data_dir (str): Directory with all the images
            csv_file (str): Path to the csv file with annotations
            transform: Transform to be applied on a sample
            is_training (bool): Whether this is training dataset
        """
        self.data_dir = data_dir
        self.data_frame = pd.read_csv(os.path.join(data_dir, csv_file))
        self.transform = transform
        self.is_training = is_training

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        img_name = os.path.join(self.data_dir, self.data_frame.iloc[idx, 0])
        image = Image.open(img_name).convert("RGB")
        label = self.data_frame.iloc[idx, 1]

        if self.transform:
            image = self.transform(image)

        return image, label


def build_transform(config: Config, is_training=True):
    """Build transformation pipeline"""
    if is_training:
        # Training augmentation
        transform = create_transform(
            input_size=config.data.img_size,
            is_training=True,
            color_jitter=config.data.color_jitter,
            auto_augment=config.data.auto_augment,
            interpolation="bicubic",
            re_prob=0.25,
            re_mode="pixel",
            re_count=1,
        )
    else:
        # Validation transformation
        transform = transforms.Compose(
            [
                transforms.Resize(int(config.data.img_size * 1.14)),
                transforms.CenterCrop(config.data.img_size),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

    return transform


def build_loader(config: Config):
    """Build data loaders"""
    # Build transforms
    train_transform = build_transform(config, is_training=True)
    val_transform = build_transform(config, is_training=False)

    # Build datasets
    train_dataset = FlowerDataset(
        data_dir=config.data.data_dir,
        csv_file=config.data.train_csv,
        transform=train_transform,
        is_training=True,
    )

    val_dataset = FlowerDataset(
        data_dir=config.data.data_dir,
        csv_file=config.data.val_csv,
        transform=val_transform,
        is_training=False,
    )

    # Build data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.data.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory,
        drop_last=True,
        persistent_workers=True if config.data.num_workers > 0 else False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory,
        drop_last=False,
        persistent_workers=True if config.data.num_workers > 0 else False,
    )

    # Mixup augmentation
    mixup_fn = None
    if config.data.mixup > 0 or config.data.cutmix > 0:
        mixup_fn = Mixup(
            mixup_alpha=config.data.mixup,
            cutmix_alpha=config.data.cutmix,
            cutmix_minmax=config.data.cutmix_minmax,
            prob=config.data.mixup_prob,
            switch_prob=config.data.mixup_switch_prob,
            mode=config.data.mixup_mode,
            label_smoothing=0.1,
            num_classes=config.model.num_classes,
        )

    return train_loader, val_loader, mixup_fn


def load_class_names(class_names_file):
    """Load class names from file"""
    with open(class_names_file, "r", encoding="utf-8") as f:
        class_names = [line.strip() for line in f.readlines()]
    return class_names
