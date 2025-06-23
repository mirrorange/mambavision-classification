import os
from dataclasses import dataclass, field
from typing import List, Optional
import torch
import yaml


@dataclass
class ModelConfig:
    name: str = "mamba_vision_T"
    num_classes: int = 14
    pretrained: bool = True
    drop_rate: float = 0.0
    drop_path_rate: float = 0.1
    initial_checkpoint: str = ""


@dataclass
class DataConfig:
    # Basic data settings
    data_dir: str = "./data"
    train_csv: str = "train.csv"
    val_csv: str = "val.csv"
    class_names_file: str = "classname.txt"
    img_size: int = 224
    batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = True

    # Basic augmentation
    random_crop: bool = True
    random_flip: bool = True
    color_jitter: float = 0.3
    auto_augment: str = "rand-m5-mstd0.5-inc1"

    # Mixup & CutMix
    mixup: float = 0.5
    cutmix: float = 0.0
    cutmix_minmax: Optional[List[float]] = None
    mixup_prob: float = 0.5
    mixup_switch_prob: float = 0.5
    mixup_mode: str = "batch"  # Options: batch, pair, elem

    # Advanced augmentation
    aug_splits: int = 0  # Number of augmentation splits for JSD loss


@dataclass
class TrainConfig:
    # Basic training settings
    epochs: int = 15
    start_epoch: int = 0
    dtype: torch.dtype = torch.float32

    # Optimizer settings
    optimizer: str = "adamw"  # Options: adam, adamw, sgd, or any timm optimizer
    lr: float = 5e-5
    weight_decay: float = 0.05
    momentum: float = 0.9
    eps: float = 1e-8

    # Advanced optimizer settings
    opt_betas: List[float] = field(
        default_factory=lambda: [0.9, 0.999]
    )  # For Adam/AdamW
    use_timm_optimizer: bool = False  # Enable timm optimizer factory
    layer_decay: Optional[float] = 0.8  # Layer-wise LR decay

    # Learning rate scheduler
    scheduler: str = "cosine"  # Options: cosine, step, plateau, poly, etc.
    use_timm_scheduler: bool = False  # Enable timm scheduler factory
    lr_ep: bool = False  # Epoch-based scheduler update

    # Basic scheduler parameters
    min_lr: float = 1e-6
    warmup_epochs: int = 5
    warmup_lr: float = 1e-7
    cooldown_epochs: int = 10
    patience_epochs: int = 10  # For plateau scheduler
    decay_epochs: int = 30  # For step scheduler
    decay_rate: float = 0.1  # LR decay rate

    # Advanced scheduler parameters
    lr_noise: Optional[List[float]] = (
        None  # [pct, pct] for noise on/off epoch percentages
    )
    lr_noise_pct: float = 0.67  # Learning rate noise limit percent
    lr_noise_std: float = 1.0  # Learning rate noise std-dev
    lr_cycle_mul: float = 1.0  # Learning rate cycle len multiplier
    lr_cycle_decay: float = 0.5  # Amount to decay each learning rate cycle
    lr_cycle_limit: int = 1  # Learning rate cycle limit
    lr_k_decay: float = 1.0  # Learning rate k-decay for cosine/poly

    # Gradient clipping
    clip_grad: Optional[float] = 1.0  # Increased from 1.0
    clip_mode: str = "norm"  # Options: norm, value, agc

    # Loss settings
    label_smoothing: float = 0.1  # Label smoothing
    jsd_loss: bool = False  # Jensen-Shannon Divergence loss

    # Mixed precision training
    amp: bool = True  # Enable AMP (changed default to True)
    use_native_amp: bool = True  # Use PyTorch native AMP
    use_bfloat16: bool = True  # Use bfloat16 if available

    # Model EMA (Exponential Moving Average)
    model_ema: bool = False  # Enable Model EMA
    model_ema_decay: float = 0.9998  # EMA decay rate
    model_ema_force_cpu: bool = False  # Force EMA on CPU

    # MESA (Memory Efficient Sharpness-Aware) optimization
    mesa: float = 0.0  # MESA coefficient (>0 to enable, e.g., 0.01)
    mesa_start_ratio: float = 0.25  # When to start MESA (ratio of total training)

    # Training settings
    mixup_off_epoch: int = 10  # Disable mixup after this epoch (0 = never disable)
    channels_last: bool = False  # Use channels_last memory format
    sync_bn: bool = False  # Synchronized BatchNorm for distributed training
    no_ddp_bb: bool = False  # Disable DDP broadcast buffers

    # Checkpoint settings
    checkpoint_dir: str = "./checkpoints"
    save_freq: int = 5
    keep_num_checkpoint: int = 3  # Number of checkpoints to keep
    keep_best: bool = True  # Keep best checkpoint
    resume: Optional[str] = None  # Path to checkpoint to resume from

    # Logging settings
    log_dir: str = "./logs"
    log_freq: int = 50
    tensorboard: bool = True


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    # Seed
    seed: int = 42
    deterministic: bool = True

    # Distributed training flags (automatically set)
    distributed: bool = False
    local_rank: int = 0

    def save(self, path: str):
        """Save config to yaml file"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        config_dict = self.to_dict()
        with open(path, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)

    @classmethod
    def load(cls, path: str):
        """Load config from yaml file"""
        with open(path, "r") as f:
            data = yaml.load(f, Loader=yaml.FullLoader)

        # Convert nested dictionaries to dataclass instances
        if "model" in data and isinstance(data["model"], dict):
            data["model"] = ModelConfig(**data["model"])
        if "data" in data and isinstance(data["data"], dict):
            data["data"] = DataConfig(**data["data"])
        if "train" in data and isinstance(data["train"], dict):
            data["train"] = TrainConfig(**data["train"])

        return cls(**data)

    def to_dict(self):
        """Convert config to dictionary"""
        return {
            "model": self.model.__dict__,
            "data": self.data.__dict__,
            "train": self.train.__dict__,
            "seed": self.seed,
            "deterministic": self.deterministic,
            "distributed": self.distributed,
            "local_rank": self.local_rank,
        }

    def __str__(self):
        """Pretty print config"""
        import json

        return json.dumps(self.to_dict(), indent=2, default=str)

    def update_from_args(self, args):
        """Update config from command line arguments"""
        # Model arguments
        if hasattr(args, "model") and args.model:
            self.model.name = args.model
        if hasattr(args, "num_classes") and args.num_classes:
            self.model.num_classes = args.num_classes

        # Data arguments
        if hasattr(args, "batch_size") and args.batch_size:
            self.data.batch_size = args.batch_size
        if hasattr(args, "img_size") and args.img_size:
            self.data.img_size = args.img_size

        # Training arguments
        if hasattr(args, "epochs") and args.epochs:
            self.train.epochs = args.epochs
        if hasattr(args, "lr") and args.lr:
            self.train.lr = args.lr
        if hasattr(args, "resume") and args.resume:
            self.train.resume = args.resume

        # Advanced features
        if hasattr(args, "use_timm_optimizer") and args.use_timm_optimizer:
            self.train.use_timm_optimizer = True
        if hasattr(args, "use_timm_scheduler") and args.use_timm_scheduler:
            self.train.use_timm_scheduler = True
        if hasattr(args, "channels_last") and args.channels_last:
            self.train.channels_last = True
        if hasattr(args, "model_ema") and args.model_ema:
            self.train.model_ema = True
        if hasattr(args, "mesa") and args.mesa > 0:
            self.train.mesa = args.mesa
        if hasattr(args, "clip_mode") and args.clip_mode:
            self.train.clip_mode = args.clip_mode
        if hasattr(args, "use_bfloat16") and args.use_bfloat16:
            self.train.use_bfloat16 = True
