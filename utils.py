import os
import torch
import numpy as np
import random
import logging
import shutil
import glob


def setup_logger(name, log_file, level=logging.INFO):
    """Setup logger"""
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")

    handler = logging.FileHandler(log_file)
    handler.setFormatter(formatter)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(handler)

    # Also log to console
    console = logging.StreamHandler()
    console.setLevel(level)
    console.setFormatter(formatter)
    logger.addHandler(console)

    return logger


def set_random_seed(seed, deterministic=True):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class AverageMeter:
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        # Handle mixup case where target is 2D (soft labels)
        if target.ndim == 2:
            # For mixup, use the argmax of soft labels as hard targets
            target = target.argmax(dim=1)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def save_checkpoint(state, is_best, checkpoint_dir, keep_num=3, logger=None):
    """Save checkpoint and manage checkpoint files"""
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Save checkpoint with epoch number
    epoch = state["epoch"]
    filepath = os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch}.pth")
    torch.save(state, filepath)

    if logger:
        logger.info(f"Saved checkpoint to {filepath}")

    # Define paths
    best_path = os.path.join(checkpoint_dir, "model_best.pth")
    latest_path = os.path.join(checkpoint_dir, "checkpoint_latest.pth")

    # Save best model
    if is_best:
        shutil.copyfile(filepath, best_path)
        if logger:
            logger.info(f"Saved best model to {best_path}")

    # Also save as latest
    shutil.copyfile(filepath, latest_path)

    # Manage checkpoint files (keep only recent ones)
    if keep_num > 0:
        # Get all checkpoint files
        checkpoint_files = glob.glob(
            os.path.join(checkpoint_dir, "checkpoint_epoch_*.pth")
        )
        checkpoint_files.sort(key=lambda x: int(x.split("_")[-1].split(".")[0]))

        # Keep best, latest and recent checkpoints
        files_to_keep = set()
        files_to_keep.add(best_path)
        files_to_keep.add(latest_path)

        # Keep recent checkpoints
        for f in checkpoint_files[-keep_num:]:
            files_to_keep.add(f)

        # Remove old checkpoints
        for f in checkpoint_files[:-keep_num]:
            if f not in files_to_keep and os.path.exists(f):
                os.remove(f)
                if logger:
                    logger.info(f"Removed old checkpoint: {f}")


def load_checkpoint(
    checkpoint_path,
    model,
    optimizer=None,
    scheduler=None,
    logger=None,
    model_ema=None,
    loss_scaler=None,
):
    """Load checkpoint - fixed to handle additional parameters"""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    # Load model state
    if "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
    else:
        model.load_state_dict(checkpoint)

    # Load optimizer state
    if optimizer and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])

    # Load scheduler state
    if scheduler and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])

    # Load model_ema state
    if model_ema and "model_ema" in checkpoint:
        model_ema.load_state_dict(checkpoint["model_ema"])

    # Load loss_scaler state
    if loss_scaler and "amp_scaler" in checkpoint:
        loss_scaler.load_state_dict(checkpoint["amp_scaler"])

    # Get start epoch and best metric
    start_epoch = checkpoint.get("epoch", 0) + 1
    best_metric = checkpoint.get("best_metric", 0)

    if logger:
        logger.info(f"Loaded checkpoint from {checkpoint_path}")
        logger.info(f"Resume from epoch {start_epoch}, best metric: {best_metric:.4f}")

    return start_epoch, best_metric
