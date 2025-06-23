import logging
import os
import time
import argparse
from datetime import datetime
from typing import Any, Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as NativeDDP
from tensorboardX import SummaryWriter
from torch.amp import autocast
from tqdm import tqdm
from mambavision.models import create_model
from timm.loss import (
    SoftTargetCrossEntropy,
    LabelSmoothingCrossEntropy,
    JsdCrossEntropy,
)
from timm.utils import ModelEmaV2
from timm.data import Mixup

from config import Config
from dataset import build_loader
from utils import (
    setup_logger,
    set_random_seed,
    AverageMeter,
    accuracy,
    save_checkpoint,
    load_checkpoint,
)

# Check for bfloat16 support
has_bfloat16 = torch.cuda.is_bf16_supported()


def dispatch_clip_grad(parameters, value, mode="norm", norm_type=2.0):
    """Dispatch gradient clipping based on mode"""
    if mode == "norm":
        return torch.nn.utils.clip_grad_norm_(parameters, value, norm_type=norm_type)
    elif mode == "value":
        return torch.nn.utils.clip_grad_value_(parameters, value)
    else:
        return None


def train_one_epoch(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    epoch: int,
    config: Config,
    logger: logging.Logger,
    writer: SummaryWriter,
    mixup_fn: Optional[Mixup] = None,
    model_ema: Optional[ModelEmaV2] = None,
    loss_scaler: Optional[Any] = None,
    amp_autocast: Optional[Callable] = None,
) -> Tuple[float, float, float]:
    """Train for one epoch with advanced techniques"""
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    grad_norms = AverageMeter()

    model.train()

    # Disable mixup after certain epoch if specified
    if config.train.mixup_off_epoch and epoch >= config.train.mixup_off_epoch:
        if mixup_fn is not None:
            mixup_fn.mixup_enabled = False

    end = time.time()
    num_batches = len(train_loader)

    for idx, (images, targets) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}")):
        # Measure data loading time
        data_time.update(time.time() - end)

        images = images.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True)

        # Use channels_last memory format for better performance
        if config.train.channels_last:
            images = images.contiguous(memory_format=torch.channels_last)

        # Mixup augmentation
        if mixup_fn is not None:
            images, targets = mixup_fn(images, targets)

        # Forward pass with automatic mixed precision
        with amp_autocast(dtype=config.train.dtype):
            outputs = model(images)
            loss = criterion(outputs, targets)

            # MESA: Memory Efficient Sharpness-Aware optimization
            if config.train.mesa > 0.0 and model_ema is not None:
                if epoch / config.train.epochs > config.train.mesa_start_ratio:
                    with torch.no_grad():
                        ema_outputs = model_ema.module(images).detach()
                    # Knowledge distillation from EMA model
                    kd_loss = nn.KLDivLoss(reduction="batchmean")(
                        torch.log_softmax(outputs / 3.0, dim=1),
                        torch.softmax(ema_outputs / 3.0, dim=1),
                    )
                    loss += config.train.mesa * kd_loss * 50.0
        # Backward pass
        optimizer.zero_grad()
        if loss_scaler is not None:
            loss_scaler(
                loss,
                optimizer,
                clip_grad=config.train.clip_grad,
                clip_mode=config.train.clip_mode,
                parameters=model.parameters(),
                create_graph=False,
            )
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
        else:
            loss.backward()
            grad_norm = dispatch_clip_grad(
                model.parameters(), config.train.clip_grad, mode=config.train.clip_mode
            )
            optimizer.step()

        # Update EMA model
        if model_ema is not None:
            model_ema.update(model)

        # Update grad norm meter
        if grad_norm is not None:
            grad_norms.update(grad_norm.item(), images.size(0))

        # Update learning rate
        if scheduler is not None and not config.train.lr_ep:
            scheduler.step_update(num_updates=(epoch * num_batches) + idx + 1)

        losses.update(loss.item(), images.size(0))

        # Measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        # Log to tensorboard
        if idx % config.train.log_freq == 0:
            global_step = epoch * len(train_loader) + idx

            if writer:
                writer.add_scalar("train/loss", losses.val, global_step)
                writer.add_scalar(
                    "train/lr", optimizer.param_groups[0]["lr"], global_step
                )
                writer.add_scalar("train/grad_norm", grad_norms.val, global_step)

            logger.info(
                f"Epoch: [{epoch}][{idx}/{len(train_loader)}]\t"
                f"Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t"
                f"Data {data_time.val:.3f} ({data_time.avg:.3f})\t"
                f"Loss {losses.val:.4f} ({losses.avg:.4f})\t"
                f"Grad {grad_norms.val:.4f} ({grad_norms.avg:.4f})\t"
                f"LR {optimizer.param_groups[0]['lr']:.6f}"  # Add this line
            )
    return losses.avg, grad_norms.avg


@torch.no_grad()
def validate(
    model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    epoch: int,
    config: Config,
    logger: logging.Logger,
    writer: Optional[SummaryWriter] = None,
    amp_autocast: Optional[Callable] = None,
    log_suffix: str = "",
) -> Tuple[float, float]:
    """Validate model with optional EMA model"""
    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    model.eval()

    val_criterion = nn.CrossEntropyLoss().cuda()

    end = time.time()
    for images, targets in tqdm(val_loader, desc=f"Validation{log_suffix}"):
        images = images.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True)

        if config.train.channels_last:
            images = images.contiguous(memory_format=torch.channels_last)

        # Forward pass
        with amp_autocast(dtype=config.train.dtype):
            outputs = model(images)
            loss = val_criterion(outputs, targets)

        # Measure accuracy and record loss
        acc1, acc5 = accuracy(outputs, targets, topk=(1, 5))
        losses.update(loss.item(), images.size(0))
        top1.update(acc1[0], images.size(0))
        top5.update(acc5[0], images.size(0))

        # Measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

    logger.info(
        f"Validation{log_suffix}: [{epoch}]\t"
        f"Time {batch_time.avg:.3f}\t"
        f"Loss {losses.avg:.4f}\t"
        f"Acc@1 {top1.avg:.3f}\t"
        f"Acc@5 {top5.avg:.3f}"
    )

    if writer:
        suffix = log_suffix.replace(" ", "_").replace("(", "").replace(")", "")
        writer.add_scalar(f"val{suffix}/loss", losses.avg, epoch)
        writer.add_scalar(f"val{suffix}/acc1", top1.avg, epoch)
        writer.add_scalar(f"val{suffix}/acc5", top5.avg, epoch)

    return losses.avg, top1.avg


def build_optimizer_v2(model: nn.Module, config: Config):
    """Build optimizer with advanced features"""
    from timm.optim import create_optimizer_v2

    # Prepare optimizer arguments
    opt_args = dict(
        opt=config.train.optimizer,
        lr=config.train.lr,
        weight_decay=config.train.weight_decay,
        momentum=config.train.momentum if hasattr(config.train, "momentum") else 0.9,
    )

    # Add advanced optimizer parameters
    if hasattr(config.train, "opt_eps"):
        opt_args["eps"] = config.train.opt_eps
    if hasattr(config.train, "opt_betas"):
        opt_args["betas"] = config.train.opt_betas
    if hasattr(config.train, "layer_decay") and config.train.layer_decay:
        opt_args["layer_decay"] = config.train.layer_decay

    return create_optimizer_v2(model, **opt_args)


def build_scheduler_v2(
    optimizer: optim.Optimizer, config: Config, n_iter_per_epoch: int
):
    """Build learning rate scheduler with advanced features"""
    from timm.scheduler import create_scheduler

    # Prepare scheduler arguments
    sched_args = argparse.Namespace(
        sched=config.train.scheduler,
        lr=config.train.lr,
        epochs=config.train.epochs,
        min_lr=config.train.min_lr,
        warmup_lr=config.train.warmup_lr,
        warmup_epochs=config.train.warmup_epochs,
        cooldown_epochs=getattr(config.train, "cooldown_epochs", 0),
        patience_epochs=getattr(config.train, "patience_epochs", 10),
        decay_epochs=getattr(config.train, "decay_epochs", 30),
        decay_rate=getattr(config.train, "decay_rate", 0.1),
        lr_noise=getattr(config.train, "lr_noise", None),
        lr_noise_pct=getattr(config.train, "lr_noise_pct", 0.67),
        lr_noise_std=getattr(config.train, "lr_noise_std", 1.0),
        lr_cycle_mul=getattr(config.train, "lr_cycle_mul", 1.0),
        lr_cycle_decay=getattr(config.train, "lr_cycle_decay", 0.5),
        lr_cycle_limit=getattr(config.train, "lr_cycle_limit", 1),
        lr_k_decay=getattr(config.train, "lr_k_decay", 1.0),
    )

    lr_scheduler, num_epochs = create_scheduler(sched_args, optimizer)
    return lr_scheduler, num_epochs


def main(config: Config):
    """Main training function with advanced techniques"""
    # Setup logger
    os.makedirs(config.train.log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(config.train.log_dir, f"train_{timestamp}.log")
    logger = setup_logger("train", log_file)

    # Log config
    logger.info(f"Config:\n{config}")

    # Set random seed
    set_random_seed(config.seed, config.deterministic)

    # Determine data type for AMP
    if (
        hasattr(config.train, "use_bfloat16")
        and config.train.use_bfloat16
        and has_bfloat16
    ):
        config.train.dtype = torch.bfloat16
        logger.info("Using bfloat16 precision")
    else:
        config.train.dtype = torch.float16
        logger.info("Using float16 precision")

    # Build data loader
    logger.info("Building data loader...")
    train_loader, val_loader, mixup_fn = build_loader(config)
    logger.info(f"Train dataset: {len(train_loader.dataset)} samples")
    logger.info(f"Val dataset: {len(val_loader.dataset)} samples")

    # Enhanced Mixup configuration
    if mixup_fn is None and (config.data.mixup > 0 or config.data.cutmix > 0):
        mixup_fn = Mixup(
            mixup_alpha=config.data.mixup,
            cutmix_alpha=config.data.cutmix,
            cutmix_minmax=getattr(config.data, "cutmix_minmax", None),
            prob=getattr(config.data, "mixup_prob", 1.0),
            switch_prob=getattr(config.data, "mixup_switch_prob", 0.5),
            mode=getattr(config.data, "mixup_mode", "batch"),
            label_smoothing=config.train.label_smoothing,
            num_classes=config.model.num_classes,
        )

    # Build model
    logger.info(f"Creating model: {config.model.name}")
    model = create_model(
        config.model.name,
        pretrained=config.model.pretrained,
        num_classes=config.model.num_classes,
        drop_rate=config.model.drop_rate,
        drop_path_rate=config.model.drop_path_rate,
        checkpoint_path=getattr(config.model, "initial_checkpoint", ""),
    )
    model = model.cuda()

    # Enable channels_last memory format
    if config.train.channels_last:
        model = model.to(memory_format=torch.channels_last)

    logger.info(f"Model {config.model.name} created")
    # Build optimizer with advanced features
    if hasattr(config.train, "use_timm_optimizer") and config.train.use_timm_optimizer:
        optimizer = build_optimizer_v2(model, config)
    else:
        optimizer = build_optimizer(model, config)

    # Build scheduler with advanced features
    if hasattr(config.train, "use_timm_scheduler") and config.train.use_timm_scheduler:
        scheduler, num_epochs = build_scheduler_v2(optimizer, config, len(train_loader))
        config.train.epochs = num_epochs  # Update epochs based on scheduler
    else:
        scheduler = build_scheduler(optimizer, config, len(train_loader))

    # Build criterion with advanced loss functions
    if mixup_fn is not None:
        # Smooth cross entropy for mixup
        criterion = SoftTargetCrossEntropy().cuda()
    elif hasattr(config.train, "jsd_loss") and config.train.jsd_loss:
        # Jensen-Shannon Divergence loss
        criterion = JsdCrossEntropy(
            num_splits=getattr(config.data, "aug_splits", 0),
            smoothing=config.train.label_smoothing,
        ).cuda()
    elif config.train.label_smoothing > 0:
        criterion = LabelSmoothingCrossEntropy(
            smoothing=config.train.label_smoothing
        ).cuda()
    else:
        criterion = nn.CrossEntropyLoss().cuda()

    # Build scaler for AMP
    if config.train.amp:
        if hasattr(config.train, "use_native_amp") and config.train.use_native_amp:
            from timm.utils import NativeScaler

            loss_scaler = NativeScaler()
            amp_autocast = torch.cuda.amp.autocast
            logger.info("Using native PyTorch AMP")
        else:
            loss_scaler = None

            def amp_autocast(dtype):
                return autocast("cuda", enabled=True, dtype=dtype)

            logger.info("Using torch.amp GradScaler")
    else:
        loss_scaler = None

        def amp_autocast(dtype):
            return autocast("cuda", enabled=False)

        logger.info("AMP disabled, training in float32")

    # Setup Model EMA (Exponential Moving Average)
    model_ema = None
    if hasattr(config.train, "model_ema") and config.train.model_ema:
        model_ema = ModelEmaV2(
            model,
            decay=getattr(config.train, "model_ema_decay", 0.9998),
            device="cpu"
            if getattr(config.train, "model_ema_force_cpu", False)
            else None,
        )
        logger.info(f"Using Model EMA with decay={model_ema.decay}")

    # Distributed training setup
    if config.distributed:
        if hasattr(config.train, "sync_bn") and config.train.sync_bn:
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
            logger.info("Converted model to use Synchronized BatchNorm")

        model = NativeDDP(
            model,
            device_ids=[config.local_rank],
            broadcast_buffers=not getattr(config.train, "no_ddp_bb", False),
        )
        logger.info("Using native Torch DistributedDataParallel")

    # Resume from checkpoint
    start_epoch = config.train.start_epoch
    best_metric = 0
    if config.train.resume:
        start_epoch, best_metric = load_checkpoint(
            config.train.resume,
            model,
            optimizer,
            scheduler,
            logger,
            model_ema=model_ema,
            loss_scaler=loss_scaler,
        )

    # Create tensorboard writer
    writer = None
    if config.train.tensorboard:
        writer = SummaryWriter(
            os.path.join(config.train.log_dir, f"tensorboard_{timestamp}")
        )

    # Training loop
    logger.info("Start training...")

    for epoch in range(start_epoch, config.train.epochs):
        # Train for one epoch
        train_loss, train_grad_norm = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scheduler,
            epoch,
            config,
            logger,
            writer,
            mixup_fn=mixup_fn,
            model_ema=model_ema,
            loss_scaler=loss_scaler,
            amp_autocast=amp_autocast,
        )
        # Validate
        val_loss, val_acc = validate(
            model,
            val_loader,
            epoch,
            config,
            logger,
            writer,
            amp_autocast=amp_autocast,
        )

        # Validate EMA model if available
        if model_ema is not None and not getattr(
            config.train, "model_ema_force_cpu", False
        ):
            ema_val_loss, ema_val_acc = validate(
                model_ema.module,
                val_loader,
                epoch,
                config,
                logger,
                writer,
                amp_autocast=amp_autocast,
                log_suffix=" (EMA)",
            )
            # Use EMA metrics if better
            if ema_val_acc > val_acc:
                val_acc = ema_val_acc
                val_loss = ema_val_loss

        # Log epoch-level metrics
        if writer:
            writer.add_scalar("train/epoch_grad_norm_avg", train_grad_norm, epoch)
            writer.add_scalar("train/epoch_loss", train_loss, epoch)

        # Update learning rate
        if scheduler:
            if config.train.lr_ep:
                scheduler.step(epoch + 1, val_acc)
            else:
                scheduler.step(epoch + 1)

        # Save checkpoint
        is_best = val_acc > best_metric
        best_metric = max(val_acc, best_metric)

        state = {
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler else None,
            "best_metric": best_metric,
            "config": config,
        }

        if model_ema is not None:
            state["model_ema"] = model_ema.state_dict()
        if loss_scaler is not None:
            state["amp_scaler"] = loss_scaler.state_dict()

        if (
            (epoch + 1) % config.train.save_freq == 0
            or is_best
            or epoch == config.train.epochs - 1
        ):
            save_checkpoint(
                state,
                is_best,
                config.train.checkpoint_dir,
                keep_num=config.train.keep_num_checkpoint,
                logger=logger,
            )
        logger.info(
            f"Epoch {epoch}: train_loss={train_loss:.4f}, "
            f"train_grad_norm={train_grad_norm:.4f}, "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.2f}, best_acc={best_metric:.2f}, "
            f"lr={optimizer.param_groups[0]['lr']:.6f}"
        )

    # Close writer
    if writer:
        writer.close()

    logger.info(f"Training completed. Best accuracy: {best_metric:.2f}")
    return best_metric


def build_optimizer(model: nn.Module, config: Config):
    """Build optimizer (fallback to original implementation)"""
    if config.train.optimizer == "adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=config.train.lr,
            weight_decay=config.train.weight_decay,
        )
    elif config.train.optimizer == "adamw":
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config.train.lr,
            weight_decay=config.train.weight_decay,
            eps=config.train.eps,
        )
    elif config.train.optimizer == "sgd":
        optimizer = optim.SGD(
            model.parameters(),
            lr=config.train.lr,
            momentum=config.train.momentum,
            weight_decay=config.train.weight_decay,
        )
    else:
        raise ValueError(f"Unknown optimizer: {config.train.optimizer}")

    return optimizer


def build_scheduler(optimizer: optim.Optimizer, config: Config, n_iter_per_epoch: int):
    """Build learning rate scheduler (fallback to original implementation)"""
    if config.train.scheduler == "cosine":
        from timm.scheduler import CosineLRScheduler

        scheduler = CosineLRScheduler(
            optimizer,
            t_initial=config.train.epochs * n_iter_per_epoch,
            lr_min=config.train.min_lr,
            warmup_t=config.train.warmup_epochs * n_iter_per_epoch,
            warmup_lr_init=config.train.warmup_lr,
            cycle_limit=1,
            t_in_epochs=False,
        )
    elif config.train.scheduler == "step":
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    else:
        scheduler = None

    return scheduler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optimized MambaVision Training")
    parser.add_argument("--config", type=str, default=None, help="Path to config file")
    parser.add_argument(
        "--model", type=str, default="mamba_vision_T", help="Model name"
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size")
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument(
        "--resume", type=str, default=None, help="Resume from checkpoint"
    )
    # Advanced features
    parser.add_argument(
        "--use-timm-optimizer", action="store_true", help="Use timm optimizer factory"
    )
    parser.add_argument(
        "--use-timm-scheduler", action="store_true", help="Use timm scheduler factory"
    )
    parser.add_argument(
        "--channels-last", action="store_true", help="Use channels_last memory format"
    )
    parser.add_argument("--model-ema", action="store_true", help="Enable Model EMA")
    parser.add_argument(
        "--mesa", type=float, default=0.0, help="MESA coefficient (>0 to enable)"
    )
    parser.add_argument(
        "--clip-mode",
        type=str,
        default="norm",
        help="Gradient clipping mode (norm, value, agc)",
    )
    parser.add_argument(
        "--use-bfloat16",
        action="store_true",
        help="Use bfloat16 precision if available",
    )
    args = parser.parse_args()
    # Load config
    if args.config:
        config = Config.load(args.config)
    else:
        config = Config()

    config.update_from_args(args)

    # Check for distributed training
    config.distributed = False
    config.local_rank = 0
    if "WORLD_SIZE" in os.environ:
        config.distributed = int(os.environ["WORLD_SIZE"]) > 1
        if config.distributed:
            config.local_rank = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(config.local_rank)
            torch.distributed.init_process_group(backend="nccl", init_method="env://")

    # Run training
    main(config)
