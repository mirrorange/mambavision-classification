import os
import argparse
import json

import torch
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from mambavision.models import create_model

from config import Config
from dataset import FlowerDataset, build_transform, load_class_names
from utils import setup_logger


@torch.no_grad()
def evaluate(model, dataloader, class_names, logger):
    """Evaluate model and generate classification report"""
    model.eval()

    all_predictions = []
    all_targets = []
    all_probs = []

    # Evaluate on dataset
    for images, targets in tqdm(dataloader, desc="Evaluating"):
        images = images.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True)

        # Forward pass
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)

        # Get predictions
        _, preds = outputs.max(1)

        all_predictions.extend(preds.cpu().numpy())
        all_targets.extend(targets.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    # Convert to numpy arrays
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)

    # Calculate metrics
    report = classification_report(
        all_targets, all_predictions, target_names=class_names, output_dict=True
    )

    # Print classification report
    logger.info("\nClassification Report:")
    logger.info(
        classification_report(all_targets, all_predictions, target_names=class_names)
    )

    # Calculate overall accuracy
    accuracy = (all_predictions == all_targets).mean() * 100
    logger.info(f"\nOverall Accuracy: {accuracy:.2f}%")

    # Confusion matrix
    cm = confusion_matrix(all_targets, all_predictions)

    return report, cm, all_predictions, all_targets, all_probs


def plot_confusion_matrix(cm, class_names, save_path):
    """Plot and save confusion matrix"""
    plt.figure(figsize=(12, 10))

    # Normalize confusion matrix
    cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    # Plot heatmap
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )

    plt.title("Confusion Matrix (Normalized)", fontsize=16)
    plt.xlabel("Predicted Label", fontsize=14)
    plt.ylabel("True Label", fontsize=14)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    # Save figure
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_results(report, cm, predictions, targets, probs, class_names, output_dir):
    """Save evaluation results"""
    os.makedirs(output_dir, exist_ok=True)

    # Save classification report
    with open(os.path.join(output_dir, "classification_report.json"), "w") as f:
        json.dump(report, f, indent=4)

    # Save confusion matrix
    np.save(os.path.join(output_dir, "confusion_matrix.npy"), cm)

    # Save predictions
    results = {
        "predictions": predictions.tolist(),
        "targets": targets.tolist(),
        "probabilities": probs.tolist(),
        "class_names": class_names,
    }
    with open(os.path.join(output_dir, "predictions.json"), "w") as f:
        json.dump(results, f, indent=4)

    # Plot and save confusion matrix
    plot_confusion_matrix(
        cm, class_names, os.path.join(output_dir, "confusion_matrix.png")
    )


def main(args):
    """Main evaluation function"""
    # Load config
    if args.config:
        config = Config.load(args.config)
    else:
        config = Config()

    # Setup logger
    os.makedirs(args.output_dir, exist_ok=True)
    log_file = os.path.join(args.output_dir, "evaluate.log")
    logger = setup_logger("evaluate", log_file)

    # Load class names
    class_names_file = os.path.join(config.data.data_dir, config.data.class_names_file)
    class_names = load_class_names(class_names_file)
    logger.info(f"Loaded {len(class_names)} classes")

    # Build model
    logger.info(f"Creating model: {config.model.name}")
    model = create_model(
        config.model.name,
        pretrained=False,
        num_classes=config.model.num_classes,
        drop_rate=0.0,
        drop_path_rate=0.0,
    )

    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location="cuda", weights_only=False)
    if "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model = model.cuda()
    model.eval()
    logger.info(f"Loaded checkpoint from {args.checkpoint}")

    # Build dataset and dataloader
    transform = build_transform(config, is_training=False)

    if args.split == "val":
        csv_file = config.data.val_csv
    else:
        csv_file = config.data.train_csv

    dataset = FlowerDataset(
        data_dir=config.data.data_dir,
        csv_file=csv_file,
        transform=transform,
        is_training=False,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=True,
    )

    logger.info(f"Evaluating on {len(dataset)} samples from {args.split} set")

    # Evaluate
    report, cm, predictions, targets, probs = evaluate(
        model, dataloader, class_names, logger
    )

    # Save results
    save_results(report, cm, predictions, targets, probs, class_names, args.output_dir)

    logger.info(f"Results saved to {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate MambaVision on flower dataset"
    )
    parser.add_argument("checkpoint", type=str, help="Path to checkpoint")
    parser.add_argument("--config", type=str, default=None, help="Path to config file")
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["train", "val"],
        help="Dataset split to evaluate",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./eval_results",
        help="Output directory for results",
    )

    args = parser.parse_args()
    main(args)
