"""
Training script for isolated sign language recognition.
Uses STGCN model on skeleton data extracted from Israeli Sign Language videos.

Usage:
    python train.py                          # Train with defaults
    python train.py --epochs 80 --batch-size 16 --lr 0.001
    python train.py --resume checkpoints/best_model.pt  # Resume training
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend for saving plots
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, classification_report
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False
    print("WARNING: matplotlib/sklearn not installed. Training plots will be skipped.")

from dataset import (
    SignLanguageDataset,
    build_gloss_dict,
    collate_fn,
    collect_samples,
    train_val_split,
)
from model import build_model

# ── Hebrew gloss mapping (romanized → Hebrew) ──────────────────────────────
GLOSS_HEBREW = {
    "aba": "אבא", "ach": "אח", "achot": "אחות",
    "achot-miktzoa": "אחות מקצוע", "ani": "אני", "arba": "ארבע",
    "ata": "אתה", "atzuv": "עצוב", "ayef": "עייף",
    "baal": "בעל", "bank": "בנק", "bat": "בת",
    "bayit": "בית", "beitzim": "ביצים", "ben": "בן",
    "bevakasha": "בבקשה", "chadash": "חדש", "chalav": "חלב",
    "cham": "חם", "chamesh": "חמש", "chashuv": "חשוב",
    "chatima": "חתימה", "chaver-a": "חבר/ה", "choleh": "חולה",
    "doar": "דואר", "echad": "אחד", "eich": "איך",
    "eifo": "איפה", "eser": "עשר", "gadol": "גדול",
    "ima": "אמא", "ish": "איש", "isha": "אישה",
    "kama": "כמה", "kar": "קר",
    "kartis": "כרטיס", "katan": "קטן", "keev": "כאב",
    "laavod": "לעבוד", "lachutz": "לחוץ", "ladaat": "לדעת",
    "lakum": "לקום", "lalechet": "ללכת", "lama": "למה",
    "lashevet": "לשבת", "lavo": "לבוא", "leat": "לאט",
    "lechem": "לחם", "ledaber": "לדבר", "leechol": "לאכול",
    "leehov": "לאהוב", "lehafkid": "להפקיד", "lehargish": "להרגיש",
    "lehavin": "להבין", "leshalem": "לשלם", "lichtov": "לכתוב",
    "liknot": "לקנות", "likro": "לקרוא", "lilmod": "ללמוד",
    "lirot": "לראות", "lishloach": "לשלוח", "lishmoa": "לשמוע",
    "lishon": "לישון", "lishtot": "לשתות",
    "lo": "לא", "lo-chashuv": "לא חשוב", "lo-tov": "לא טוב",
    "ma": "מה", "maher": "מהר", "male": "מלא", "matai": "מתי",
    "mayim": "מים", "mevulbal": "מבולבל", "mi": "מי",
    "mishpacha": "משפחה", "nachon": "נכון", "naki": "נקי",
    "pakid": "פקיד", "peirot": "פירות", "raev": "רעב",
    "ragua": "רגוע", "rek": "רק", "rofe": "רופא", "saba": "סבא",
    "sakit": "שקית", "sameach": "שמח", "savta": "סבתא",
    "shalom": "שלום", "shalosh": "שלוש", "shem": "שם",
    "sherutim": "שירותים", "shesh": "שש", "sheva": "שבע",
    "shmone": "שמונה", "shnayim": "שניים", "slicha": "סליחה",
    "taut": "טעות", "telefon": "טלפון", "tesha": "תשע",
    "teudat-zehut": "תעודת זהות", "tinok": "תינוק", "toda": "תודה",
    "tor": "תור", "tov": "טוב", "trufa": "תרופה", "tzame": "צמא",
    "tzarich": "צריך", "yafe": "יפה", "yakar": "יקר",
    "yalda": "ילדה", "yashan": "ישן", "yeled": "ילד",
    "yerakot": "ירקות", "yesh": "יש", "zol": "זול",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Train ISL recognition model")
    parser.add_argument("--data-dir", type=str,
                        default=str(Path(__file__).resolve().parent.parent / "Skeleton-JSON" / "normalized"),
                        help="Path to normalized skeleton JSONs")
    parser.add_argument("--epochs", type=int, default=60, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--max-len", type=int, default=150, help="Max sequence length (frames)")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument("--save-dir", type=str, default="checkpoints", help="Checkpoint directory")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--patience", type=int, default=10,
                        help="Early stopping patience (epochs without improvement). 0 = disabled")
    return parser.parse_args()


def set_seed(seed):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_training_plots(history, save_dir, idx_to_gloss, all_preds, all_labels):
    """Save all training analysis plots to save_dir/plots/."""
    if not HAS_PLOT:
        print("Skipping plots (matplotlib not available)")
        return

    plots_dir = Path(save_dir) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    epochs = list(range(1, len(history["train_loss"]) + 1))

    # 1. Loss curves
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, history["train_loss"], "b-", label="Train Loss", linewidth=2)
    ax.plot(epochs, history["val_loss"], "r-", label="Val Loss", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training & Validation Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "loss_curves.png", dpi=150)
    plt.close(fig)

    # 2. Accuracy curves
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, history["train_acc"], "b-", label="Train Acc", linewidth=2)
    ax.plot(epochs, history["val_acc"], "r-", label="Val Acc", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Training & Validation Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(plots_dir / "accuracy_curves.png", dpi=150)
    plt.close(fig)

    # 3. Overfitting gap (train_acc - val_acc)
    gap = [t - v for t, v in zip(history["train_acc"], history["val_acc"])]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, gap, "m-", linewidth=2)
    ax.axhline(y=0, color="k", linestyle="--", alpha=0.5)
    ax.fill_between(epochs, 0, gap, alpha=0.2, color="magenta")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train Acc - Val Acc")
    ax.set_title("Overfitting Gap (Train - Val Accuracy)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "overfitting_gap.png", dpi=150)
    plt.close(fig)

    # 4. Learning rate schedule
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, history["lr"], "g-", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.set_title("Learning Rate Schedule")
    ax.grid(True, alpha=0.3)
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(plots_dir / "learning_rate.png", dpi=150)
    plt.close(fig)

    # 5. Combined overview (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    # Loss
    axes[0, 0].plot(epochs, history["train_loss"], "b-", label="Train")
    axes[0, 0].plot(epochs, history["val_loss"], "r-", label="Val")
    axes[0, 0].set_title("Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    # Accuracy
    axes[0, 1].plot(epochs, history["train_acc"], "b-", label="Train")
    axes[0, 1].plot(epochs, history["val_acc"], "r-", label="Val")
    axes[0, 1].set_title("Accuracy")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    # Gap
    axes[1, 0].plot(epochs, gap, "m-")
    axes[1, 0].axhline(y=0, color="k", linestyle="--", alpha=0.5)
    axes[1, 0].set_title("Overfitting Gap")
    axes[1, 0].grid(True, alpha=0.3)
    # LR
    axes[1, 1].plot(epochs, history["lr"], "g-")
    axes[1, 1].set_title("Learning Rate")
    axes[1, 1].set_yscale("log")
    axes[1, 1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "training_overview.png", dpi=150)
    plt.close(fig)

    # 6. Confusion matrix (final epoch val predictions)
    if all_preds and all_labels:
        num_classes = len(idx_to_gloss)
        cm = confusion_matrix(all_labels, all_preds, labels=list(range(num_classes)))

        fig, ax = plt.subplots(figsize=(max(16, num_classes * 0.25), max(14, num_classes * 0.25)))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title("Confusion Matrix (Final Validation)")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        fig.colorbar(im, ax=ax)
        if num_classes <= 40:
            class_names = [idx_to_gloss.get(i, str(i)) for i in range(num_classes)]
            ax.set_xticks(range(num_classes))
            ax.set_yticks(range(num_classes))
            ax.set_xticklabels(class_names, rotation=90, fontsize=6)
            ax.set_yticklabels(class_names, fontsize=6)
        fig.tight_layout()
        fig.savefig(plots_dir / "confusion_matrix.png", dpi=150)
        plt.close(fig)

        # 7. Per-class accuracy bar chart
        per_class_correct = np.zeros(num_classes)
        per_class_total = np.zeros(num_classes)
        for pred, label in zip(all_preds, all_labels):
            per_class_total[label] += 1
            if pred == label:
                per_class_correct[label] += 1

        per_class_acc = np.where(per_class_total > 0, per_class_correct / per_class_total, 0)
        sorted_idx = np.argsort(per_class_acc)

        fig, ax = plt.subplots(figsize=(12, max(8, num_classes * 0.2)))
        class_names_sorted = [idx_to_gloss.get(i, str(i)) for i in sorted_idx]
        colors = ["red" if a < 0.5 else "orange" if a < 0.8 else "green" for a in per_class_acc[sorted_idx]]
        ax.barh(range(num_classes), per_class_acc[sorted_idx], color=colors)
        ax.set_yticks(range(num_classes))
        ax.set_yticklabels(class_names_sorted, fontsize=5)
        ax.set_xlabel("Accuracy")
        ax.set_title("Per-Class Validation Accuracy")
        ax.axvline(x=0.5, color="red", linestyle="--", alpha=0.5)
        ax.axvline(x=0.8, color="orange", linestyle="--", alpha=0.5)
        ax.set_xlim(0, 1.05)
        fig.tight_layout()
        fig.savefig(plots_dir / "per_class_accuracy.png", dpi=150)
        plt.close(fig)

        # 8. Save classification report as text
        class_names_all = [idx_to_gloss.get(i, str(i)) for i in range(num_classes)]
        report = classification_report(all_labels, all_preds, target_names=class_names_all, zero_division=0)
        with open(plots_dir / "classification_report.txt", "w", encoding="utf-8") as f:
            f.write(report)

    # 9. Save raw history as JSON for later analysis
    with open(plots_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining plots saved to: {plots_dir}/")
    print(f"  - loss_curves.png")
    print(f"  - accuracy_curves.png")
    print(f"  - overfitting_gap.png")
    print(f"  - learning_rate.png")
    print(f"  - training_overview.png")
    print(f"  - confusion_matrix.png")
    print(f"  - per_class_accuracy.png")
    print(f"  - classification_report.txt")
    print(f"  - training_history.json")


def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, (skeletons, labels, lengths) in enumerate(loader):
        skeletons = skeletons.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(skeletons)
        loss = criterion(logits, labels)
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if (batch_idx + 1) % 10 == 0:
            print(f"  Epoch {epoch} [{batch_idx+1}/{len(loader)}] "
                  f"Loss: {loss.item():.4f} Acc: {correct/total:.4f}")

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for skeletons, labels, lengths in loader:
        skeletons = skeletons.to(device)
        labels = labels.to(device)

        logits = model(skeletons)
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    return total_loss / total, correct / total, all_preds, all_labels


def main():
    args = parse_args()
    set_seed(args.seed)

    # Device setup
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("WARNING: CUDA not available, falling back to CPU. Training will be slow!")
        device = torch.device("cpu")

    # Load data
    print(f"\nLoading data from: {args.data_dir}")
    gloss_to_idx, idx_to_gloss = build_gloss_dict(args.data_dir)
    num_classes = len(gloss_to_idx)
    print(f"Found {num_classes} sign classes: {list(gloss_to_idx.keys())[:10]}...")

    all_samples = collect_samples(args.data_dir)
    print(f"Total samples: {len(all_samples)}")

    if len(all_samples) == 0:
        print("ERROR: No skeleton data found! Run extract_all.py first.")
        sys.exit(1)

    train_samples, val_samples = train_val_split(all_samples, args.val_ratio, args.seed)
    print(f"Train: {len(train_samples)}, Val: {len(val_samples)}")

    train_dataset = SignLanguageDataset(train_samples, gloss_to_idx, args.max_len, augment=True)
    val_dataset = SignLanguageDataset(val_samples, gloss_to_idx, args.max_len, augment=False)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=True,
    )

    # Build model
    model = build_model(num_classes, in_channels=2, device=device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel: SignLanguageSTGCN")
    print(f"  Total params: {total_params:,}")
    print(f"  Trainable:    {trainable_params:,}")

    # Loss, optimizer, scheduler
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # Resume if requested
    start_epoch = 1
    best_val_acc = 0.0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_acc = checkpoint.get("best_val_acc", 0.0)
        print(f"Resumed from epoch {start_epoch - 1}, best val acc: {best_val_acc:.4f}")

    # Save directory
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Save class mapping
    mapping_path = save_dir / "gloss_mapping.json"
    mapping = {
        "gloss_to_idx": gloss_to_idx,
        "idx_to_gloss": idx_to_gloss,
        "gloss_hebrew": {g: GLOSS_HEBREW.get(g, g) for g in gloss_to_idx},
    }
    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)
    print(f"Saved class mapping to {mapping_path}")

    # Training loop
    print(f"\n{'='*60}")
    print(f"Training for {args.epochs} epochs (early stopping patience: {args.patience})")
    print(f"{'='*60}\n")

    epochs_without_improvement = 0

    # History tracking for plots
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
    }

    final_preds = []
    final_labels = []

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        val_loss, val_acc, val_preds, val_labels = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]

        # Track history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(lr)

        # Keep final epoch predictions for confusion matrix
        final_preds = val_preds
        final_labels = val_labels

        print(f"Epoch {epoch}/{args.epochs} ({elapsed:.1f}s) | "
              f"LR: {lr:.6f} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

        # Save best model
        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            epochs_without_improvement = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_acc": best_val_acc,
                "num_classes": num_classes,
                "gloss_to_idx": gloss_to_idx,
                "idx_to_gloss": idx_to_gloss,
            }, save_dir / "best_model.pt")
            print(f"  >> New best model saved (val_acc={val_acc:.4f})")
        else:
            epochs_without_improvement += 1

        # Early stopping
        if args.patience > 0 and epochs_without_improvement >= args.patience:
            print(f"\n  >> Early stopping: no improvement for {args.patience} epochs")
            break

        # Save periodic checkpoint every 10 epochs
        if epoch % 10 == 0:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_acc": best_val_acc,
                "num_classes": num_classes,
                "gloss_to_idx": gloss_to_idx,
                "idx_to_gloss": idx_to_gloss,
            }, save_dir / f"checkpoint_epoch{epoch}.pt")

    print(f"\n{'='*60}")
    print(f"Training complete! Best validation accuracy: {best_val_acc:.4f}")
    print(f"Best model saved at: {save_dir / 'best_model.pt'}")
    print(f"{'='*60}")

    # Save training plots and analysis
    save_training_plots(history, save_dir, idx_to_gloss, final_preds, final_labels)


if __name__ == "__main__":
    main()
