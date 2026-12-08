import os
import copy
import random
import argparse
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    brier_score_loss,
    roc_curve,
    precision_recall_curve,
    balanced_accuracy_score,
    classification_report,
    average_precision_score,
)
from scipy.optimize import minimize_scalar
from tqdm import tqdm

from models import build_model


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS = "results"
MANIFEST_PATH = os.path.join(RESULTS, "split_manifest.csv")
IMAGE_SIZE = 224

# The project label convention:
# 0 = FAKE
# 1 = REAL

os.makedirs(RESULTS, exist_ok=True)


# ---------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Reproducible behavior where supported.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------
# Dataset
# Keep preprocessing consistent with infer_explain.py:
# Resize + ToTensor (no ImageNet normalization).
# ---------------------------------------------------------

class DeepfakeDataset(Dataset):
    def __init__(self, dataframe, training=False):
        self.data = dataframe.reset_index(drop=True)

        if training:
            self.transform = transforms.Compose([
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(
                    brightness=0.08,
                    contrast=0.08,
                    saturation=0.05,
                    hue=0.02,
                ),
                transforms.ToTensor(),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.ToTensor(),
            ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]

        image_path = str(row["image_path"])
        label = int(row["label"])

        try:
            with Image.open(image_path) as image_file:
                image = image_file.convert("RGB")
        except Exception as exc:
            raise RuntimeError(
                f"Could not open image: {image_path}"
            ) from exc

        image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)


# ---------------------------------------------------------
# Manifest validation
# ---------------------------------------------------------

def load_and_validate_manifest():
    if not os.path.isfile(MANIFEST_PATH):
        raise FileNotFoundError(
            f"Missing {MANIFEST_PATH}. Run dataset_prep.py first."
        )

    manifest = pd.read_csv(MANIFEST_PATH)

    required_columns = {"image_path", "label", "split"}
    missing = required_columns - set(manifest.columns)

    if missing:
        raise ValueError(
            f"Manifest is missing columns: {sorted(missing)}"
        )

    manifest["label"] = pd.to_numeric(
        manifest["label"], errors="raise"
    ).astype(int)

    if not set(manifest["label"].unique()).issubset({0, 1}):
        raise ValueError(
            "Labels must be 0 (FAKE) or 1 (REAL)."
        )

    if not set(manifest["split"].unique()).issubset(
        {"train", "val", "test"}
    ):
        raise ValueError(
            "Split values must be train, val, or test."
        )

    missing_files = [
        p for p in manifest["image_path"].astype(str)
        if not os.path.isfile(p)
    ]

    if missing_files:
        preview = "\n".join(missing_files[:10])
        raise FileNotFoundError(
            "Some image paths in split_manifest.csv do not exist:\n"
            + preview
        )

    splits = {
        name: manifest[manifest["split"] == name].copy()
        for name in ("train", "val", "test")
    }

    for split_name, frame in splits.items():
        counts = frame["label"].value_counts().to_dict()
        print(f"{split_name} counts (0=FAKE, 1=REAL): {counts}")

        if frame.empty:
            raise ValueError(f"The {split_name} split is empty.")

    for split_name in ("train", "val", "test"):
        labels = set(splits[split_name]["label"].tolist())
        if labels != {0, 1}:
            raise ValueError(
                f"The {split_name} split must contain both classes. "
                f"Found labels: {sorted(labels)}. "
                "Add more images and rerun dataset_prep.py."
            )

    return splits["train"], splits["val"], splits["test"]


# ---------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------

def collect_logits(model, loader):
    model.eval()
    all_logits = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            logits = model(images)

            all_logits.append(logits.detach().cpu())
            all_labels.append(labels.cpu())

    return (
        torch.cat(all_logits, dim=0).numpy(),
        torch.cat(all_labels, dim=0).numpy(),
    )


def probabilities_from_logits(logits, temperature=1.0):
    temperature = max(float(temperature), 1e-6)

    logits_tensor = torch.as_tensor(
        logits, dtype=torch.float64
    )

    probabilities = torch.softmax(
        logits_tensor / temperature, dim=1
    )[:, 1]

    return probabilities.numpy()


# ---------------------------------------------------------
# Temperature calibration
# Do not fit calibration parameters from tiny validation sets.
# ---------------------------------------------------------

def fit_temperature(logits, labels, minimum_per_class=20):
    labels = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels, minlength=2)

    if np.any(counts < minimum_per_class):
        print(
            "\nWARNING: Validation set has fewer than "
            f"{minimum_per_class} images in each class."
        )
        print(
            "Temperature calibration skipped; using T=1.0. "
            "A larger validation set is required for reliable calibration."
        )
        return 1.0

    logits_tensor = torch.tensor(
        logits, dtype=torch.float64
    )
    labels_tensor = torch.tensor(
        labels, dtype=torch.long
    )

    def objective(temperature):
        loss = nn.functional.cross_entropy(
            logits_tensor / float(temperature),
            labels_tensor,
        )
        return float(loss.item())

    result = minimize_scalar(
        objective,
        bounds=(0.5, 5.0),
        method="bounded",
    )

    if not result.success or not np.isfinite(result.x):
        warnings.warn("Temperature fitting failed; using T=1.0.")
        return 1.0

    return float(result.x)


# ---------------------------------------------------------
# Threshold selection
# Use 0.5 for small validation sets. Do not optimize a
# decision threshold from only a few validation examples.
# ---------------------------------------------------------

def find_best_threshold(labels, probabilities, minimum_per_class=20):
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)

    counts = np.bincount(labels, minlength=2)

    if np.any(counts < minimum_per_class):
        print(
            "\nWARNING: Validation set is too small to tune "
            "the decision threshold reliably."
        )
        print("Using the neutral threshold 0.50.")
        return 0.50

    candidates = np.linspace(0.20, 0.80, 121)
    best_threshold = 0.50
    best_score = -1.0

    for threshold in candidates:
        predictions = (probabilities >= threshold).astype(int)
        score = balanced_accuracy_score(labels, predictions)

        # Prefer a threshold closer to 0.5 when scores tie.
        if (
            score > best_score
            or (
                np.isclose(score, best_score)
                and abs(threshold - 0.5)
                < abs(best_threshold - 0.5)
            )
        ):
            best_score = score
            best_threshold = threshold

    return float(best_threshold)


# ---------------------------------------------------------
# Metrics and plots
# ---------------------------------------------------------

def calculate_metrics(labels, probabilities, threshold):
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels, predictions, labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    auc = (
        roc_auc_score(labels, probabilities)
        if len(np.unique(labels)) == 2
        else float("nan")
    )

    return {
        "Accuracy": float(accuracy_score(labels, predictions)),
        "Precision": float(
            precision_score(labels, predictions, zero_division=0)
        ),
        "Recall": float(
            recall_score(labels, predictions, zero_division=0)
        ),
        "F1": float(
            f1_score(labels, predictions, zero_division=0)
        ),
        "ROC_AUC": float(auc),
        "Specificity": float(specificity),
        "Brier": float(brier_score_loss(labels, probabilities)),
        "Threshold": float(threshold),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def save_plots(name, labels, probabilities, threshold):
    labels = np.asarray(labels, dtype=np.int64)
    predictions = (probabilities >= threshold).astype(int)

    # Confusion matrix
    cm = confusion_matrix(labels, predictions, labels=[0, 1])

    # Save the numerical confusion matrix as a CSV file too.
    cm_df = pd.DataFrame(
        cm,
        index=["Actual_FAKE", "Actual_REAL"],
        columns=["Predicted_FAKE", "Predicted_REAL"],
    )
    cm_df.to_csv(
        os.path.join(RESULTS, f"{name}_confusion_matrix.csv")
    )

    plt.figure(figsize=(7, 6))
    plt.imshow(cm, cmap="Blues")
    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted label")
    plt.ylabel("Actual label")
    plt.colorbar(label="Number of images")
    plt.xticks([0, 1], ["FAKE", "REAL"])
    plt.yticks([0, 1], ["FAKE", "REAL"])

    for row in range(2):
        for col in range(2):
            plt.text(
                col, row, str(cm[row, col]),
                ha="center", va="center"
            )

    plt.tight_layout()
    plt.savefig(
        os.path.join(RESULTS, f"{name}_cm.png"),
        dpi=250,
    )
    plt.close()

    # ROC curve
    if len(np.unique(labels)) == 2:
        fpr, tpr, _ = roc_curve(labels, probabilities)

        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, label="Model")
        plt.plot([0, 1], [0, 1], "--", label="Chance")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"{name} - ROC Curve")
        plt.legend()
        plt.tight_layout()
        plt.savefig(
            os.path.join(RESULTS, f"{name}_roc.png"),
            dpi=250,
        )
        plt.close()

    # Precision-recall curve
    precision, recall, _ = precision_recall_curve(
        labels, probabilities
    )

    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{name} - Precision-Recall Curve")
    plt.tight_layout()
    plt.savefig(
        os.path.join(RESULTS, f"{name}_pr.png"),
        dpi=250,
    )
    plt.close()


def save_training_history(name, history):
    history_df = pd.DataFrame(history)
    history_df.to_csv(
        os.path.join(RESULTS, f"{name}_history.csv"),
        index=False,
    )

    plt.figure(figsize=(7, 5))
    plt.plot(
        history_df["epoch"],
        history_df["train_loss"],
        label="Training loss",
    )
    plt.plot(
        history_df["epoch"],
        history_df["val_loss"],
        label="Validation loss",
    )
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{name} - Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        os.path.join(RESULTS, f"{name}_loss.png"),
        dpi=250,
    )
    plt.close()

    # Training and validation accuracy graph
    plt.figure(figsize=(7, 5))
    plt.plot(
        history_df["epoch"],
        history_df["train_accuracy"],
        label="Training accuracy",
    )
    plt.plot(
        history_df["epoch"],
        history_df["val_accuracy"],
        label="Validation accuracy",
    )
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.title(f"{name} - Training and Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        os.path.join(RESULTS, f"{name}_accuracy.png"),
        dpi=250,
    )
    plt.close()


def save_test_reports(name, labels, probabilities, threshold, image_paths):
    """Save classification metrics and one row per test image."""
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = (probabilities >= threshold).astype(int)

    # Per-class precision, recall, F1-score and support.
    report = classification_report(
        labels,
        predictions,
        labels=[0, 1],
        target_names=["FAKE", "REAL"],
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(
        os.path.join(RESULTS, f"{name}_classification_report.csv"),
        index=True,
        index_label="Class",
    )

    # One row per test image, preserving test-loader order.
    prediction_df = pd.DataFrame({
        "image_path": [str(path) for path in image_paths],
        "actual_label": ["REAL" if value == 1 else "FAKE" for value in labels],
        "predicted_label": [
            "REAL" if value == 1 else "FAKE" for value in predictions
        ],
        "fake_probability": 1.0 - probabilities,
        "real_probability": probabilities,
        "correct": predictions == labels,
    })
    prediction_df.to_csv(
        os.path.join(RESULTS, f"{name}_test_predictions.csv"),
        index=False,
    )

    # Compact metrics table for the dashboard.
    compact_metrics = {
        "Metric": [
            "Accuracy", "Precision", "Recall", "F1-score",
            "ROC-AUC", "PR-AUC", "Specificity", "Brier score",
            "Decision threshold", "Temperature",
        ],
        "Value": [
            accuracy_score(labels, predictions),
            precision_score(labels, predictions, zero_division=0),
            recall_score(labels, predictions, zero_division=0),
            f1_score(labels, predictions, zero_division=0),
            roc_auc_score(labels, probabilities)
            if len(np.unique(labels)) == 2 else np.nan,
            average_precision_score(labels, probabilities)
            if len(np.unique(labels)) == 2 else np.nan,
            (
                confusion_matrix(labels, predictions, labels=[0, 1])[0, 0]
                / max(
                    confusion_matrix(labels, predictions, labels=[0, 1])[0].sum(),
                    1,
                )
            ),
            brier_score_loss(labels, probabilities),
            threshold,
            np.nan,
        ],
    }
    pd.DataFrame(compact_metrics).to_csv(
        os.path.join(RESULTS, f"{name}_evaluation_summary.csv"),
        index=False,
    )


# ---------------------------------------------------------
# Training
# ---------------------------------------------------------

def train_one(
    model_name,
    seed,
    epochs,
    batch_size,
    pretrained=True,
    patience=5,
):
    seed_everything(seed)

    train_df, val_df, test_df = load_and_validate_manifest()

    train_loader = DataLoader(
        DeepfakeDataset(train_df, training=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )

    val_loader = DataLoader(
        DeepfakeDataset(val_df, training=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )

    test_loader = DataLoader(
        DeepfakeDataset(test_df, training=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )

    print(f"\nDevice: {DEVICE}")
    print(f"Model: {model_name}")
    print(f"Using pretrained weights: {pretrained}")

    try:
        model = build_model(
            model_name, pretrained=pretrained
        ).to(DEVICE)
    except Exception as exc:
        if pretrained:
            raise RuntimeError(
                "Could not create the model with pretrained weights. "
                "Check your internet connection and timm model availability. "
                "You can retry with --no-pretrained, but training from "
                "scratch with only 30 images is not recommended."
            ) from exc
        raise

    # A smaller learning rate is used for pretrained feature extractors.
    backbone_parameters = []
    classifier_parameters = []

    for name, parameter in model.named_parameters():
        if "classifier" in name:
            classifier_parameters.append(parameter)
        else:
            backbone_parameters.append(parameter)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_parameters, "lr": 1e-5},
            {"params": classifier_parameters, "lr": 1e-4},
        ],
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )

    # Balanced class weights based on training data only.
    class_counts = train_df["label"].value_counts().to_dict()
    count_fake = max(class_counts.get(0, 0), 1)
    count_real = max(class_counts.get(1, 0), 1)

    class_weights = torch.tensor(
        [
            len(train_df) / (2.0 * count_fake),
            len(train_df) / (2.0 * count_real),
        ],
        dtype=torch.float32,
        device=DEVICE,
    )

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    best_val_auc = -float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        progress = tqdm(
            train_loader,
            desc=f"{model_name} | Epoch {epoch + 1}/{epochs}",
        )

        for images, labels in progress:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            predictions = logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / max(total, 1)
        train_accuracy = correct / max(total, 1)

        # Validation loss and AUC
        model.eval()
        val_running_loss = 0.0
        val_total = 0

        val_logits_list = []
        val_labels_list = []

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(DEVICE)
                labels_device = labels.to(DEVICE)

                logits = model(images)
                loss = criterion(logits, labels_device)

                val_running_loss += loss.item() * labels.size(0)
                val_total += labels.size(0)

                val_logits_list.append(logits.cpu())
                val_labels_list.append(labels.cpu())

        val_logits = torch.cat(
            val_logits_list, dim=0
        ).numpy()
        val_labels = torch.cat(
            val_labels_list, dim=0
        ).numpy()

        val_loss = val_running_loss / max(val_total, 1)
        val_probabilities = probabilities_from_logits(
            val_logits, temperature=1.0
        )

        if len(np.unique(val_labels)) == 2:
            val_auc = float(
                roc_auc_score(val_labels, val_probabilities)
            )
        else:
            val_auc = float("nan")

        val_predictions = (val_probabilities >= 0.5).astype(int)
        val_accuracy = accuracy_score(
            val_labels, val_predictions
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "val_auc": val_auc,
        })

        print(
            f"\nEpoch {epoch + 1}: "
            f"train_loss={train_loss:.4f}, "
            f"train_acc={train_accuracy:.4f}, "
            f"val_loss={val_loss:.4f}, "
            f"val_acc={val_accuracy:.4f}, "
            f"val_auc={val_auc:.4f}"
        )

        # Select the checkpoint using validation AUC.
        score_for_selection = (
            val_auc if np.isfinite(val_auc) else -val_loss
        )

        if score_for_selection > best_val_auc:
            best_val_auc = score_for_selection
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        scheduler.step()

        if epochs_without_improvement >= patience:
            print(
                f"Early stopping: no validation improvement "
                f"for {patience} epochs."
            )
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint.")

    model.load_state_dict(best_state)
    model.eval()

    # Fit temperature and threshold using validation data only.
    val_logits, val_labels = collect_logits(model, val_loader)

    temperature = fit_temperature(
        val_logits, val_labels
    )

    calibrated_val_probabilities = probabilities_from_logits(
        val_logits, temperature
    )

    threshold = find_best_threshold(
        val_labels, calibrated_val_probabilities
    )

    print(f"\nBest epoch: {best_epoch}")
    print(f"Temperature: {temperature:.4f}")
    print(f"Decision threshold: {threshold:.4f}")

    # Save checkpoint in the format expected by infer_explain.py.
    checkpoint_path = os.path.join(
        RESULTS, f"{model_name}_seed{seed}.pth"
    )

    torch.save(
        {
            "model_name": model_name,
            "seed": seed,
            "state_dict": model.state_dict(),
            "temperature": float(temperature),
            "threshold": float(threshold),
            "image_size": IMAGE_SIZE,
            "class_to_index": {"fake": 0, "real": 1},
            "best_epoch": int(best_epoch),
            "pretrained": bool(pretrained),
        },
        checkpoint_path,
    )

    name = f"{model_name}_seed{seed}"
    save_training_history(name, history)

    # Evaluate the test set once, after all calibration decisions.
    test_logits, test_labels = collect_logits(
        model, test_loader
    )

    test_probabilities = probabilities_from_logits(
        test_logits, temperature
    )

    metrics = calculate_metrics(
        test_labels, test_probabilities, threshold
    )

    save_plots(
        name, test_labels, test_probabilities, threshold
    )

    save_test_reports(
        name=name,
        labels=test_labels,
        probabilities=test_probabilities,
        threshold=threshold,
        image_paths=test_df["image_path"].astype(str).tolist(),
    )

    # Update the summary with the fitted temperature.
    summary_path = os.path.join(RESULTS, f"{name}_evaluation_summary.csv")
    summary_df = pd.read_csv(summary_path)
    summary_df.loc[summary_df["Metric"] == "Temperature", "Value"] = temperature
    summary_df.to_csv(summary_path, index=False)

    metrics.update({
        "Model": model_name,
        "Seed": seed,
        "Temperature": float(temperature),
        "Best_Epoch": int(best_epoch),
        "Checkpoint": checkpoint_path,
    })

    print("\nTEST RESULTS")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    print(f"\nSaved checkpoint: {checkpoint_path}")
    print(f"Saved confusion matrix image: {RESULTS}/{name}_cm.png")
    print(f"Saved confusion matrix CSV: {RESULTS}/{name}_confusion_matrix.csv")
    print(f"Saved classification report: {RESULTS}/{name}_classification_report.csv")
    print(f"Saved test predictions: {RESULTS}/{name}_test_predictions.csv")
    print(f"Saved evaluation summary: {RESULTS}/{name}_evaluation_summary.csv")
    print(f"Saved accuracy graph: {RESULTS}/{name}_accuracy.png")

    return metrics


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate the deepfake detector."
    )

    parser.add_argument(
        "--models",
        nargs="+",
        default=["convnext_fft"],
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42],
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Train without pretrained weights (not recommended for tiny datasets).",
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive.")

    all_results = []

    for model_name in args.models:
        for seed in args.seeds:
            result = train_one(
                model_name=model_name,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                pretrained=not args.no_pretrained,
                patience=args.patience,
            )
            all_results.append(result)

    comparison = pd.DataFrame(all_results)
    comparison.to_csv(
        os.path.join(RESULTS, "model_comparison.csv"),
        index=False,
    )

    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC_AUC",
        "Specificity",
        "Brier",
    ]

    summary = comparison.groupby("Model")[metric_columns].agg(
        ["mean", "std"]
    )

    summary.to_csv(
        os.path.join(RESULTS, "model_summary_mean_std.csv")
    )

    print("\nFINAL MODEL COMPARISON")
    print(comparison.to_string(index=False))

    print("\nMEAN AND STANDARD DEVIATION")
    print(summary)

    print(f"\nAll results saved in: {RESULTS}")


if __name__ == "__main__":
    main()
