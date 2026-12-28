"""Reproducible, local-weights-only PyTorch transfer-learning experiment."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode


MODEL_NAMES = ("EfficientNetB0", "ResNet50")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _normalized_relative_path(path: str) -> str:
    return Path(path).as_posix().casefold()


def load_original_records(
    dataset_root: Path,
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Discover originals and quarantine the reviewed cross-class candidate."""
    class_names = config["class_names"]
    extensions = {suffix.casefold() for suffix in config["image_extensions"]}
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_root}")

    records: list[dict[str, Any]] = []
    for label_index, class_name in enumerate(class_names):
        class_root = dataset_root / class_name
        if not class_root.is_dir():
            raise FileNotFoundError(f"Class folder not found: {class_root}")

        class_files = sorted(
            (
                path
                for path in class_root.rglob("*")
                if path.is_file()
                and path.suffix.casefold() in extensions
                and not path.name.casefold().startswith("augmented_")
            ),
            key=lambda path: path.as_posix().casefold(),
        )
        if not class_files:
            raise ValueError(f"No original images found in {class_root}")

        records.extend(
            {
                "path": path.relative_to(dataset_root).as_posix(),
                "label": class_name,
                "label_index": label_index,
            }
            for path in class_files
        )

    expected_count = int(config["expected_original_images"])
    if len(records) != expected_count:
        raise ValueError(
            f"Expected {expected_count} original images, found {len(records)}."
        )

    record_by_path = {
        _normalized_relative_path(record["path"]): record for record in records
    }
    excluded_paths: set[str] = set()
    exclusions: list[dict[str, str]] = []

    for candidate in config["quarantine_known_near_duplicate_candidates"]:
        relative_paths = candidate["relative_paths"]
        if len(relative_paths) != 2:
            raise ValueError(
                "Each near-duplicate candidate must contain exactly two paths."
            )

        candidate_records = []
        for relative_path in relative_paths:
            key = _normalized_relative_path(relative_path)
            record = record_by_path.get(key)
            if record is None:
                raise FileNotFoundError(
                    "Configured near-duplicate candidate is not an original "
                    f"dataset file: {relative_path}"
                )
            if key in excluded_paths:
                raise ValueError(
                    f"Near-duplicate candidate is listed more than once: "
                    f"{relative_path}"
                )
            candidate_records.append(record)

        if candidate_records[0]["label"] == candidate_records[1]["label"]:
            raise ValueError(
                "The configured known candidate is expected to cross class folders."
            )

        for record in candidate_records:
            key = _normalized_relative_path(record["path"])
            excluded_paths.add(key)
            exclusions.append(
                {
                    "path": record["path"],
                    "label": record["label"],
                    "reason": candidate["reason"],
                }
            )

    retained = [
        record
        for record in records
        if _normalized_relative_path(record["path"]) not in excluded_paths
    ]
    return retained, exclusions


def make_stratified_splits(
    records: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Make deterministic stratified splits with the existing two-stage method."""
    try:
        from sklearn.model_selection import train_test_split
    except ImportError as error:
        raise RuntimeError(
            "scikit-learn is required for the configured stratified split."
        ) from error

    fractions = config["split"]
    if not np.isclose(
        fractions["train"] + fractions["validation"] + fractions["test"],
        1.0,
    ):
        raise ValueError("Train, validation, and test fractions must sum to 1.")
    if not np.isclose(fractions["validation"], fractions["test"]):
        raise ValueError(
            "The two-stage stratified split currently requires equal "
            "validation and test fractions."
        )

    labels = np.asarray([record["label_index"] for record in records])
    indices = np.arange(len(records))
    temporary_fraction = fractions["validation"] + fractions["test"]
    train_indices, temporary_indices = train_test_split(
        indices,
        test_size=temporary_fraction,
        random_state=int(config["random_seed"]),
        stratify=labels,
    )
    validation_indices, test_indices = train_test_split(
        temporary_indices,
        test_size=0.5,
        random_state=int(config["random_seed"]) + 1,
        stratify=labels[temporary_indices],
    )

    return {
        "train": [records[index] for index in train_indices],
        "validation": [records[index] for index in validation_indices],
        "test": [records[index] for index in test_indices],
    }


def resolve_local_weights(
    project_root: Path,
    config: dict[str, Any],
) -> dict[str, Path]:
    """Require local torchvision checkpoints; never ask torchvision to download."""
    paths: dict[str, Path] = {}
    missing: list[str] = []
    for model_name in MODEL_NAMES:
        configured_path = Path(
            config["models"][model_name]["local_imagenet_weights"]
        ).expanduser()
        weight_path = (
            configured_path
            if configured_path.is_absolute()
            else project_root / configured_path
        )
        if not weight_path.is_file():
            missing.append(f"{model_name}: {weight_path}")
        paths[model_name] = weight_path

    if missing:
        raise FileNotFoundError(
            "Local PyTorch ImageNet checkpoint(s) are missing. No weights "
            "will be downloaded:\n  " + "\n  ".join(missing)
        )
    return paths


def _load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"Could not read local checkpoint {path}: {error}") from error
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict) or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor)
        for key, value in state.items()
    ):
        raise ValueError(f"Checkpoint is not a tensor state dictionary: {path}")
    if state and all(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    return state


def _load_and_letterbox(path: Path, image_size: int) -> Image.Image:
    with Image.open(path) as source:
        rgba = source.convert("RGBA")
        white_background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(white_background, rgba).convert("RGB")
        resized = ImageOps.contain(
            rgb,
            (image_size, image_size),
            method=Image.Resampling.LANCZOS,
        )
        canvas = Image.new("RGB", (image_size, image_size), (255, 255, 255))
        offset = (
            (image_size - resized.width) // 2,
            (image_size - resized.height) // 2,
        )
        canvas.paste(resized, offset)
        return canvas


class FingerprintDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        records: list[dict[str, Any]],
        dataset_root: Path,
        config: dict[str, Any],
        *,
        training: bool,
    ) -> None:
        self.records = records
        self.dataset_root = dataset_root
        self.image_size = int(config["image_size"])
        self.training = training
        augmentation = config["augmentation"]
        zoom = float(augmentation["zoom_factor"])
        self.augment = transforms.RandomAffine(
            degrees=float(augmentation["rotation_factor"]) * 360.0,
            translate=(
                float(augmentation["translation_factor"]),
                float(augmentation["translation_factor"]),
            ),
            scale=(1.0 - zoom, 1.0 + zoom),
            interpolation=InterpolationMode.BILINEAR,
            fill=(255, 255, 255),
        )
        self.to_tensor = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        image = _load_and_letterbox(
            self.dataset_root / record["path"],
            self.image_size,
        )
        if self.training:
            image = self.augment(image)
        tensor = self.to_tensor(image)
        label = torch.tensor(record["label_index"], dtype=torch.long)
        return tensor, label


def make_data_loader(
    records: list[dict[str, Any]],
    dataset_root: Path,
    config: dict[str, Any],
    *,
    training: bool,
    device: torch.device,
    seed: int,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    dataset = FingerprintDataset(
        records,
        dataset_root,
        config,
        training=training,
    )
    workers = int(config["num_workers"])
    generator = torch.Generator()
    generator.manual_seed(seed)
    options: dict[str, Any] = {
        "dataset": dataset,
        "batch_size": int(config["batch_size"]),
        "shuffle": training,
        "num_workers": workers,
        "pin_memory": device.type == "cuda"
        and bool(config["pin_memory"]),
        "persistent_workers": workers > 0,
        "drop_last": False,
        "generator": generator,
    }
    if workers > 0:
        options["prefetch_factor"] = int(config["prefetch_factor"])
    return DataLoader(**options)


def build_model(
    model_name: str,
    weight_path: Path,
    config: dict[str, Any],
) -> nn.Module:
    if model_name == "EfficientNetB0":
        model = models.efficientnet_b0(weights=None)
        state = _load_state_dict(weight_path)
        model.load_state_dict(state, strict=True)
        input_features = model.classifier[-1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(float(config["head"]["dropout"])),
            nn.Linear(input_features, len(config["class_names"])),
        )
    elif model_name == "ResNet50":
        model = models.resnet50(weights=None)
        state = _load_state_dict(weight_path)
        model.load_state_dict(state, strict=True)
        input_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(float(config["head"]["dropout"])),
            nn.Linear(input_features, len(config["class_names"])),
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return model


def configure_frozen_backbone(model: nn.Module, model_name: str) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    head = model.classifier if model_name == "EfficientNetB0" else model.fc
    for parameter in head.parameters():
        parameter.requires_grad = True


def configure_partial_finetuning(
    model: nn.Module,
    model_name: str,
    config: dict[str, Any],
) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False

    if model_name == "EfficientNetB0":
        block_count = int(config["models"][model_name]["fine_tune_last_blocks"])
        feature_blocks = list(model.features.children())
        if block_count < 1 or block_count > len(feature_blocks):
            raise ValueError(
                f"Invalid EfficientNetB0 fine-tune block count: {block_count}"
            )
        for block in feature_blocks[-block_count:]:
            for parameter in block.parameters():
                parameter.requires_grad = True
        head = model.classifier
    else:
        stages = config["models"][model_name]["fine_tune_stages"]
        if not stages:
            raise ValueError("ResNet50 must fine-tune at least one residual stage.")
        for stage_name in stages:
            if stage_name not in {"layer1", "layer2", "layer3", "layer4"}:
                raise ValueError(f"Invalid ResNet50 stage: {stage_name}")
            for parameter in getattr(model, stage_name).parameters():
                parameter.requires_grad = True
        head = model.fc

    for parameter in head.parameters():
        parameter.requires_grad = True


def _set_batch_norm_eval(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def confusion_and_metrics(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    class_count: int,
) -> tuple[np.ndarray, dict[str, float]]:
    matrix = np.zeros((class_count, class_count), dtype=np.int64)
    np.add.at(matrix, (true_labels, predicted_labels), 1)
    true_positive = np.diag(matrix).astype(np.float64)
    support = matrix.sum(axis=1).astype(np.float64)
    predicted_count = matrix.sum(axis=0).astype(np.float64)
    precision = np.divide(
        true_positive,
        predicted_count,
        out=np.zeros_like(true_positive),
        where=predicted_count != 0,
    )
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros_like(true_positive),
        where=support != 0,
    )
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )
    total = max(int(matrix.sum()), 1)
    metrics = {
        "accuracy": float(true_positive.sum() / total),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=support))
        if support.sum()
        else 0.0,
    }
    return matrix, metrics


def classification_report_rows(
    matrix: np.ndarray,
    class_names: list[str],
) -> list[dict[str, Any]]:
    true_positive = np.diag(matrix).astype(np.float64)
    support = matrix.sum(axis=1).astype(np.int64)
    predicted_count = matrix.sum(axis=0).astype(np.float64)
    precision = np.divide(
        true_positive,
        predicted_count,
        out=np.zeros_like(true_positive),
        where=predicted_count != 0,
    )
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros_like(true_positive),
        where=support != 0,
    )
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )
    rows = [
        {
            "class_or_average": class_name,
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1_score": float(f1[index]),
            "support": int(support[index]),
        }
        for index, class_name in enumerate(class_names)
    ]
    total_support = int(support.sum())
    rows.extend(
        [
            {
                "class_or_average": "macro avg",
                "precision": float(precision.mean()),
                "recall": float(recall.mean()),
                "f1_score": float(f1.mean()),
                "support": total_support,
            },
            {
                "class_or_average": "weighted avg",
                "precision": float(np.average(precision, weights=support))
                if total_support
                else 0.0,
                "recall": float(np.average(recall, weights=support))
                if total_support
                else 0.0,
                "f1_score": float(np.average(f1, weights=support))
                if total_support
                else 0.0,
                "support": total_support,
            },
        ]
    )
    return rows


def _autocast(device: torch.device, enabled: bool) -> Any:
    return torch.amp.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=enabled,
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_enabled: bool,
    class_count: int,
) -> dict[str, float]:
    model.train()
    _set_batch_norm_eval(model)
    true_batches: list[np.ndarray] = []
    predicted_batches: list[np.ndarray] = []
    total_loss = 0.0
    total_examples = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = int(labels.shape[0])
        total_loss += float(loss.detach()) * batch_size
        total_examples += batch_size
        true_batches.append(labels.detach().cpu().numpy())
        predicted_batches.append(logits.detach().argmax(dim=1).cpu().numpy())

    _, metrics = confusion_and_metrics(
        np.concatenate(true_batches),
        np.concatenate(predicted_batches),
        class_count,
    )
    metrics["loss"] = total_loss / max(total_examples, 1)
    return metrics


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    amp_enabled: bool,
    class_count: int,
) -> tuple[dict[str, float], np.ndarray]:
    model.eval()
    true_batches: list[np.ndarray] = []
    predicted_batches: list[np.ndarray] = []
    total_loss = 0.0
    total_examples = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with _autocast(device, amp_enabled):
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
        batch_size = int(labels.shape[0])
        total_loss += float(loss) * batch_size
        total_examples += batch_size
        true_batches.append(labels.cpu().numpy())
        predicted_batches.append(logits.argmax(dim=1).cpu().numpy())

    matrix, metrics = confusion_and_metrics(
        np.concatenate(true_batches),
        np.concatenate(predicted_batches),
        class_count,
    )
    metrics["loss"] = total_loss / max(total_examples, 1)
    return metrics, matrix


def save_checkpoint(model: nn.Module, path: Path) -> None:
    torch.save(
        {name: value.detach().cpu() for name, value in model.state_dict().items()},
        path,
    )


def load_checkpoint(model: nn.Module, path: Path, device: torch.device) -> None:
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)


def run_training_stage(
    model: nn.Module,
    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    validation_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    class_weights: torch.Tensor,
    *,
    model_name: str,
    stage_name: str,
    device: torch.device,
    amp_enabled: bool,
    class_count: int,
    learning_rate: float,
    epochs: int,
    patience: int,
    min_delta: float,
    checkpoint_path: Path,
) -> tuple[list[dict[str, Any]], float, float]:
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if not trainable_parameters:
        raise ValueError("No trainable parameters are configured for this stage.")
    optimizer = torch.optim.Adam(trainable_parameters, lr=learning_rate)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    best_checkpoint_score = float("-inf")
    best_early_stopping_score = float("-inf")
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []
    stage_started = time.perf_counter()

    for epoch in range(epochs):
        epoch_started = time.perf_counter()
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            scaler,
            device,
            amp_enabled,
            class_count,
        )
        validation_metrics, _ = evaluate_model(
            model,
            validation_loader,
            device,
            amp_enabled,
            class_count,
        )
        row: dict[str, Any] = {"epoch": epoch + 1}
        row.update({f"train_{key}": value for key, value in train_metrics.items()})
        row.update(
            {f"validation_{key}": value for key, value in validation_metrics.items()}
        )
        history.append(row)

        validation_f1 = validation_metrics["macro_f1"]
        checkpoint_saved = False
        stop_early = False
        if validation_f1 > best_checkpoint_score:
            best_checkpoint_score = validation_f1
            save_checkpoint(model, checkpoint_path)
            checkpoint_saved = True
        if validation_f1 > best_early_stopping_score + min_delta:
            best_early_stopping_score = validation_f1
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            stop_early = epochs_without_improvement >= patience

        epoch_duration = time.perf_counter() - epoch_started
        elapsed = time.perf_counter() - stage_started
        print(
            f"[{model_name} | {stage_name}] Epoch {epoch + 1}/{epochs}\n"
            f"  Train: loss={train_metrics['loss']:.4f}, "
            f"accuracy={train_metrics['accuracy']:.4f}, "
            f"macro F1={train_metrics['macro_f1']:.4f}\n"
            f"  Validation: loss={validation_metrics['loss']:.4f}, "
            f"accuracy={validation_metrics['accuracy']:.4f}, "
            f"macro F1={validation_f1:.4f}\n"
            f"  Epoch duration={epoch_duration:.2f}s, "
            f"stage elapsed={elapsed:.2f}s",
            flush=True,
        )
        if checkpoint_saved:
            print(
                f"[{model_name} | {stage_name}] New best validation macro F1 "
                f"{best_checkpoint_score:.4f}; checkpoint saved to "
                f"{checkpoint_path}.",
                flush=True,
            )
        if stop_early:
            print(
                f"[{model_name} | {stage_name}] Early stopping after epoch "
                f"{epoch + 1}: validation macro F1 did not improve by at least "
                f"{min_delta:.4f} for {patience} consecutive epochs "
                f"(best checkpoint macro F1={best_checkpoint_score:.4f}).",
                flush=True,
            )
            break

    if not checkpoint_path.is_file():
        raise RuntimeError(f"No best-validation checkpoint was written: {checkpoint_path}")
    load_checkpoint(model, checkpoint_path, device)
    return history, best_checkpoint_score, time.perf_counter() - stage_started


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def save_learning_curves(
    history: list[dict[str, Any]],
    output_path: Path,
    model_name: str,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError(
            "matplotlib is required to save learning-curve plots."
        ) from error

    epochs = [int(row["epoch"]) for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(
        epochs,
        [row["validation_loss"] for row in history],
        label="validation",
    )
    axes[1].plot(
        epochs,
        [row["train_macro_f1"] for row in history],
        label="train",
    )
    axes[1].plot(
        epochs,
        [row["validation_macro_f1"] for row in history],
        label="validation",
    )
    axes[0].set_title("Loss")
    axes[1].set_title("Macro F1")
    figure.suptitle(model_name)
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.legend()
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def write_split_files(
    output_directory: Path,
    splits: dict[str, list[dict[str, Any]]],
    exclusions: list[dict[str, str]],
    config: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    manifest = [
        {
            "split": split_name,
            "path": record["path"],
            "label": record["label"],
            "label_index": record["label_index"],
        }
        for split_name, records in splits.items()
        for record in records
    ]
    write_csv(
        output_directory / "split_manifest.csv",
        manifest,
        ["split", "path", "label", "label_index"],
    )
    write_csv(
        output_directory / "excluded_candidates.csv",
        exclusions,
        ["path", "label", "reason"],
    )
    write_json(output_directory / "experiment_config.json", config)
    write_json(output_directory / "run_metadata.json", metadata)


def _require_plotting_and_split_dependencies() -> None:
    try:
        import matplotlib  # noqa: F401
        from sklearn.model_selection import train_test_split  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            "The training pipeline requires matplotlib and scikit-learn; "
            "see requirements.txt."
        ) from error


def run_experiment(
    project_root: Path,
    config: dict[str, Any],
) -> None:
    _require_plotting_and_split_dependencies()
    weight_paths = resolve_local_weights(project_root, config)
    dataset_root = (project_root / config["dataset_dir"]).resolve()
    records, exclusions = load_original_records(dataset_root, config)
    splits = make_stratified_splits(records, config)
    if any(not split_records for split_records in splits.values()):
        raise ValueError("The configured split produced an empty partition.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda" and bool(config["mixed_precision"])
    seed = int(config["random_seed"])
    seed_everything(seed)

    output_directory = project_root / config["output_dir"]
    checkpoint_directory = output_directory / "checkpoints"
    output_directory.mkdir(parents=True, exist_ok=True)
    checkpoint_directory.mkdir(parents=True, exist_ok=True)

    metadata = {
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "mixed_precision_enabled": amp_enabled,
        "random_seed": seed,
        "subject_ids_available": False,
        "subject_independent_split_guaranteed": False,
        "labels_medically_verified": False,
        "known_cross_class_candidates_quarantined": len(exclusions),
        "split_counts": {name: len(items) for name, items in splits.items()},
        "test_evaluated_once": False,
        "class_weights_fit_on_training_data": True,
        "learned_preprocessing_used": False,
        "preprocessing_note": (
            "White alpha compositing, aspect-preserving letterboxing, "
            "ImageNet RGB normalization, and train-only geometric augmentation."
        ),
    }
    write_split_files(
        output_directory,
        splits,
        exclusions,
        config,
        metadata,
    )

    train_labels = np.asarray(
        [record["label_index"] for record in splits["train"]],
        dtype=np.int64,
    )
    class_count = len(config["class_names"])
    class_counts = np.bincount(train_labels, minlength=class_count)
    if np.any(class_counts == 0):
        raise ValueError("Every class must be represented in the training split.")
    class_weights = len(train_labels) / (class_count * class_counts.astype(np.float64))
    class_weights_tensor = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device,
    )
    write_json(
        output_directory / "training_class_weights.json",
        {
            class_name: float(class_weights[index])
            for index, class_name in enumerate(config["class_names"])
        },
    )

    train_loader = make_data_loader(
        splits["train"],
        dataset_root,
        config,
        training=True,
        device=device,
        seed=seed,
    )
    validation_loader = make_data_loader(
        splits["validation"],
        dataset_root,
        config,
        training=False,
        device=device,
        seed=seed + 1,
    )
    training_config = config["training"]
    comparison: list[dict[str, Any]] = []
    model_histories: dict[str, list[dict[str, Any]]] = {}
    checkpoint_map: dict[str, Path] = {}

    for model_index, model_name in enumerate(MODEL_NAMES):
        seed_everything(seed + model_index)
        build_start = time.perf_counter()
        model = build_model(model_name, weight_paths[model_name], config).to(device)
        model_build_seconds = time.perf_counter() - build_start
        model_checkpoint_directory = checkpoint_directory / model_name
        model_checkpoint_directory.mkdir(parents=True, exist_ok=True)
        frozen_checkpoint = model_checkpoint_directory / "frozen_best.pth"
        finetuned_checkpoint = model_checkpoint_directory / "finetuned_best.pth"

        configure_frozen_backbone(model, model_name)
        frozen_history, frozen_f1, frozen_seconds = run_training_stage(
            model,
            train_loader,
            validation_loader,
            class_weights_tensor,
            model_name=model_name,
            stage_name="Frozen",
            device=device,
            amp_enabled=amp_enabled,
            class_count=class_count,
            learning_rate=float(training_config["frozen_learning_rate"]),
            epochs=int(training_config["frozen_epochs"]),
            patience=int(training_config["early_stopping_patience"]),
            min_delta=float(training_config["early_stopping_min_delta"]),
            checkpoint_path=frozen_checkpoint,
        )

        configure_partial_finetuning(model, model_name, config)
        finetuned_history, finetuned_f1, finetuned_seconds = run_training_stage(
            model,
            train_loader,
            validation_loader,
            class_weights_tensor,
            model_name=model_name,
            stage_name="Fine-tuning",
            device=device,
            amp_enabled=amp_enabled,
            class_count=class_count,
            learning_rate=float(training_config["fine_tune_learning_rate"]),
            epochs=int(training_config["fine_tune_epochs"]),
            patience=int(training_config["early_stopping_patience"]),
            min_delta=float(training_config["early_stopping_min_delta"]),
            checkpoint_path=finetuned_checkpoint,
        )

        if frozen_f1 > finetuned_f1:
            best_checkpoint = frozen_checkpoint
            best_stage = "frozen"
        else:
            best_checkpoint = finetuned_checkpoint
            best_stage = "fine_tuned"
        load_checkpoint(model, best_checkpoint, device)
        validation_start = time.perf_counter()
        validation_metrics, _ = evaluate_model(
            model,
            validation_loader,
            device,
            amp_enabled,
            class_count,
        )
        validation_inference_seconds = time.perf_counter() - validation_start
        history = [
            {"stage": "frozen", **row} for row in frozen_history
        ] + [
            {
                "stage": "fine_tuned",
                **{
                    **row,
                    "epoch": int(row["epoch"]) + len(frozen_history),
                },
            }
            for row in finetuned_history
        ]
        model_histories[model_name] = history
        checkpoint_map[model_name] = best_checkpoint
        write_csv(
            output_directory / f"{model_name}_learning_history.csv",
            history,
            [
                "stage",
                "epoch",
                "train_loss",
                "train_accuracy",
                "train_macro_precision",
                "train_macro_recall",
                "train_macro_f1",
                "train_weighted_f1",
                "validation_loss",
                "validation_accuracy",
                "validation_macro_precision",
                "validation_macro_recall",
                "validation_macro_f1",
                "validation_weighted_f1",
            ],
        )
        save_learning_curves(
            history,
            output_directory / f"{model_name}_learning_curves.png",
            model_name,
        )
        comparison.append(
            {
                "model": model_name,
                **{
                    f"validation_{metric}": value
                    for metric, value in validation_metrics.items()
                },
                "best_validation_stage": best_stage,
                "frozen_best_macro_f1": frozen_f1,
                "fine_tuned_best_macro_f1": finetuned_f1,
                "model_build_seconds": model_build_seconds,
                "training_seconds": frozen_seconds + finetuned_seconds,
                "validation_inference_seconds": validation_inference_seconds,
                "validation_seconds_per_image": (
                    validation_inference_seconds / len(splits["validation"])
                ),
                "best_checkpoint": best_checkpoint.relative_to(
                    project_root
                ).as_posix(),
            }
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    selected = max(
        comparison,
        key=lambda row: (
            row["validation_macro_f1"],
            -MODEL_NAMES.index(row["model"]),
        ),
    )
    for row in comparison:
        row["selected_by_validation_macro_f1"] = row["model"] == selected["model"]
    write_csv(
        output_directory / "validation_model_comparison.csv",
        comparison,
        list(comparison[0]),
    )

    selected_name = str(selected["model"])
    selected_model = build_model(
        selected_name,
        weight_paths[selected_name],
        config,
    ).to(device)
    load_checkpoint(selected_model, checkpoint_map[selected_name], device)

    test_loader = make_data_loader(
        splits["test"],
        dataset_root,
        config,
        training=False,
        device=device,
        seed=seed + 2,
    )
    test_start = time.perf_counter()
    test_metrics, test_matrix = evaluate_model(
        selected_model,
        test_loader,
        device,
        amp_enabled,
        class_count,
    )
    test_inference_seconds = time.perf_counter() - test_start
    test_metrics.update(
        {
            "selected_model": selected_name,
            "test_inference_seconds": test_inference_seconds,
            "test_seconds_per_image": test_inference_seconds / len(splits["test"]),
            "test_images": len(splits["test"]),
            "test_evaluated_once": True,
        }
    )
    write_json(output_directory / "test_metrics.json", test_metrics)

    report_rows = classification_report_rows(test_matrix, config["class_names"])
    write_csv(
        output_directory / "test_classification_report.csv",
        report_rows,
        ["class_or_average", "precision", "recall", "f1_score", "support"],
    )
    matrix_rows = [
        {
            "true_label": class_name,
            **{
                predicted_name: int(test_matrix[row_index, column_index])
                for column_index, predicted_name in enumerate(config["class_names"])
            },
        }
        for row_index, class_name in enumerate(config["class_names"])
    ]
    write_csv(
        output_directory / "test_confusion_matrix.csv",
        matrix_rows,
        ["true_label", *config["class_names"]],
    )

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("matplotlib is required for the confusion-matrix plot.") from error
    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(test_matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(class_count),
        yticks=np.arange(class_count),
        xticklabels=config["class_names"],
        yticklabels=config["class_names"],
        xlabel="Predicted label",
        ylabel="True label",
        title=f"Test confusion matrix: {selected_name}",
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right")
    figure.tight_layout()
    figure.savefig(
        output_directory / "test_confusion_matrix.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(figure)

    metadata["selected_model"] = selected_name
    metadata["selection_metric"] = "validation_macro_f1"
    metadata["test_evaluated_once"] = True
    write_json(output_directory / "run_metadata.json", metadata)
    print(f"Selected by validation macro F1: {selected_name}")
    print(f"Validation macro F1: {selected['validation_macro_f1']:.4f}")
    print(f"Test metrics saved under: {output_directory}")


def _version_tuple(version: str) -> tuple[int, ...]:
    release = version.split("+", maxsplit=1)[0]
    return tuple(int(part) for part in release.split(".")[:3])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent
        / "configs"
        / "deep_learning.json",
        help="Path to the JSON experiment configuration.",
    )
    arguments = parser.parse_args(argv)
    project_root = Path(__file__).resolve().parent
    config_path = arguments.config
    if not config_path.is_absolute():
        config_path = project_root / config_path
    if not config_path.is_file():
        parser.error(f"Configuration file not found: {config_path}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    minimum_version = _version_tuple(config["minimum_torch_version"])
    if _version_tuple(torch.__version__) < minimum_version:
        print(
            f"PyTorch {config['minimum_torch_version']} or newer is required; "
            f"found {torch.__version__}.",
            file=sys.stderr,
        )
        return 2
    minimum_torchvision_version = _version_tuple(
        config["minimum_torchvision_version"]
    )
    if _version_tuple(torchvision.__version__) < minimum_torchvision_version:
        print(
            "torchvision "
            f"{config['minimum_torchvision_version']} or newer is required; "
            f"found {torchvision.__version__}.",
            file=sys.stderr,
        )
        return 2
    try:
        run_experiment(project_root, config)
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as error:
        print(f"Experiment preflight/training failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
