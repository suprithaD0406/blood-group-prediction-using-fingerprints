"""Exploratory analysis for the fingerprint image dataset.

Run from any working directory with:
    python run_eda.py
"""

from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


EXPECTED_CLASS_COUNT = 8
SAMPLE_IMAGES_PER_CLASS = 8
IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
FINGERPRINT_FILENAME = re.compile(
    r"^(?P<augmented>augmented_)?(?P<original_stem>cluster_\d+_\d+)$",
    re.IGNORECASE,
)
METRIC_COLUMNS = (
    "mean_intensity",
    "contrast",
    "entropy_bits",
    "laplacian_variance",
)


def calculate_metrics(gray_image: np.ndarray) -> dict[str, float]:
    """Calculate grayscale intensity, contrast, entropy, and sharpness metrics."""
    if gray_image.ndim != 2 or gray_image.size == 0:
        raise ValueError("Expected a non-empty, single-channel grayscale image.")

    histogram = np.bincount(gray_image.ravel(), minlength=256).astype(np.float64)
    probabilities = histogram[histogram > 0] / gray_image.size
    entropy = -np.sum(probabilities * np.log2(probabilities))

    return {
        "mean_intensity": float(np.mean(gray_image)),
        "contrast": float(np.std(gray_image)),
        "entropy_bits": float(entropy),
        "laplacian_variance": float(
            cv2.Laplacian(gray_image, cv2.CV_64F).var()
        ),
    }


def collect_image_metrics(
    dataset_root: Path,
) -> tuple[list[str], pd.DataFrame, list[dict[str, str]]]:
    """Read each dataset image and return per-image metrics and decoding errors."""
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_root}")

    class_directories = sorted(
        (path for path in dataset_root.iterdir() if path.is_dir()),
        key=lambda path: path.name.casefold(),
    )
    if len(class_directories) != EXPECTED_CLASS_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_CLASS_COUNT} class folders directly under "
            f"{dataset_root}, found {len(class_directories)}."
        )

    classes = [path.name for path in class_directories]
    image_paths = {
        class_directory.name: sorted(
            (
                path
                for path in class_directory.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            ),
            key=lambda path: str(path).casefold(),
        )
        for class_directory in class_directories
    }

    empty_classes = [name for name, paths in image_paths.items() if not paths]
    if empty_classes:
        raise ValueError(
            "No supported images found in class folder(s): "
            + ", ".join(empty_classes)
        )

    total_images = sum(len(paths) for paths in image_paths.values())
    records: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    processed = 0

    for class_name in classes:
        for image_path in image_paths[class_name]:
            processed += 1
            relative_path = image_path.relative_to(dataset_root)
            try:
                gray_image = cv2.imread(
                    str(image_path),
                    cv2.IMREAD_GRAYSCALE,
                )
                if gray_image is None:
                    raise ValueError("OpenCV could not decode the image.")

                records.append(
                    {
                        "class": class_name,
                        "filename": image_path.name,
                        "path": str(relative_path),
                        "image_type": (
                            "augmented"
                            if image_path.stem.casefold().startswith("augmented_")
                            else "original"
                        ),
                        "width": int(gray_image.shape[1]),
                        "height": int(gray_image.shape[0]),
                        **calculate_metrics(gray_image),
                    }
                )
            except Exception as error:
                errors.append(
                    {
                        "class": class_name,
                        "path": str(relative_path),
                        "error": f"{type(error).__name__}: {error}",
                    }
                )

            if processed % 500 == 0 or processed == total_images:
                print(f"Processed {processed}/{total_images} images")

    metrics = pd.DataFrame.from_records(records)
    if metrics.empty:
        raise RuntimeError("No readable images were available for EDA.")

    represented_classes = set(metrics["class"])
    missing_classes = sorted(set(classes) - represented_classes)
    if missing_classes:
        raise RuntimeError(
            "No readable images remain for class folder(s): "
            + ", ".join(missing_classes)
        )

    return classes, metrics, errors


def create_class_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    """Summarize each metric by class and original/augmented image type."""
    aggregations: dict[str, tuple[str, str]] = {
        "image_count": ("path", "count"),
    }
    for metric in METRIC_COLUMNS:
        aggregations[f"{metric}_mean"] = (metric, "mean")
        aggregations[f"{metric}_median"] = (metric, "median")
        aggregations[f"{metric}_std"] = (metric, "std")

    return (
        metrics.groupby(["class", "image_type"], as_index=False, observed=True)
        .agg(**aggregations)
        .sort_values(["class", "image_type"])
        .reset_index(drop=True)
    )


def compare_original_and_augmented(
    metrics: pd.DataFrame,
) -> tuple[pd.DataFrame, int, int, int]:
    """Pair files whose stems match after removing the augmented_ prefix."""
    grouped: dict[tuple[str, str], dict[str, list[dict[str, object]]]] = (
        defaultdict(lambda: {"original": [], "augmented": []})
    )
    unrecognized_augmented = 0

    for record in metrics.to_dict(orient="records"):
        match = FINGERPRINT_FILENAME.fullmatch(Path(str(record["filename"])).stem)
        if match is None:
            if record["image_type"] == "augmented":
                unrecognized_augmented += 1
            continue

        original_stem = match.group("original_stem").casefold()
        image_type = str(record["image_type"])
        grouped[(str(record["class"]), original_stem)][image_type].append(record)

    pairs: list[dict[str, object]] = []
    unmatched_originals = 0
    unmatched_augmentations = unrecognized_augmented
    ambiguous_groups = 0

    for (class_name, matching_stem), members in sorted(grouped.items()):
        originals = members["original"]
        augmentations = members["augmented"]

        if len(originals) == 1 and len(augmentations) == 1:
            original = originals[0]
            augmented = augmentations[0]
            pair: dict[str, object] = {
                "class": class_name,
                "matching_filename_stem": matching_stem,
                "original_filename": original["filename"],
                "augmented_filename": augmented["filename"],
            }
            for metric in METRIC_COLUMNS:
                original_value = float(original[metric])
                augmented_value = float(augmented[metric])
                pair[f"original_{metric}"] = original_value
                pair[f"augmented_{metric}"] = augmented_value
                pair[f"augmented_minus_original_{metric}"] = (
                    augmented_value - original_value
                )
            pairs.append(pair)
            continue

        if len(originals) > 1 or len(augmentations) > 1:
            ambiguous_groups += 1

        if not augmentations:
            unmatched_originals += len(originals)
        elif not originals:
            unmatched_augmentations += len(augmentations)
        else:
            unmatched_originals += len(originals)
            unmatched_augmentations += len(augmentations)

    return (
        pd.DataFrame.from_records(pairs),
        unmatched_originals,
        unmatched_augmentations,
        ambiguous_groups,
    )


def plot_metric_distributions(
    metrics: pd.DataFrame,
    classes: list[str],
    output_path: Path,
) -> None:
    """Plot each image metric by class and image type."""
    figure, axes = plt.subplots(2, 2, figsize=(18, 12))

    for axis, metric in zip(axes.flat, METRIC_COLUMNS):
        sns.boxplot(
            data=metrics,
            x="class",
            y=metric,
            hue="image_type",
            order=classes,
            hue_order=["original", "augmented"],
            showfliers=False,
            ax=axis,
        )
        axis.set_title(metric.replace("_", " ").title())
        axis.set_xlabel("Blood-group folder")
        axis.set_ylabel(metric.replace("_", " ").title())
        axis.tick_params(axis="x", rotation=30)

    figure.suptitle("Fingerprint image metrics by class and image type", y=1.01)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_class_samples(
    dataset_root: Path,
    metrics: pd.DataFrame,
    classes: list[str],
    output_directory: Path,
) -> None:
    """Create one deterministic contact sheet of original samples per class."""
    for class_name in classes:
        samples = (
            metrics.loc[
                (metrics["class"] == class_name)
                & (metrics["image_type"] == "original")
            ]
            .sort_values("path")
            .to_dict(orient="records")
        )
        if not samples:
            samples = (
                metrics.loc[metrics["class"] == class_name]
                .sort_values("path")
                .to_dict(orient="records")
            )

        sample_count = min(SAMPLE_IMAGES_PER_CLASS, len(samples))
        sample_indices = np.linspace(
            0,
            len(samples) - 1,
            num=sample_count,
            dtype=int,
        )
        selected_samples = [samples[index] for index in sample_indices]

        figure, axes = plt.subplots(2, 4, figsize=(12, 7))
        for index, axis in enumerate(axes.flat):
            axis.axis("off")
            if index >= len(selected_samples):
                continue

            sample_path = dataset_root / str(selected_samples[index]["path"])
            gray_image = cv2.imread(str(sample_path), cv2.IMREAD_GRAYSCALE)
            if gray_image is None:
                raise RuntimeError(
                    f"Image became unreadable while creating sample plot: "
                    f"{sample_path}"
                )
            axis.imshow(gray_image, cmap="gray", vmin=0, vmax=255)
            axis.set_title(f"Sample {index + 1}")

        figure.suptitle(f"{class_name}: fingerprint samples")
        figure.tight_layout()
        figure.savefig(
            output_directory / f"class_samples_{class_name}.png",
            dpi=160,
            bbox_inches="tight",
        )
        plt.close(figure)


def plot_paired_comparisons(pairs: pd.DataFrame, output_path: Path) -> None:
    """Plot original-versus-augmented values for matched filename stems."""
    figure, axes = plt.subplots(2, 2, figsize=(14, 12))

    if pairs.empty:
        figure.text(
            0.5,
            0.5,
            "No unambiguous original/augmented filename pairs were found.",
            ha="center",
            va="center",
            fontsize=14,
        )
        for axis in axes.flat:
            axis.set_axis_off()
    else:
        for axis, metric in zip(axes.flat, METRIC_COLUMNS):
            original_values = pairs[f"original_{metric}"]
            augmented_values = pairs[f"augmented_{metric}"]
            axis.scatter(
                original_values,
                augmented_values,
                alpha=0.65,
                s=18,
            )

            lower = float(min(original_values.min(), augmented_values.min()))
            upper = float(max(original_values.max(), augmented_values.max()))
            if lower == upper:
                margin = max(abs(lower) * 0.05, 1.0)
                lower -= margin
                upper += margin
            axis.plot([lower, upper], [lower, upper], "k--", linewidth=1)
            axis.set_xlim(lower, upper)
            axis.set_ylim(lower, upper)
            axis.set_title(metric.replace("_", " ").title())
            axis.set_xlabel(f"Original {metric.replace('_', ' ')}")
            axis.set_ylabel(f"Augmented {metric.replace('_', ' ')}")

        figure.suptitle(
            f"Original vs. augmented metrics ({len(pairs)} matched pairs)"
        )

    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def write_run_summary(
    output_path: Path,
    metrics: pd.DataFrame,
    pairs: pd.DataFrame,
    errors: list[dict[str, str]],
    unmatched_originals: int,
    unmatched_augmentations: int,
    ambiguous_groups: int,
) -> None:
    """Write the run counts and metric definitions alongside the analysis."""
    class_counts = metrics.groupby("class", observed=True).size()
    lines = [
        "Fingerprint image EDA summary",
        f"Readable images analyzed: {len(metrics)}",
        f"Decode/metric errors: {len(errors)}",
        f"Unambiguous original/augmented pairs: {len(pairs)}",
        f"Original files without a matched augmentation: {unmatched_originals}",
        f"Augmented files without a matched original: {unmatched_augmentations}",
        f"Ambiguous filename groups excluded from pairing: {ambiguous_groups}",
        "",
        "Readable image count by class folder:",
    ]
    lines.extend(f"  {class_name}: {count}" for class_name, count in class_counts.items())
    lines.extend(
        [
            "",
            "Metric definitions (computed from 8-bit grayscale pixels):",
            "  mean_intensity: mean pixel intensity on a 0-255 scale.",
            "  contrast: standard deviation of pixel intensity.",
            "  entropy_bits: Shannon entropy of the 256-bin intensity histogram.",
            "  laplacian_variance: variance of the CV_64F Laplacian response.",
            "",
            "Pairing is class-scoped and uses an exact filename stem match after",
            "removing the leading 'augmented_' prefix.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    project_root = Path(__file__).resolve().parent
    dataset_root = project_root / "dataset"
    output_directory = project_root / "results" / "eda"
    output_directory.mkdir(parents=True, exist_ok=True)

    try:
        classes, metrics, errors = collect_image_metrics(dataset_root)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"EDA failed: {error}", file=sys.stderr)
        return 1

    pairs, unmatched_originals, unmatched_augmentations, ambiguous_groups = (
        compare_original_and_augmented(metrics)
    )
    class_summary = create_class_summary(metrics)

    metrics.to_csv(output_directory / "image_metrics.csv", index=False)
    class_summary.to_csv(output_directory / "class_summary.csv", index=False)
    pairs.to_csv(output_directory / "original_augmented_comparison.csv", index=False)
    pd.DataFrame.from_records(
        errors,
        columns=["class", "path", "error"],
    ).to_csv(output_directory / "image_errors.csv", index=False)

    plot_metric_distributions(
        metrics,
        classes,
        output_directory / "metric_distributions.png",
    )
    plot_class_samples(dataset_root, metrics, classes, output_directory)
    plot_paired_comparisons(
        pairs,
        output_directory / "original_augmented_comparison.png",
    )
    write_run_summary(
        output_directory / "eda_summary.txt",
        metrics,
        pairs,
        errors,
        unmatched_originals,
        unmatched_augmentations,
        ambiguous_groups,
    )

    print(f"EDA outputs saved to: {output_directory}")
    print(f"Readable images: {len(metrics)}; errors: {len(errors)}")
    print(f"Matched original/augmented pairs: {len(pairs)}")
    if errors:
        print(
            f"Warning: {len(errors)} image(s) could not be analyzed; "
            "see image_errors.csv.",
            file=sys.stderr,
        )
    if unmatched_originals or unmatched_augmentations or ambiguous_groups:
        print(
            "Pairing notes: "
            f"{unmatched_originals} unmatched original(s), "
            f"{unmatched_augmentations} unmatched augmented image(s), "
            f"{ambiguous_groups} ambiguous group(s)."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())