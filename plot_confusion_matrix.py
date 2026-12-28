
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "deep_learning"

csv_path = RESULTS / "test_confusion_matrix.csv"

# Load previously saved confusion matrix
df = pd.read_csv(csv_path, index_col="true_label")

class_names = df.index.tolist()
matrix = df.to_numpy(dtype=int)

if list(df.columns) != class_names:
    raise ValueError("Row and column class orders do not match.")

# ------------------------------------------------
# 1. Raw confusion matrix
# ------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 8))

im = ax.imshow(matrix, cmap="Blues")
fig.colorbar(im, ax=ax, label="Number of images")

ax.set(
    xticks=np.arange(len(class_names)),
    yticks=np.arange(len(class_names)),
    xticklabels=class_names,
    yticklabels=class_names,
    xlabel="Predicted label",
    ylabel="True label",
    title="Test Confusion Matrix - ResNet50"
)

threshold = matrix.max() / 2

for i in range(len(class_names)):
    for j in range(len(class_names)):
        ax.text(
            j, i, str(matrix[i, j]),
            ha="center",
            va="center",
            color="white" if matrix[i, j] > threshold else "black"
        )

plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
fig.tight_layout()

fig.savefig(RESULTS / "test_confusion_matrix.png", dpi=300)
plt.show()
plt.close(fig)

# ------------------------------------------------
# 2. Normalized confusion matrix
# ------------------------------------------------

row_totals = matrix.sum(axis=1, keepdims=True)

normalized = np.divide(
    matrix,
    row_totals,
    out=np.zeros_like(matrix, dtype=float),
    where=row_totals != 0
)

fig, ax = plt.subplots(figsize=(10, 8))

im = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
fig.colorbar(im, ax=ax, label="Proportion")

ax.set(
    xticks=np.arange(len(class_names)),
    yticks=np.arange(len(class_names)),
    xticklabels=class_names,
    yticklabels=class_names,
    xlabel="Predicted label",
    ylabel="True label",
    title="Normalized Test Confusion Matrix - ResNet50"
)

for i in range(len(class_names)):
    for j in range(len(class_names)):
        ax.text(
            j, i, f"{normalized[i, j]:.1%}",
            ha="center",
            va="center",
            color="white" if normalized[i, j] > 0.5 else "black"
        )

plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
fig.tight_layout()

fig.savefig(
    RESULTS / "test_confusion_matrix_normalized.png",
    dpi=300
)

plt.show()
plt.close(fig)

print("Both confusion matrices generated successfully.")
print("No model training or inference was performed.")

