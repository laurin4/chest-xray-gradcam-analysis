from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, roc_curve

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs" / "analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

csv_path = BASE_DIR / "outputs/model_comparison/comparison_preds.csv"
df = pd.read_csv(csv_path)

# Label normalization (dataset mismatch fix)
label_map = {
    "Lung Opacity": "Infiltration",
    "Pleural Thickening": "Pleural_Thickening",
}

NIH_LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax",
    "No Finding",
]


def normalize_label(label):
    return label_map.get(label, label)


def split_labels(label_string):
    return [normalize_label(x) for x in str(label_string).split("|") if x]


def sanitize_filename(text: str) -> str:
    return text.replace("/", "_").replace(" ", "_")


def save_barplot(series, title, xlabel, ylabel, save_path, top_n=None):
    data = series.sort_values(ascending=False)
    if top_n is not None:
        data = data.head(top_n)
    plt.figure(figsize=(12, 6))
    data.plot(kind="bar")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_scatter(df_plot, x_col, y_col, label_col, title, xlabel, ylabel, save_path):
    plt.figure(figsize=(10, 7))
    plt.scatter(df_plot[x_col], df_plot[y_col])
    for _, row in df_plot.iterrows():
        plt.annotate(str(row[label_col]), (row[x_col], row[y_col]), fontsize=8)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def save_heatmap_table(df_plot, value_col, title, save_path):
    pivot = df_plot.pivot(index="gt_label", columns="model_name", values=value_col).fillna(0)
    plt.figure(figsize=(9, 8))
    plt.imshow(pivot.values, aspect="auto")
    plt.colorbar(label=value_col)
    plt.title(title)
    plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=45, ha="right")
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


df["gt_list"] = df["gt_labels"].apply(split_labels)
df["pred_norm"] = df["top_pred_label"].replace(label_map)
df["correct"] = df.apply(lambda r: r["pred_norm"] in r["gt_list"], axis=1)

if "top3_labels" in df.columns:
    df["top3_norm"] = df["top3_labels"].fillna("").apply(split_labels)
    df["top3_correct"] = df.apply(
        lambda r: any(lbl in r["gt_list"] for lbl in r["top3_norm"]), axis=1
    )
else:
    df["top3_norm"] = [[] for _ in range(len(df))]
    df["top3_correct"] = False

print("\nTop-1 Accuracy:")
print(df["correct"].mean())
print("\nTop-1 Accuracy by model:")
print(df.groupby("model_name")["correct"].mean())
print("\nTop-3 Accuracy:")
print(df["top3_correct"].mean())
print("\nTop-3 Accuracy by model:")
print(df.groupby("model_name")["top3_correct"].mean())

# ----- PER-CATEGORY ANALYSIS -----
per_category_rows = []
for _, row in df.iterrows():
    for gt_label in row["gt_list"]:
        per_category_rows.append(
            {
                "model_name": row["model_name"],
                "gt_label": gt_label,
                "top1_correct": row["pred_norm"] == gt_label,
                "top3_correct": gt_label in row["top3_norm"],
            }
        )
per_category_df = pd.DataFrame(per_category_rows)

# Prediction counts
pred_count_df = (
    df.groupby(["model_name", "pred_norm"]).size().reset_index(name="top1_pred_count")
)

top3_count_rows = []
for _, row in df.iterrows():
    for pred_label in row["top3_norm"]:
        top3_count_rows.append({"model_name": row["model_name"], "pred_label": pred_label})

top3_count_df = pd.DataFrame(top3_count_rows)
if not top3_count_df.empty:
    top3_count_df = (
        top3_count_df.groupby(["model_name", "pred_label"]).size().reset_index(name="top3_pred_count")
    )
else:
    top3_count_df = pd.DataFrame(columns=["model_name", "pred_label", "top3_pred_count"])

# Ground-truth counts from per-category table
true_count_df = (
    per_category_df.groupby(["model_name", "gt_label"]).size().reset_index(name="true_count")
)

# Accuracy tables
acc_top1_df = (
    per_category_df.groupby(["model_name", "gt_label"])["top1_correct"].mean().reset_index()
)
acc_top3_df = (
    per_category_df.groupby(["model_name", "gt_label"])["top3_correct"].mean().reset_index()
)

# Precision / recall / F1 / ROC-AUC by class and model
metric_rows = []
prob_cols = [c for c in df.columns if c.startswith("prob_")]

for model_name, model_df in df.groupby("model_name"):
    for label in NIH_LABELS:
        y_true = model_df["gt_list"].apply(lambda labels: label in labels).astype(int)
        y_pred_top1 = (model_df["pred_norm"] == label).astype(int)
        y_pred_top3 = model_df["top3_norm"].apply(lambda labels: label in labels).astype(int)

        precision_top1 = precision_score(y_true, y_pred_top1, zero_division=0)
        recall_top1 = recall_score(y_true, y_pred_top1, zero_division=0)
        f1_top1 = f1_score(y_true, y_pred_top1, zero_division=0)

        precision_top3 = precision_score(y_true, y_pred_top3, zero_division=0)
        recall_top3 = recall_score(y_true, y_pred_top3, zero_division=0)
        f1_top3 = f1_score(y_true, y_pred_top3, zero_division=0)

        prob_col = f"prob_{label}"
        roc_auc = float("nan")
        if prob_col in model_df.columns and y_true.nunique() > 1:
            try:
                roc_auc = roc_auc_score(y_true, model_df[prob_col].fillna(0.0))
            except ValueError:
                roc_auc = float("nan")

        metric_rows.append(
            {
                "model_name": model_name,
                "gt_label": label,
                "precision_top1": precision_top1,
                "recall_top1": recall_top1,
                "f1_top1": f1_top1,
                "precision_top3": precision_top3,
                "recall_top3": recall_top3,
                "f1_top3": f1_top3,
                "roc_auc": roc_auc,
            }
        )

metrics_df = pd.DataFrame(metric_rows)

# Merge into one summary table
summary_df = true_count_df.merge(acc_top1_df, on=["model_name", "gt_label"], how="left")
summary_df = summary_df.merge(acc_top3_df, on=["model_name", "gt_label"], how="left")
summary_df = summary_df.merge(metrics_df, on=["model_name", "gt_label"], how="left")
summary_df = summary_df.merge(
    pred_count_df.rename(columns={"pred_norm": "gt_label"}),
    on=["model_name", "gt_label"],
    how="left",
)
summary_df = summary_df.merge(
    top3_count_df.rename(columns={"pred_label": "gt_label"}),
    on=["model_name", "gt_label"],
    how="left",
)
summary_df["top1_pred_count"] = summary_df["top1_pred_count"].fillna(0).astype(int)
summary_df["top3_pred_count"] = summary_df["top3_pred_count"].fillna(0).astype(int)
summary_df["top1_overprediction_ratio"] = summary_df["top1_pred_count"] / summary_df["true_count"]
summary_df["top3_overprediction_ratio"] = summary_df["top3_pred_count"] / summary_df["true_count"]
summary_df["top1_balance_gap"] = summary_df["top1_pred_count"] - summary_df["true_count"]
summary_df["top3_balance_gap"] = summary_df["top3_pred_count"] - summary_df["true_count"]

summary_csv = OUTPUT_DIR / "per_category_summary.csv"
summary_df.to_csv(summary_csv, index=False)
print(f"\nSaved per-category summary to: {summary_csv}")

if not per_category_df.empty:
    print("\nPer-category Top-1 accuracy by model:")
    print(
        per_category_df.groupby(["model_name", "gt_label"])["top1_correct"]
        .mean()
        .sort_index()
    )

    print("\nPer-category Top-3 accuracy by model:")
    print(
        per_category_df.groupby(["model_name", "gt_label"])["top3_correct"]
        .mean()
        .sort_index()
    )

    print("\nPer-category precision / recall / F1 / ROC-AUC summary:")
    print(metrics_df.set_index(["model_name", "gt_label"]).sort_index())

    print("\nTop-1 predicted label counts by model:")
    print(df.groupby(["model_name", "pred_norm"]).size().sort_values(ascending=False))

    if not top3_count_df.empty:
        print("\nTop-3 predicted label counts by model:")
        print(
            top3_count_df.groupby(["model_name", "pred_label"])
            .sum(numeric_only=True)["top3_pred_count"]
            .sort_values(ascending=False)
        )

print("\nTotal samples:", len(df))

# ---------- VISUALIZATIONS ----------
# Overall model metrics plot
model_metrics = pd.DataFrame({
    "top1": df.groupby("model_name")["correct"].mean(),
    "top3": df.groupby("model_name")["top3_correct"].mean(),
})
plt.figure(figsize=(8, 5))
model_metrics.plot(kind="bar")
plt.title("Overall performance by model")
plt.xlabel("Model")
plt.ylabel("Accuracy")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "overall_model_accuracy.png", dpi=200)
plt.close("all")

# Per-model detailed plots
for model_name in sorted(summary_df["model_name"].unique()):
    model_df = summary_df[summary_df["model_name"] == model_name].copy()
    model_tag = sanitize_filename(model_name)

    save_barplot(
        model_df.set_index("gt_label")["top1_correct"],
        f"Top-1 accuracy by category - {model_name}",
        "Ground-truth category",
        "Top-1 accuracy",
        OUTPUT_DIR / f"{model_tag}_top1_by_category.png",
    )

    save_barplot(
        model_df.set_index("gt_label")["top3_correct"],
        f"Top-3 accuracy by category - {model_name}",
        "Ground-truth category",
        "Top-3 accuracy",
        OUTPUT_DIR / f"{model_tag}_top3_by_category.png",
    )

    save_barplot(
        model_df.set_index("gt_label")["precision_top1"],
        f"Top-1 precision by category - {model_name}",
        "Category",
        "Precision",
        OUTPUT_DIR / f"{model_tag}_precision_top1_by_category.png",
    )

    save_barplot(
        model_df.set_index("gt_label")["recall_top1"],
        f"Top-1 recall by category - {model_name}",
        "Category",
        "Recall / sensitivity",
        OUTPUT_DIR / f"{model_tag}_recall_top1_by_category.png",
    )

    save_barplot(
        model_df.set_index("gt_label")["f1_top1"],
        f"Top-1 F1 score by category - {model_name}",
        "Category",
        "F1 score",
        OUTPUT_DIR / f"{model_tag}_f1_top1_by_category.png",
    )

    save_barplot(
        model_df.set_index("gt_label")["precision_top3"],
        f"Top-3 precision by category - {model_name}",
        "Category",
        "Precision",
        OUTPUT_DIR / f"{model_tag}_precision_top3_by_category.png",
    )

    save_barplot(
        model_df.set_index("gt_label")["recall_top3"],
        f"Top-3 recall by category - {model_name}",
        "Category",
        "Recall / sensitivity",
        OUTPUT_DIR / f"{model_tag}_recall_top3_by_category.png",
    )

    save_barplot(
        model_df.set_index("gt_label")["f1_top3"],
        f"Top-3 F1 score by category - {model_name}",
        "Category",
        "F1 score",
        OUTPUT_DIR / f"{model_tag}_f1_top3_by_category.png",
    )

    save_barplot(
        model_df.set_index("gt_label")["roc_auc"].fillna(0),
        f"ROC-AUC by category - {model_name}",
        "Category",
        "ROC-AUC",
        OUTPUT_DIR / f"{model_tag}_roc_auc_by_category.png",
    )

    save_barplot(
        model_df.set_index("gt_label")["top1_pred_count"],
        f"Top-1 prediction counts by category - {model_name}",
        "Predicted category",
        "Count",
        OUTPUT_DIR / f"{model_tag}_top1_prediction_counts.png",
    )

    save_barplot(
        model_df.set_index("gt_label")["top3_pred_count"],
        f"Top-3 prediction counts by category - {model_name}",
        "Predicted category",
        "Count",
        OUTPUT_DIR / f"{model_tag}_top3_prediction_counts.png",
    )

    save_barplot(
        model_df.set_index("gt_label")["top1_overprediction_ratio"],
        f"Top-1 overprediction ratio by category - {model_name}",
        "Category",
        "Predicted count / true count",
        OUTPUT_DIR / f"{model_tag}_top1_overprediction_ratio.png",
    )

    save_barplot(
        model_df.set_index("gt_label")["top3_overprediction_ratio"],
        f"Top-3 overprediction ratio by category - {model_name}",
        "Category",
        "Predicted count / true count",
        OUTPUT_DIR / f"{model_tag}_top3_overprediction_ratio.png",
    )

    save_scatter(
        model_df,
        x_col="top1_pred_count",
        y_col="top1_correct",
        label_col="gt_label",
        title=f"Top-1 accuracy vs prediction count - {model_name}",
        xlabel="Top-1 prediction count",
        ylabel="Top-1 accuracy",
        save_path=OUTPUT_DIR / f"{model_tag}_top1_accuracy_vs_count.png",
    )

    save_scatter(
        model_df,
        x_col="top3_pred_count",
        y_col="top3_correct",
        label_col="gt_label",
        title=f"Top-3 accuracy vs prediction count - {model_name}",
        xlabel="Top-3 prediction count",
        ylabel="Top-3 accuracy",
        save_path=OUTPUT_DIR / f"{model_tag}_top3_accuracy_vs_count.png",
    )

    save_scatter(
        model_df,
        x_col="top1_overprediction_ratio",
        y_col="f1_top1",
        label_col="gt_label",
        title=f"Top-1 F1 vs overprediction ratio - {model_name}",
        xlabel="Top-1 overprediction ratio",
        ylabel="Top-1 F1",
        save_path=OUTPUT_DIR / f"{model_tag}_top1_f1_vs_overprediction.png",
    )

    # One-vs-rest ROC curves for the 5 best AUC classes
    prob_subset_cols = [c for c in model_df["gt_label"].tolist() if f"prob_{c}" in df.columns]
    roc_candidates = model_df.dropna(subset=["roc_auc"]).sort_values("roc_auc", ascending=False).head(5)
    if not roc_candidates.empty:
        plt.figure(figsize=(8, 6))
        for _, roc_row in roc_candidates.iterrows():
            label = roc_row["gt_label"]
            prob_col = f"prob_{label}"
            model_full = df[df["model_name"] == model_name].copy()
            y_true = model_full["gt_list"].apply(lambda labels: label in labels).astype(int)
            if prob_col not in model_full.columns or y_true.nunique() < 2:
                continue
            y_score = model_full[prob_col].fillna(0.0)
            fpr, tpr, _ = roc_curve(y_true, y_score)
            plt.plot(fpr, tpr, label=f"{label} (AUC={roc_row['roc_auc']:.2f})")
        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.title(f"Top ROC curves - {model_name}")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"{model_tag}_top_roc_curves.png", dpi=200)
        plt.close()

# Cross-model heatmaps
for value_col, filename, title in [
    ("top1_correct", "heatmap_top1_accuracy_by_model.png", "Per-category Top-1 accuracy across models"),
    ("top3_correct", "heatmap_top3_accuracy_by_model.png", "Per-category Top-3 accuracy across models"),
    ("precision_top1", "heatmap_precision_top1_by_model.png", "Per-category Top-1 precision across models"),
    ("recall_top1", "heatmap_recall_top1_by_model.png", "Per-category Top-1 recall across models"),
    ("f1_top1", "heatmap_f1_top1_by_model.png", "Per-category Top-1 F1 across models"),
    ("f1_top3", "heatmap_f1_top3_by_model.png", "Per-category Top-3 F1 across models"),
    ("roc_auc", "heatmap_roc_auc_by_model.png", "Per-category ROC-AUC across models"),
    ("top1_overprediction_ratio", "heatmap_top1_overprediction_ratio_by_model.png", "Per-category Top-1 overprediction ratio across models"),
    ("top3_overprediction_ratio", "heatmap_top3_overprediction_ratio_by_model.png", "Per-category Top-3 overprediction ratio across models"),
]:
    save_heatmap_table(summary_df, value_col=value_col, title=title, save_path=OUTPUT_DIR / filename)

print(f"Saved analysis figures to: {OUTPUT_DIR}")