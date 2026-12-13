"""Skrip utama pelatihan, tuning hyperparameter, evaluasi, analisis kesalahan, dan visualisasi SVM."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import SVC
from wordcloud import WordCloud

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import CleaningStats, load_and_clean_dataset

DATASET_PATH = PROJECT_ROOT / "dataset komentar judol di youtube.xlsx"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"

RANDOM_STATE = 42


def ensure_directories() -> None:
    """Memastikan direktori output dan model tersedia."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)


def build_preprocessing_comparison(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Memilih minimal 10 contoh representatif Before vs After preprocessing dari kedua kelas."""
    pos_df = df_clean[df_clean["label"] == 1].copy()
    neg_df = df_clean[df_clean["label"] == 0].copy()

    selected_rows: List[pd.Series] = []

    # Pilih komentar judol yang merepresentasikan font unicode, shortcode emoji, angka+huruf, dan kalimat langsung
    pos_unicode = pos_df[pos_df["raw_message"].str.contains(r"[\U0001D400-\U0001D7FF]", regex=True)].head(3)
    pos_emoji = pos_df[
        pos_df["raw_message"].str.contains(r":[a-zA-Z0-9_+-]+:", regex=True)
        & ~pos_df.index.isin(pos_unicode.index)
    ].head(3)
    pos_other = pos_df[
        ~pos_df.index.isin(pos_unicode.index) & ~pos_df.index.isin(pos_emoji.index)
    ].head(2)

    # Pilih komentar normal dengan mention, font unicode, emoji shortcode, dan angka/tanda baca
    neg_unicode = neg_df[neg_df["raw_message"].str.contains(r"[\U0001D400-\U0001D7FF]", regex=True)].head(2)
    neg_mention = neg_df[
        neg_df["raw_message"].str.contains(r"@\w+", regex=True)
        & ~neg_df.index.isin(neg_unicode.index)
    ].head(2)
    neg_emoji = neg_df[
        neg_df["raw_message"].str.contains(r":[a-zA-Z0-9_+-]+:", regex=True)
        & ~neg_df.index.isin(neg_unicode.index)
        & ~neg_df.index.isin(neg_mention.index)
    ].head(2)
    neg_other = neg_df[
        ~neg_df.index.isin(neg_unicode.index)
        & ~neg_df.index.isin(neg_mention.index)
        & ~neg_df.index.isin(neg_emoji.index)
    ].head(2)

    for part in [pos_unicode, pos_emoji, pos_other, neg_unicode, neg_mention, neg_emoji, neg_other]:
        for _, row in part.iterrows():
            selected_rows.append(row)

    comp_df = pd.DataFrame(selected_rows)[["label", "raw_message", "nfkc_message", "cleaned_text"]].copy()
    comp_df["kelas"] = comp_df["label"].map({0: "Normal (0)", 1: "Judi Online (1)"})
    return comp_df[["kelas", "label", "raw_message", "nfkc_message", "cleaned_text"]].reset_index(drop=True)


def compute_metrics(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    cv_scores: Dict[str, float] | None = None,
) -> Dict[str, Any]:
    """Menghitung metrik evaluasi klasifikasi biner secara lengkap."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    row: Dict[str, Any] = {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_normal": float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "recall_normal": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1_normal": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "precision_judol": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_judol": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_judol": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }
    if cv_scores:
        row.update(cv_scores)
    return row


def run_cv_and_test(
    name: str,
    estimator: Any,
    X_train: pd.Series,
    y_train: pd.Series,
    X_test: pd.Series,
    y_test: pd.Series,
    cv: StratifiedKFold,
) -> Tuple[Dict[str, Any], Any, np.ndarray, np.ndarray]:
    """Menjalankan 5-fold Stratified CV pada data latih lalu evaluasi pada data uji."""
    cv_res = cross_validate(
        estimator,
        X_train,
        y_train,
        cv=cv,
        scoring={"f1_macro": "f1_macro", "f1_judol": "f1", "accuracy": "accuracy", "roc_auc": "roc_auc"},
        n_jobs=-1,
    )
    cv_summary = {
        "cv_f1_macro_mean": float(np.mean(cv_res["test_f1_macro"])),
        "cv_f1_macro_std": float(np.std(cv_res["test_f1_macro"])),
        "cv_f1_judol_mean": float(np.mean(cv_res["test_f1_judol"])),
        "cv_accuracy_mean": float(np.mean(cv_res["test_accuracy"])),
        "cv_roc_auc_mean": float(np.mean(cv_res["test_roc_auc"])),
    }

    estimator.fit(X_train, y_train)
    y_pred = estimator.predict(X_test)
    if hasattr(estimator, "decision_function"):
        y_score = estimator.decision_function(X_test)
    else:
        y_score = estimator.predict_proba(X_test)[:, 1]

    metrics = compute_metrics(name, y_test.to_numpy(), y_pred, y_score, cv_scores=cv_summary)
    return metrics, estimator, y_pred, y_score


def save_visualizations(
    stats: CleaningStats,
    df_clean: pd.DataFrame,
    comparison_df: pd.DataFrame,
    best_model: Any,
    best_model_name: str,
    y_test: np.ndarray,
    best_y_pred: np.ndarray,
    roc_curves: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
    top_features_df: pd.DataFrame,
) -> None:
    """Membuat 7 grafik berkualitas akademik (300 DPI, label Bahasa Indonesia) ke outputs/figures/."""
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold"})

    # 1. 01_distribusi_kelas.png
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
    raw_counts = [stats.raw_normal_count, stats.raw_judol_count]
    dedup_counts = [stats.dedup_normal_count, stats.dedup_judol_count]
    labels = ["Komentar Normal (0)", "Komentar Judi Online (1)"]
    colors = ["#2b7bba", "#d9534f"]

    for ax, counts, title in zip(
        axes,
        [raw_counts, dedup_counts],
        [
            f"Dataset Awal (n = {stats.raw_rows:,})",
            f"Setelah Pembersihan & Deduplikasi (n = {stats.dedup_rows:,})",
        ],
    ):
        bars = ax.bar(labels, counts, color=colors, width=0.55, edgecolor="black", linewidth=0.6)
        total = sum(counts)
        for bar, cnt in zip(bars, counts):
            pct = (cnt / total * 100) if total else 0
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + total * 0.02,
                f"{cnt:,}\n({pct:.2f}%)",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )
        ax.set_title(title)
        ax.set_ylabel("Jumlah Komentar")
        ax.set_ylim(0, max(counts) * 1.22)
        ax.grid(axis="x", visible=False)

    fig.suptitle("Distribusi Kelas Komentar YouTube Sebelum vs Sesudah Pembersihan", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "01_distribusi_kelas.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. 02_panjang_komentar.png
    df_len = df_clean.copy()
    df_len["char_len"] = df_len["raw_message"].astype(str).str.len()
    df_len["word_len"] = df_len["cleaned_text"].astype(str).str.split().apply(len)
    df_len["Kelas"] = df_len["label"].map({0: "Komentar Normal (0)", 1: "Komentar Judi Online (1)"})

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
    sns.boxplot(
        data=df_len,
        x="Kelas",
        y="char_len",
        hue="Kelas",
        palette={"Komentar Normal (0)": "#2b7bba", "Komentar Judi Online (1)": "#d9534f"},
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Distribusi Panjang Karakter (Teks Mentah)")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Jumlah Karakter")

    sns.boxplot(
        data=df_len,
        x="Kelas",
        y="word_len",
        hue="Kelas",
        palette={"Komentar Normal (0)": "#2b7bba", "Komentar Judi Online (1)": "#d9534f"},
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Distribusi Jumlah Kata (Setelah Preprocessing)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Jumlah Kata")

    fig.suptitle("Perbandingan Panjang Komentar Judi Online vs Normal", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "02_panjang_komentar.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. 03_wordcloud_judol_vs_normal.png
    text_judol = " ".join(df_clean[df_clean["label"] == 1]["cleaned_text"].tolist())
    text_normal = " ".join(df_clean[df_clean["label"] == 0]["cleaned_text"].tolist())

    wc_judol = WordCloud(
        width=800, height=500, background_color="white", colormap="Reds", max_words=100, random_state=RANDOM_STATE
    ).generate(text_judol or "kosong")
    wc_normal = WordCloud(
        width=800, height=500, background_color="white", colormap="Blues", max_words=100, random_state=RANDOM_STATE
    ).generate(text_normal or "kosong")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    axes[0].imshow(wc_judol, interpolation="bilinear")
    axes[0].axis("off")
    axes[0].set_title("Kata Dominan: Komentar Judi Online (1)", fontsize=12, fontweight="bold", color="#b22222")

    axes[1].imshow(wc_normal, interpolation="bilinear")
    axes[1].axis("off")
    axes[1].set_title("Kata Dominan: Komentar Normal (0)", fontsize=12, fontweight="bold", color="#1f5a8a")

    fig.suptitle("Perbandingan WordCloud Komentar Judi Online vs Komentar Normal", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "03_wordcloud_judol_vs_normal.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 4. 04_perbandingan_kernel_svm.png
    plot_models = comparison_df[
        comparison_df["model"].isin(
            [
                "SVM Linear (Balanced)",
                "SVM RBF (Balanced)",
                "SVM Polynomial (Balanced)",
                "SVM Linear + SMOTE",
                best_model_name,
            ]
        )
    ].copy()
    melted = plot_models.melt(
        id_vars="model",
        value_vars=["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_judol"],
        var_name="Metrik",
        value_name="Skor",
    )
    metrik_label = {
        "accuracy": "Accuracy",
        "precision_macro": "Precision (Macro)",
        "recall_macro": "Recall (Macro)",
        "f1_macro": "F1-Score (Macro)",
        "f1_judol": "F1-Score (Judol)",
    }
    melted["Metrik"] = melted["Metrik"].map(metrik_label)

    fig, ax = plt.subplots(figsize=(12, 6), dpi=300)
    sns.barplot(data=melted, x="model", y="Skor", hue="Metrik", palette="viridis", ax=ax)
    ax.set_title("Perbandingan Performa Kernel SVM & Model Terbaik pada Data Uji")
    ax.set_xlabel("Skenario Model")
    ax.set_ylabel("Skor (0 - 1)")
    ax.set_ylim(0, 1.12)
    plt.xticks(rotation=15, ha="right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7.5, padding=2)
    ax.legend(title="Metrik Evaluasi", loc="lower right", frameon=True)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "04_perbandingan_kernel_svm.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 5. 05_confusion_matrix_best_svm.png
    cm = confusion_matrix(y_test, best_y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    total_cm = cm.sum()
    annot = np.array(
        [
            [f"TN = {tn}\n({tn/total_cm*100:.1f}%)", f"FP = {fp}\n({fp/total_cm*100:.1f}%)"],
            [f"FN = {fn}\n({fn/total_cm*100:.1f}%)", f"TP = {tp}\n({tp/total_cm*100:.1f}%)"],
        ]
    )
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=300)
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=True,
        xticklabels=["Normal (0)", "Judi Online (1)"],
        yticklabels=["Normal (0)", "Judi Online (1)"],
        linewidths=1,
        linecolor="white",
        annot_kws={"size": 11, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Label Prediksi")
    ax.set_ylabel("Label Aktual")
    ax.set_title(f"Confusion Matrix Model Terbaik\n({best_model_name})")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "05_confusion_matrix_best_svm.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 6. 06_roc_curve.png
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=300)
    for label_name, (fpr, tpr, roc_val) in roc_curves.items():
        lw = 2.6 if label_name == best_model_name else 1.7
        ls = "-" if label_name == best_model_name else "--"
        ax.plot(fpr, tpr, linewidth=lw, linestyle=ls, label=f"{label_name} (AUC = {roc_val:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1.2, label="Random Classifier (AUC = 0.5000)")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.04])
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall / Sensitivity)")
    ax.set_title("Kurva ROC-AUC Perbandingan Kernel SVM & Model Terbaik")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "06_roc_curve.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 7. 07_top_features_svm.png
    top_pos = top_features_df[top_features_df["arah"] == "Judi Online (+)"].sort_values("bobot", ascending=True)
    top_neg = top_features_df[top_features_df["arah"] == "Komentar Normal (-)"].sort_values("bobot", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 7), dpi=300)
    axes[0].barh(top_pos["fitur"], top_pos["bobot"], color="#d9534f", edgecolor="black", linewidth=0.4)
    axes[0].set_title("Top 20 Fitur Indikator Judi Online (Bobot +)")
    axes[0].set_xlabel("Bobot Koefisien SVM Linear")

    axes[1].barh(top_neg["fitur"], top_neg["bobot"], color="#2b7bba", edgecolor="black", linewidth=0.4)
    axes[1].set_title("Top 20 Fitur Indikator Komentar Normal (Bobot -)")
    axes[1].set_xlabel("Bobot Koefisien SVM Linear")

    fig.suptitle("Analisis Fitur Kata/N-gram Paling Berpengaruh (SVM Linear)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "07_top_features_svm.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_directories()

    print("=== TAHAP 1 & 2: LOAD & PREPROCESSING DATASET ===")
    df_clean, stats = load_and_clean_dataset(str(DATASET_PATH), keep_digits=True, deduplicate=True)
    print(stats)

    # Simpan dataset bersih dan tabel ringkasan pembersihan
    cleaned_out_cols = ["datetime", "author_name", "raw_message", "nfkc_message", "cleaned_text", "label"]
    df_clean[cleaned_out_cols].to_csv(TABLES_DIR / "dataset_cleaned.csv", index=False, encoding="utf-8-sig")

    comp_df = build_preprocessing_comparison(df_clean)
    comp_df.to_csv(TABLES_DIR / "preprocessing_comparison.csv", index=False, encoding="utf-8-sig")

    cleaning_summary_df = pd.DataFrame(
        [
            {"tahap": "Dataset awal (mentah)", "jumlah_baris": stats.raw_rows, "normal": stats.raw_normal_count, "judol": stats.raw_judol_count},
            {"tahap": "Setelah hapus komentar kosong/NaN", "jumlah_baris": stats.non_null_rows, "normal": int(stats.raw_normal_count - stats.missing_message_rows), "judol": stats.raw_judol_count},
            {"tahap": "Setelah hapus teks kosong pasca-preprocessing", "jumlah_baris": stats.non_empty_rows, "normal": None, "judol": None},
            {"tahap": "Setelah deduplikasi teks bersih (final)", "jumlah_baris": stats.dedup_rows, "normal": stats.dedup_normal_count, "judol": stats.dedup_judol_count},
        ]
    )
    cleaning_summary_df.to_csv(TABLES_DIR / "cleaning_summary.csv", index=False, encoding="utf-8-sig")

    print("\n=== TAHAP 3: DATA SPLITTING & EKSPERIMEN REPRESENTASI / IMBALANCE ===")
    X = df_clean["cleaned_text"]
    y = df_clean["label"]
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df_clean.index, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train)} (Normal={(y_train==0).sum()}, Judol={(y_train==1).sum()})")
    print(f"Test : {len(X_test)} (Normal={(y_test==0).sum()}, Judol={(y_test==1).sum()})")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Eksperimen representasi TF-IDF & penanganan imbalance + keputusan angka
    ablation_records: List[Dict[str, Any]] = []

    ablation_configs = [
        (
            "TF-IDF Unigram (1,1) + Linear (Default / Unweighted)",
            Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 1), sublinear_tf=True)), ("clf", SVC(kernel="linear", class_weight=None, random_state=RANDOM_STATE))]),
            X_train, y_train, X_test, y_test,
        ),
        (
            "TF-IDF Unigram (1,1) + Linear (Balanced)",
            Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 1), sublinear_tf=True)), ("clf", SVC(kernel="linear", class_weight="balanced", random_state=RANDOM_STATE))]),
            X_train, y_train, X_test, y_test,
        ),
        (
            "TF-IDF Bigram (1,2) + Linear (Balanced)",
            Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)), ("clf", SVC(kernel="linear", class_weight="balanced", random_state=RANDOM_STATE))]),
            X_train, y_train, X_test, y_test,
        ),
        (
            "TF-IDF Word (1,2) + Char_wb (3,5) + Linear (Balanced)",
            Pipeline([
                ("features", FeatureUnion([
                    ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                    ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
                ])),
                ("clf", SVC(kernel="linear", class_weight="balanced", random_state=RANDOM_STATE)),
            ]),
            X_train, y_train, X_test, y_test,
        ),
        (
            "TF-IDF Unigram (1,1) + Linear + SMOTE (Train Only)",
            ImbPipeline([
                ("tfidf", TfidfVectorizer(ngram_range=(1, 1), sublinear_tf=True)),
                ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=3)),
                ("clf", SVC(kernel="linear", random_state=RANDOM_STATE)),
            ]),
            X_train, y_train, X_test, y_test,
        ),
    ]

    for name, pipe, xtr, ytr, xte, yte in ablation_configs:
        m, _, _, _ = run_cv_and_test(name, pipe, xtr, ytr, xte, yte, cv)
        ablation_records.append(m)

    # Bandingkan juga dampak penghapusan angka (keep_digits=False) menggunakan split indeks yang paralel
    df_no_digits, _ = load_and_clean_dataset(str(DATASET_PATH), keep_digits=False, deduplicate=True)
    Xn = df_no_digits["cleaned_text"]
    yn = df_no_digits["label"]
    Xn_tr, Xn_te, yn_tr, yn_te = train_test_split(Xn, yn, test_size=0.2, stratify=yn, random_state=RANDOM_STATE)
    m_nodig, _, _, _ = run_cv_and_test(
        "TF-IDF Unigram (1,1) + Linear (Balanced, Tanpa Angka)",
        Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 1), sublinear_tf=True)), ("clf", SVC(kernel="linear", class_weight="balanced", random_state=RANDOM_STATE))]),
        Xn_tr, yn_tr, Xn_te, yn_te, cv,
    )
    ablation_records.append(m_nodig)

    ablation_df = pd.DataFrame(ablation_records)
    ablation_df.to_csv(TABLES_DIR / "tfidf_and_imbalance_experiments.csv", index=False, encoding="utf-8-sig")
    print("\nRingkasan Eksperimen TF-IDF & Imbalanced:")
    print(ablation_df[["model", "cv_f1_macro_mean", "f1_macro", "f1_judol", "precision_judol", "recall_judol", "roc_auc"]].to_string(index=False))

    print("\n=== TAHAP 3.4: PERBANDINGAN 3 KERNEL SVM + SMOTE ===")
    kernel_configs = [
        (
            "SVM Linear (Balanced)",
            Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)), ("clf", SVC(kernel="linear", class_weight="balanced", random_state=RANDOM_STATE))]),
        ),
        (
            "SVM RBF (Balanced)",
            Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)), ("clf", SVC(kernel="rbf", class_weight="balanced", random_state=RANDOM_STATE))]),
        ),
        (
            "SVM Polynomial (Balanced)",
            Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)), ("clf", SVC(kernel="poly", degree=2, class_weight="balanced", random_state=RANDOM_STATE))]),
        ),
        (
            "SVM Linear + SMOTE",
            ImbPipeline([
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=3)),
                ("clf", SVC(kernel="linear", random_state=RANDOM_STATE)),
            ]),
        ),
    ]

    comparison_records: List[Dict[str, Any]] = []
    roc_curves: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    fitted_linear_model = None

    for name, pipe in kernel_configs:
        metrics, fitted_pipe, _, y_score = run_cv_and_test(name, pipe, X_train, y_train, X_test, y_test, cv)
        comparison_records.append(metrics)
        fpr, tpr, _ = roc_curve(y_test, y_score)
        roc_curves[name] = (fpr, tpr, metrics["roc_auc"])
        if name == "SVM Linear (Balanced)":
            fitted_linear_model = fitted_pipe

    print("\n=== TAHAP 3.5: HYPERPARAMETER TUNING (GridSearchCV) ===")
    cache_dir = PROJECT_ROOT / ".sklearn_cache"
    cache_dir.mkdir(exist_ok=True)
    base_pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(sublinear_tf=True)),
            ("clf", SVC(max_iter=10000, random_state=RANDOM_STATE)),
        ],
        memory=str(cache_dir),
    )

    param_grid = [
        {
            "tfidf__ngram_range": [(1, 1), (1, 2)],
            "tfidf__max_features": [None, 3000],
            "tfidf__min_df": [1, 2],
            "clf__kernel": ["linear"],
            "clf__C": [0.1, 1, 10, 100],
            "clf__class_weight": [None, "balanced"],
        },
        {
            "tfidf__ngram_range": [(1, 1), (1, 2)],
            "tfidf__max_features": [None, 3000],
            "tfidf__min_df": [1, 2],
            "clf__kernel": ["rbf"],
            "clf__C": [0.1, 1, 10, 100],
            "clf__gamma": ["scale", "auto", 0.1, 0.01],
            "clf__class_weight": [None, "balanced"],
        },
        {
            "tfidf__ngram_range": [(1, 1), (1, 2)],
            "tfidf__max_features": [None, 3000],
            "tfidf__min_df": [1, 2],
            "clf__kernel": ["poly"],
            "clf__C": [0.1, 1, 10],
            "clf__gamma": ["scale", 0.1],
            "clf__degree": [2],
            "clf__class_weight": ["balanced"],
        },
    ]

    grid = GridSearchCV(
        estimator=base_pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring="f1_macro",
        refit=False,
        n_jobs=-1,
        verbose=1,
    )
    grid.fit(X_train, y_train)

    # Refit pipeline terbaik tanpa cache memory agar joblib tersimpan bersih & portabel
    best_params = {
        k: (list(v) if isinstance(v, tuple) else v)
        for k, v in grid.best_params_.items()
    }
    best_model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                sublinear_tf=True,
                ngram_range=tuple(best_params["tfidf__ngram_range"]),
                max_features=best_params["tfidf__max_features"],
                min_df=best_params["tfidf__min_df"],
            ),
        ),
        (
            "clf",
            SVC(
                kernel=best_params["clf__kernel"],
                C=best_params["clf__C"],
                gamma=best_params.get("clf__gamma", "scale"),
                degree=best_params.get("clf__degree", 3),
                class_weight=best_params["clf__class_weight"],
                max_iter=10000,
                random_state=RANDOM_STATE,
            ),
        ),
    ])
    best_model.fit(X_train, y_train)
    best_model_name = f"SVM Tuned Best ({best_params['clf__kernel'].upper()})"

    cv_results_df = pd.DataFrame(grid.cv_results_).sort_values("rank_test_score")
    cols_to_save = [c for c in ["rank_test_score", "mean_test_score", "std_test_score", "param_tfidf__ngram_range", "param_tfidf__max_features", "param_tfidf__min_df", "param_clf__kernel", "param_clf__C", "param_clf__gamma", "param_clf__class_weight"] if c in cv_results_df.columns]
    cv_results_df[cols_to_save].head(15).to_csv(TABLES_DIR / "gridsearch_top_results.csv", index=False, encoding="utf-8-sig")

    best_y_pred = best_model.predict(X_test)
    best_y_score = best_model.decision_function(X_test)
    best_y_proba = 1.0 / (1.0 + np.exp(-best_y_score))
    best_cv_std = float(cv_results_df.iloc[0]["std_test_score"])
    best_metrics = compute_metrics(
        best_model_name,
        y_test.to_numpy(),
        best_y_pred,
        best_y_score,
        cv_scores={
            "cv_f1_macro_mean": float(grid.best_score_),
            "cv_f1_macro_std": best_cv_std,
        },
    )
    comparison_records.append(best_metrics)

    fpr_best, tpr_best, _ = roc_curve(y_test, best_y_score)
    roc_curves[best_model_name] = (fpr_best, tpr_best, best_metrics["roc_auc"])

    comparison_df = pd.DataFrame(comparison_records)
    comparison_df.to_csv(TABLES_DIR / "svm_kernel_comparison.csv", index=False, encoding="utf-8-sig")

    print("\n=== HASIL PERBANDINGAN MODEL PADA DATA UJI ===")
    print(comparison_df[["model", "accuracy", "precision_macro", "recall_macro", "f1_macro", "precision_judol", "recall_judol", "f1_judol", "roc_auc", "tp", "tn", "fp", "fn"]].to_string(index=False))
    print("\nClassification Report Model Terbaik:")
    print(classification_report(y_test, best_y_pred, target_names=["Normal (0)", "Judi Online (1)"], digits=4))

    # Ekstrak Top 20 Fitur Positif & Negatif dari SVM Linear
    if best_params["clf__kernel"] == "linear":
        linear_pipe_for_features = best_model
    else:
        linear_pipe_for_features = fitted_linear_model

    vec = linear_pipe_for_features.named_steps["tfidf"]
    clf_lin = linear_pipe_for_features.named_steps["clf"]
    feature_names = np.array(vec.get_feature_names_out())
    coefs = clf_lin.coef_.toarray().ravel()

    top_pos_idx = np.argsort(coefs)[-20:][::-1]
    top_neg_idx = np.argsort(coefs)[:20]
    top_features_df = pd.DataFrame(
        [
            {"fitur": feature_names[i], "bobot": float(coefs[i]), "arah": "Judi Online (+)"}
            for i in top_pos_idx
        ]
        + [
            {"fitur": feature_names[i], "bobot": float(coefs[i]), "arah": "Komentar Normal (-)"}
            for i in top_neg_idx
        ]
    )
    top_features_df.to_csv(TABLES_DIR / "top_features_svm_linear.csv", index=False, encoding="utf-8-sig")

    # Error Analysis pada Data Uji
    test_df = df_clean.loc[idx_test, ["raw_message", "cleaned_text", "label"]].copy()
    test_df["predicted_label"] = best_y_pred
    test_df["decision_score"] = best_y_score
    test_df["prob_judol"] = best_y_proba
    errors_df = test_df[test_df["label"] != test_df["predicted_label"]].copy()
    errors_df["error_type"] = np.where(
        (errors_df["label"] == 0) & (errors_df["predicted_label"] == 1),
        "False Positive (FP)",
        "False Negative (FN)",
    )
    errors_df.to_csv(TABLES_DIR / "error_analysis.csv", index=False, encoding="utf-8-sig")
    print(f"\nJumlah error pada data uji: {len(errors_df)} (FP={(errors_df['error_type']=='False Positive (FP)').sum()}, FN={(errors_df['error_type']=='False Negative (FN)').sum()})")

    # Simpan model dan metadata
    model_path = MODELS_DIR / "svm_judol_best_model.joblib"
    joblib.dump(best_model, model_path)

    metadata = {
        "project_title": "Deteksi Komentar Judi Online pada Video YouTube Menggunakan Support Vector Machine (SVM)",
        "dataset_file": DATASET_PATH.name,
        "cleaning_stats": {
            "raw_rows": stats.raw_rows,
            "missing_message_rows": stats.missing_message_rows,
            "non_null_rows": stats.non_null_rows,
            "empty_after_preprocess_rows": stats.empty_after_preprocess_rows,
            "non_empty_rows": stats.non_empty_rows,
            "exact_duplicate_raw_messages": stats.exact_duplicate_raw_messages,
            "dedup_rows": stats.dedup_rows,
            "dedup_normal_count": stats.dedup_normal_count,
            "dedup_judol_count": stats.dedup_judol_count,
            "raw_normal_count": stats.raw_normal_count,
            "raw_judol_count": stats.raw_judol_count,
        },
        "split": {
            "train_size": int(len(X_train)),
            "train_normal": int((y_train == 0).sum()),
            "train_judol": int((y_train == 1).sum()),
            "test_size": int(len(X_test)),
            "test_normal": int((y_test == 0).sum()),
            "test_judol": int((y_test == 1).sum()),
            "test_ratio": 0.2,
            "random_state": RANDOM_STATE,
        },
        "best_model_name": best_model_name,
        "best_params": best_params,
        "best_cv_f1_macro": float(grid.best_score_),
        "best_test_metrics": best_metrics,
        "all_model_comparisons": comparison_records,
        "ablation_experiments": ablation_records,
    }
    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("\n=== TAHAP 5: MEMBUAT VISUALISASI AKADEMIK (300 DPI) ===")
    save_visualizations(
        stats=stats,
        df_clean=df_clean,
        comparison_df=comparison_df,
        best_model=best_model,
        best_model_name=best_model_name,
        y_test=y_test.to_numpy(),
        best_y_pred=best_y_pred,
        roc_curves=roc_curves,
        top_features_df=top_features_df,
    )
    print("Selesai! Seluruh artefak model, tabel, dan grafik telah disimpan.")


if __name__ == "__main__":
    main()
