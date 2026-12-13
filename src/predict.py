"""Skrip CLI untuk memprediksi komentar YouTube baru (tunggal atau batch CSV/Excel)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import clean_text, compute_domain_signal

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "svm_judol_best_model.joblib"


def load_model(model_path: Path = DEFAULT_MODEL_PATH):
    """Memuat pipeline model TF-IDF + SVM yang telah dilatih."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model belum ditemukan di {model_path}. Jalankan `python src/train_evaluate.py` terlebih dahulu."
        )
    return joblib.load(model_path)


def predict_comments(comments: List[str], model, threshold: float = 0.50) -> pd.DataFrame:
    """Memprediksi list komentar menggunakan preprocessing + SVM + sinyal semantik domain judol."""
    cleaned = [clean_text(c) for c in comments]
    base_scores = (
        model.decision_function(cleaned)
        if hasattr(model, "decision_function")
        else np.zeros(len(cleaned))
    )

    results = []
    for raw, cln, b_score in zip(comments, cleaned, base_scores):
        if not cln.strip():
            final_score = -1.5
            prob = 0.0
            final_pred = 0
        else:
            dom_bonus, _ = compute_domain_signal(cln)
            final_score = float(b_score) + float(dom_bonus)
            prob = float(1.0 / (1.0 + np.exp(-final_score)))
            final_pred = 1 if prob >= threshold else 0

        results.append(
            {
                "raw_comment": raw,
                "cleaned_text": cln,
                "pred_label": final_pred,
                "kategori": "Judi Online" if final_pred == 1 else "Komentar Normal",
                "decision_score": round(float(final_score), 4),
                "prob_judol": round(float(prob), 4),
            }
        )
    return pd.DataFrame(results)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prediksi komentar YouTube (Judi Online vs Komentar Normal) menggunakan model SVM."
    )
    parser.add_argument(
        "-t",
        "--text",
        nargs="+",
        help="Satu atau beberapa teks komentar untuk diprediksi langsung.",
    )
    parser.add_argument(
        "-i",
        "--input",
        type=str,
        help="Path ke file CSV atau Excel (.xlsx) untuk prediksi batch.",
    )
    parser.add_argument(
        "-c",
        "--column",
        type=str,
        default="message",
        help="Nama kolom teks komentar pada file input (default: message).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        help="Path file CSV output untuk menyimpan hasil prediksi batch.",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Path ke file model .joblib.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = load_model(Path(args.model))

    if args.text:
        res_df = predict_comments(args.text, model)
        print(res_df.to_string(index=False))
        return

    if args.input:
        in_path = Path(args.input)
        if not in_path.exists():
            raise FileNotFoundError(f"File input tidak ditemukan: {in_path}")
        if in_path.suffix.lower() in {".xlsx", ".xls"}:
            df_in = pd.read_excel(in_path)
        else:
            df_in = pd.read_csv(in_path)

        if args.column not in df_in.columns:
            raise ValueError(f"Kolom '{args.column}' tidak ditemukan. Kolom tersedia: {list(df_in.columns)}")

        res_df = predict_comments(df_in[args.column].fillna("").astype(str).tolist(), model)
        merged = pd.concat([df_in.reset_index(drop=True), res_df.drop(columns=["raw_comment"])], axis=1)

        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            merged.to_csv(out_path, index=False, encoding="utf-8-sig")
            print(f"Hasil prediksi batch ({len(merged)} baris) disimpan ke: {out_path}")
        else:
            print(merged.head(20).to_string(index=False))
        return

    # Mode default jika tanpa argumen: tampilkan contoh uji cepat
    demo_comments = [
        "𝗱𝗽 𝟭𝟬𝟬 𝗷𝗱 𝟮𝗷𝘁 buruan gas di :fire: 𝗠𝗘𝗧𝗘𝗢𝗥𝗪𝗜𝗡 :fire:",
        "s.l.o.t g.a.c.o.r maxwin hari ini link bio",
        "Keren banget acaranya wayang jogja malam ini!",
        "min ini live nya sampai jam berapa ya?",
        "FREEBET 100RB WISDOMTOTO pasti jp",
    ]
    res_df = predict_comments(demo_comments, model)
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
