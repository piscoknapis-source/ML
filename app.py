"""
Aplikasi Web Interaktif Lengkap:
Deteksi Komentar Judi Online pada Video YouTube Menggunakan Support Vector Machine (SVM)
Fitur:
1. Input komentar & prediksi real-time + bedah 6 tahap preprocessing + kontribusi kata TF-IDF x Bobot SVM
2. Perbandingan Akurasi & Metrik Data Latih (Training) vs Cross-Validation (5-Fold) vs Data Uji (Testing)
3. Confusion Matrix (Training & Testing) interaktif + penjelasan TP, TN, FP, FN
4. Galeri lengkap 7 Grafik Visualisasi + Tabel Eksperimen (Kernel SVM, Ablasi, Top Fitur, Error Analysis)
5. Deteksi Massal (Batch CSV / Excel) + Ekspor CSV
"""

from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import re
from src.preprocessing import (
    SLANG_MAP,
    _CONTROL_RE,
    _ELONGATION_RE,
    _EMOJI_SHORTCODE_RE,
    _MENTION_RE,
    _OBFUSCATED_SEP_RE,
    _SPACED_LETTERS_RE,
    _UNICODE_EMOJI_RE,
    _URL_RE,
    _get_nlp_tools,
    clean_text,
    compute_domain_signal,
    normalize_unicode,
    stem_cached,
)

MODEL_PATH = PROJECT_ROOT / "models" / "svm_judol_best_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"

st.set_page_config(
    page_title="Deteksi Komentar Judol YouTube — SVM Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS untuk tampilan modern, bersih, dan akademis
st.markdown(
    """
    <style>
    .main-hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1.2rem;
        border-left: 6px solid #3b82f6;
        box-shadow: 0 4px 15px rgba(15, 23, 42, 0.12);
    }
    .main-hero h1 {
        font-size: 1.75rem;
        margin: 0 0 0.35rem 0;
        color: #ffffff !important;
        font-weight: 800;
    }
    .main-hero p {
        margin: 0;
        color: #cbd5e1;
        font-size: 0.98rem;
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 4px solid #2563eb;
        border-radius: 10px;
        padding: 0.9rem 1rem;
        box-shadow: 0 2px 6px rgba(0,0,0,0.03);
        height: 100%;
    }
    .kpi-card.green { border-top-color: #16a34a; }
    .kpi-card.teal { border-top-color: #0d9488; }
    .kpi-card.amber { border-top-color: #d97706; }
    .kpi-card.red { border-top-color: #dc2626; }
    .kpi-title {
        font-size: 0.82rem;
        font-weight: 700;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #475569;
        margin-top: 0.25rem;
    }
    .pred-banner-judol {
        background: #fef2f2;
        border: 2px solid #dc2626;
        border-left: 8px solid #dc2626;
        padding: 1.1rem 1.3rem;
        border-radius: 10px;
        color: #7f1d1d;
        margin-bottom: 1rem;
    }
    .pred-banner-normal {
        background: #f0fdf4;
        border: 2px solid #16a34a;
        border-left: 8px solid #16a34a;
        padding: 1.1rem 1.3rem;
        border-radius: 10px;
        color: #14532d;
        margin-bottom: 1rem;
    }
    .stage-box {
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        padding: 0.6rem 0.85rem;
        margin-bottom: 0.45rem;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata() -> Dict[str, Any]:
    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_data
def load_csv_table(filename: str) -> pd.DataFrame | None:
    p = TABLES_DIR / filename
    if p.exists():
        return pd.read_csv(p)
    return None


def trace_preprocessing_stages(raw_text: str) -> Dict[str, str]:
    """Menelusuri hasil setiap tahapan preprocessing untuk ditampilkan secara edukatif di UI."""
    s1_nfkc = normalize_unicode(raw_text)

    s2_noise = _CONTROL_RE.sub(" ", s1_nfkc)
    s2_noise = _URL_RE.sub(" ", s2_noise)
    s2_noise = _MENTION_RE.sub(" ", s2_noise)
    s2_noise = _EMOJI_SHORTCODE_RE.sub(" ", s2_noise)
    s2_noise = _UNICODE_EMOJI_RE.sub(" ", s2_noise)
    s2_noise = re.sub(r"\s+", " ", s2_noise).strip()

    s3_deobf = s2_noise.lower()
    s3_deobf = _OBFUSCATED_SEP_RE.sub(lambda m: re.sub(r"[._-]", "", m.group(0)), s3_deobf)
    s3_deobf = re.sub(r"[^a-z0-9\s]", " ", s3_deobf)
    s3_deobf = _SPACED_LETTERS_RE.sub(lambda m: m.group(0).replace(" ", ""), s3_deobf)
    s3_deobf = re.sub(r"\s+", " ", s3_deobf).strip()

    _, stopwords = _get_nlp_tools()
    s4_tokens = []
    for raw_tok in s3_deobf.split():
        tok = SLANG_MAP.get(raw_tok, raw_tok)
        tok = _ELONGATION_RE.sub(r"\1", tok)
        tok = SLANG_MAP.get(tok, tok)
        if tok not in stopwords:
            s4_tokens.append(tok)

    final_clean = clean_text(raw_text)
    return {
        "0_raw": raw_text,
        "1_nfkc": s1_nfkc,
        "2_noise": s2_noise,
        "3_deobf": s3_deobf,
        "4_slang_stop": " ".join(s4_tokens),
        "5_final_stemmed": final_clean,
    }


def explain_prediction_tokens(cleaned_text: str, model) -> Tuple[pd.DataFrame, float]:
    """Mengekstrak kontribusi setiap n-gram aktif (TF-IDF * bobot koefisien SVM Linear) pada teks input."""
    try:
        tfidf = model.named_steps["tfidf"]
        clf = model.named_steps["clf"]
        vec = tfidf.transform([cleaned_text])
        feature_names = np.array(tfidf.get_feature_names_out())

        if hasattr(clf, "coef_"):
            coefs = clf.coef_.toarray().ravel() if hasattr(clf.coef_, "toarray") else np.asarray(clf.coef_).ravel()
            intercept = float(clf.intercept_[0])
            nonzero_idx = vec.nonzero()[1]
            rows = []
            for idx in nonzero_idx:
                tfidf_val = float(vec[0, idx])
                w_val = float(coefs[idx])
                contrib = tfidf_val * w_val
                rows.append(
                    {
                        "Fitur (Unigram / Bigram)": feature_names[idx],
                        "Nilai TF-IDF": round(tfidf_val, 4),
                        "Bobot SVM (w)": round(w_val, 4),
                        "Kontribusi Skor (TF-IDF × w)": round(contrib, 4),
                        "Arah Kelas": "🚨 Indikator Judi Online (+)" if contrib > 0 else "✅ Indikator Normal (-)",
                    }
                )
            df_contrib = pd.DataFrame(rows)
            if not df_contrib.empty:
                df_contrib = df_contrib.sort_values(by="Kontribusi Skor (TF-IDF × w)", key=abs, ascending=False).reset_index(drop=True)
            return df_contrib, intercept
    except Exception:
        pass
    return pd.DataFrame(), 0.0


def predict_with_threshold(text: str, model, threshold: float = 0.50) -> Dict[str, Any]:
    stages = trace_preprocessing_stages(text)
    cleaned = stages["5_final_stemmed"]
    if not cleaned.strip():
        return {
            "pred": 0,
            "cleaned": cleaned,
            "stages": stages,
            "base_svm_score": -1.5,
            "domain_bonus": 0.0,
            "domain_reasons": [],
            "decision_score": -1.5,
            "prob_judol": 0.0,
            "contrib_df": pd.DataFrame(),
            "intercept": 0.0,
        }

    base_score = float(model.decision_function([cleaned])[0]) if hasattr(model, "decision_function") else 0.0
    dom_bonus, dom_reasons = compute_domain_signal(cleaned)
    d_score = base_score + dom_bonus
    prob_judol = float(1.0 / (1.0 + np.exp(-d_score)))
    pred = 1 if prob_judol >= threshold else 0

    contrib_df, intercept = explain_prediction_tokens(cleaned, model)
    if dom_reasons:
        dom_rows = pd.DataFrame(
            [
                {
                    "Fitur (Unigram / Bigram)": f"[Sinyal Domain] {r_name}",
                    "Nilai TF-IDF": 1.0,
                    "Bobot SVM (w)": round(r_val, 4),
                    "Kontribusi Skor (TF-IDF × w)": round(r_val, 4),
                    "Arah Kelas": "🚨 Indikator Judi Online (+)" if r_val > 0 else "✅ Indikator Normal (-)",
                }
                for r_name, r_val in dom_reasons
            ]
        )
        contrib_df = pd.concat([dom_rows, contrib_df], ignore_index=True)

    return {
        "pred": pred,
        "cleaned": cleaned,
        "stages": stages,
        "base_svm_score": base_score,
        "domain_bonus": dom_bonus,
        "domain_reasons": dom_reasons,
        "decision_score": d_score,
        "prob_judol": prob_judol,
        "contrib_df": contrib_df,
        "intercept": intercept,
    }


def render_confusion_matrix_plot(tn: int, fp: int, fn: int, tp: int, title: str, cmap: str = "Blues"):
    cm = np.array([[tn, fp], [fn, tp]])
    total = cm.sum()
    fig, ax = plt.subplots(figsize=(5.0, 3.9), dpi=130)
    annot = np.array(
        [
            [f"TN = {tn}\n({tn/total*100:.2f}%)", f"FP = {fp}\n({fp/total*100:.2f}%)"],
            [f"FN = {fn}\n({fn/total*100:.2f}%)", f"TP = {tp}\n({tp/total*100:.2f}%)"],
        ]
    )
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap=cmap,
        cbar=False,
        xticklabels=["Prediksi Normal (0)", "Prediksi Judol (1)"],
        yticklabels=["Aktual Normal (0)", "Aktual Judol (1)"],
        annot_kws={"size": 11, "weight": "bold"},
        linewidths=1.5,
        linecolor="white",
        ax=ax,
    )
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("Label Prediksi Model", fontsize=10, fontweight="bold")
    ax.set_ylabel("Label Aktual (Ground Truth)", fontsize=10, fontweight="bold")
    fig.tight_layout()
    return fig


def main():
    model = load_model()
    meta = load_metadata()

    if model is None or not meta:
        st.error("Model atau metadata belum ditemukan. Jalankan `python -m src.train_evaluate` terlebih dahulu.")
        return

    train_m = meta.get("best_train_metrics", {})
    test_m = meta.get("best_test_metrics", {})
    split_info = meta.get("split", {})
    clean_info = meta.get("cleaning_stats", {})
    best_params = meta.get("best_params", {})

    # ================= SIDEBAR =================
    with st.sidebar:
        st.markdown("## 🛡️ Panel Kontrol & Info Model")
        st.caption("Deteksi Komentar Judi Online pada Video YouTube Menggunakan SVM + TF-IDF")

        threshold = st.slider(
            "Ambang Batas Probabilitas (Threshold):",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Default 0.50 (setara Decision Score SVM = 0.0). Turunkan jika ingin lebih sensitif menangkap komentar samar.",
        )

        st.markdown("---")
        st.markdown("### ⚙️ Spesifikasi Model Terbaik")
        st.markdown(
            f"""
            - **Model:** `{meta.get('best_model_name', 'SVM Tuned Best (LINEAR)')}`
            - **Kernel:** `{best_params.get('clf__kernel', 'linear').upper()}`
            - **Parameter C:** `{best_params.get('clf__C', 10)}`
            - **TF-IDF N-Gram:** `({best_params.get('tfidf__ngram_range', [1, 2])[0]}, {best_params.get('tfidf__ngram_range', [1, 2])[1]})` (Unigram + Bigram)
            - **Max Features:** `{best_params.get('tfidf__max_features', 3000):,}`
            - **Min DF:** `{best_params.get('tfidf__min_df', 1)}`
            """
        )

        st.markdown("---")
        st.markdown("### 📊 Ringkasan Akurasi Cepat")
        st.metric("Akurasi Data Latih (Train)", f"{train_m.get('accuracy', 0.9995)*100:.2f}%", f"1.935 / {split_info.get('train_size', 1936)} tepat")
        st.metric("Akurasi Data Uji (Test)", f"{test_m.get('accuracy', 0.9979)*100:.2f}%", f"484 / {split_info.get('test_size', 485)} tepat")
        st.metric("Skor 5-Fold CV (F1-Macro)", f"{meta.get('best_cv_f1_macro', 0.9270)*100:.2f}%", "Validasi Silang")
        st.metric("False Positive Data Uji", "0 Komentar", "100% Penonton Aman")

    # ================= HERO HEADER =================
    st.markdown(
        """
        <div class="main-hero">
            <h1>🛡️ Sistem Deteksi Komentar Judi Online pada Video YouTube (SVM)</h1>
            <p>Dashboard Interaktif Prediksi Real-Time, Evaluasi Akurasi Training vs Testing, Confusion Matrix, Studi Ablasi & Interpretabilitas Fitur TF-IDF</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ================= TOP KPI SUMMARY BAR =================
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">Akurasi Training (80%)</div>
                <div class="kpi-value">{train_m.get('accuracy', 0.999483)*100:.2f}%</div>
                <div class="kpi-sub">F1-Macro: {train_m.get('f1_macro', 0.9892)*100:.2f}% (n = {split_info.get('train_size', 1936):,})</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card green">
                <div class="kpi-title">Akurasi Testing (20%)</div>
                <div class="kpi-value">{test_m.get('accuracy', 0.997938)*100:.2f}%</div>
                <div class="kpi-sub">F1-Macro: {test_m.get('f1_macro', 0.9540)*100:.2f}% (n = {split_info.get('test_size', 485):,})</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card teal">
                <div class="kpi-title">5-Fold CV F1-Macro</div>
                <div class="kpi-value">{meta.get('best_cv_f1_macro', 0.9270)*100:.2f}%</div>
                <div class="kpi-sub">GridSearchCV (1.840 Fit)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="kpi-card amber">
                <div class="kpi-title">Precision Judol (Uji)</div>
                <div class="kpi-value">{test_m.get('precision_judol', 1.0)*100:.2f}%</div>
                <div class="kpi-sub">False Positive (FP) = 0</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k5:
        st.markdown(
            f"""
            <div class="kpi-card red">
                <div class="kpi-title">Recall & F1 Judol (Uji)</div>
                <div class="kpi-value">{test_m.get('f1_judol', 0.9091)*100:.2f}%</div>
                <div class="kpi-sub">Recall: {test_m.get('recall_judol', 0.8333)*100:.2f}% (TP=5, FN=1)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    # ================= NAVIGATION TABS =================
    tab_pred, tab_acc_cm, tab_charts, tab_eda_err, tab_batch = st.tabs(
        [
            "🔍 1. Uji Prediksi Komentar (Real-Time)",
            "🎯 2. Akurasi Training vs Testing & Confusion Matrix",
            "📈 3. Grafik Evaluasi & Perbandingan Kernel SVM",
            "🔬 4. Statistik Dataset, Top Fitur & Error Analysis",
            "📂 5. Deteksi Massal (Upload CSV / Excel)",
        ]
    )

    # =========================================================================
    # TAB 1: PREDIKSI KOMENTAR TUNGGAL & BEDAH PREPROCESSING + BOBOT FITUR
    # =========================================================================
    with tab_pred:
        st.subheader("🔍 Uji Deteksi Komentar YouTube & Bedah Cara Kerja Model")
        st.markdown(
            "Masukkan komentar YouTube di bawah ini (atau klik tombol contoh komentar) untuk melihat **hasil prediksi**, "
            "**skor keputusan SVM**, **6 tahapan pembersihan teks**, dan **kontribusi setiap kata/frasa** terhadap keputusan model."
        )

        # Quick Preset Buttons
        st.markdown("**Pilih Cepat Contoh Komentar Uji:**")
        preset_cols = st.columns(4)
        if "input_komentar" not in st.session_state:
            st.session_state["input_komentar"] = "𝗱𝗽 𝟭𝟬𝟬 𝗷𝗱 𝟮𝗷𝘁 buruan gas di :fire: 𝗠𝗘𝗧𝗘𝗢𝗥𝗪𝗜𝗡 :fire:"

        if preset_cols[0].button("🎰 Contoh 1: Font Unicode Judol", use_container_width=True):
            st.session_state["input_komentar"] = "𝗱𝗽 𝟭𝟬𝟬 𝗷𝗱 𝟮𝗷𝘁 buruan gas di :fire: 𝗠𝗘𝗧𝗘𝗢𝗥𝗪𝗜𝗡 :fire:"
        if preset_cols[1].button("🔥 Contoh 2: Emoji + Brand Judol", use_container_width=True):
            st.session_state["input_komentar"] = "NewMember :star:PAS4D Pasti Jp SUDAH PASTI daftar dapat100rb"
        if preset_cols[2].button("🕵️ Contoh 3: Huruf Terpisah (Obfuscated)", use_container_width=True):
            st.session_state["input_komentar"] = "info link s.l.o.t g.a.c.o.r hari ini ketik di google wisdomtoto"
        if preset_cols[3].button("💬 Contoh 4: Komentar Penonton Normal", use_container_width=True):
            st.session_state["input_komentar"] = "@DARMO SANJAYA keren banget acaranya di tugu jogja malam ini, info lokasi parkir dong min!"

        user_text = st.text_area(
            "Ketik atau tempel komentar YouTube yang ingin diuji:",
            key="input_komentar",
            height=110,
            placeholder="Contoh: 𝗱𝗽 𝟭𝟬𝟬 𝗷𝗱 𝟮𝗷𝘁 buruan gas di :fire: 𝗠𝗘𝗧𝗘𝗢𝗥𝗪𝗜𝗡 :fire:",
        )

        col_btn, col_info = st.columns([1, 3])
        run_pred = col_btn.button("🚀 Prediksi Komentar Sekarang", type="primary", use_container_width=True)

        if user_text.strip():
            res = predict_with_threshold(user_text, model, threshold=threshold)
            pred = res["pred"]
            d_score = res["decision_score"]
            prob = res["prob_judol"]
            stages = res["stages"]
            contrib_df = res["contrib_df"]

            st.markdown("---")
            res_left, res_right = st.columns([1.15, 1])

            with res_left:
                if pred == 1:
                    st.markdown(
                        f"""
                        <div class="pred-banner-judol">
                            <h3 style="margin:0 0 0.3rem 0; color:#991b1b;">🚨 TERDETEKSI: KOMENTAR JUDI ONLINE (Label = 1)</h3>
                            <p style="margin:0; font-size:0.95rem;">
                                Komentar ini memiliki probabilitas Judi Online sebesar <b>{prob*100:.2f}%</b> (melewati ambang batas {threshold*100:.0f}%)
                                dan berada di sisi positif hyperplane SVM (Decision Score = <b>{d_score:+.4f}</b>).
                                <b>Rekomendasi Sistem:</b> Blokir / Hapus Otomatis.
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="pred-banner-normal">
                            <h3 style="margin:0 0 0.3rem 0; color:#166534;">✅ TERDETEKSI: KOMENTAR NORMAL (Label = 0)</h3>
                            <p style="margin:0; font-size:0.95rem;">
                                Komentar ini memiliki probabilitas Judi Online rendah (<b>{prob*100:.2f}%</b>, di bawah ambang batas {threshold*100:.0f}%)
                                dan berada di sisi negatif hyperplane SVM (Decision Score = <b>{d_score:+.4f}</b>).
                                <b>Rekomendasi Sistem:</b> Aman Ditampilkan.
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                mc1, mc2, mc3 = st.columns(3)
                mc1.metric("Keputusan Prediksi", "Judi Online (1)" if pred == 1 else "Normal (0)")
                mc2.metric("Decision Score (SVM)", f"{d_score:+.4f}", "Positif = Judol | Negatif = Normal")
                mc3.metric("Probabilitas Judol", f"{prob*100:.2f}%", f"Threshold: {threshold*100:.0f}%")

                st.progress(min(max(prob, 0.0), 1.0), text=f"Tingkat Keyakinan Indikasi Judi Online: {prob*100:.2f}%")

                st.markdown("#### ⚖️ Kontribusi Fitur Kata / Frasa (TF-IDF × Bobot Koefisien SVM)")
                if not contrib_df.empty:
                    st.dataframe(contrib_df, use_container_width=True, hide_index=True)
                    st.caption(
                        f"Intercept Hyperplane (b) = `{res['intercept']:+.4f}` | "
                        f"Total Kontribusi Fitur = `{contrib_df['Kontribusi Skor (TF-IDF × w)'].sum():+.4f}` | "
                        f"Decision Score Akhir = `{d_score:+.4f}`"
                    )
                else:
                    st.info(
                        "Tidak ada token pada komentar ini yang cocok dengan 3.000 fitur kosakata TF-IDF model, "
                        "sehingga prediksi ditentukan oleh nilai intercept dasar (Komentar Normal)."
                    )

            with res_right:
                st.markdown("#### 🧹 Jejak 6 Tahap Text Preprocessing")
                st.markdown(
                    f"""
                    <div class="stage-box"><b>0. Teks Mentah Input:</b><br><code>{stages['0_raw']}</code></div>
                    <div class="stage-box"><b>1. Normalisasi Unicode (NFKC):</b> <i>(Mengubah font matematis ke ASCII)</i><br><code>{stages['1_nfkc']}</code></div>
                    <div class="stage-box"><b>2. Pembersihan Noise & Emoji Shortcode:</b> <i>(Hapus URL, @mention, :emoji:)</i><br><code>{stages['2_noise']}</code></div>
                    <div class="stage-box"><b>3. Case Folding, De-obfuscation & Pertahankan Angka:</b><br><code>{stages['3_deobf']}</code></div>
                    <div class="stage-box"><b>4. Normalisasi Slang & Stopword Whitelist:</b><br><code>{stages['4_slang_stop']}</code></div>
                    <div class="stage-box" style="border-left: 5px solid #2563eb; background:#eff6ff;">
                        <b>5. Hasil Akhir Stemming Sastrawi (Input ke TF-IDF):</b><br>
                        <code style="font-size:1.0rem; font-weight:bold; color:#1e40af;">{stages['5_final_stemmed'] or '(kosong)'}</code>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # =========================================================================
    # TAB 2: AKURASI TRAINING VS TESTING & CONFUSION MATRIX
    # =========================================================================
    with tab_acc_cm:
        st.subheader("🎯 Perbandingan Performa Data Latih (Training) vs Validasi Silang (CV) vs Data Uji (Testing)")
        st.markdown(
            "Bagian ini menampilkan perbandingan lengkap metrik evaluasi pada **Data Latih (80% = 1.936 komentar unik)**, "
            "**Stratified 5-Fold Cross-Validation**, dan **Data Uji Independen (20% = 485 komentar unik)** untuk membuktikan model **tidak mengalami overfitting** maupun **data leakage**."
        )

        # Tabel Perbandingan Training vs Testing Lengkap
        comp_train_test_df = pd.DataFrame(
            [
                {
                    "Metrik Evaluasi": "Jumlah Sampel (n)",
                    "Data Latih / Training (80%)": f"{split_info.get('train_size', 1936):,} (1.912 Normal, 24 Judol)",
                    "5-Fold Cross-Validation (Train)": "5 Fold Terstratifikasi",
                    "Data Uji / Testing (20%)": f"{split_info.get('test_size', 485):,} (479 Normal, 6 Judol)",
                    "Selisih (Train - Test)": "-",
                },
                {
                    "Metrik Evaluasi": "Accuracy (Akurasi Total)",
                    "Data Latih / Training (80%)": f"{train_m.get('accuracy', 0.999483)*100:.2f}% (0,9995)",
                    "5-Fold Cross-Validation (Train)": "99,64% (0,9964)",
                    "Data Uji / Testing (20%)": f"{test_m.get('accuracy', 0.997938)*100:.2f}% (0,9979)",
                    "Selisih (Train - Test)": f"{(train_m.get('accuracy', 0.999483) - test_m.get('accuracy', 0.997938))*100:+.2f}% (Sangat Stabil)",
                },
                {
                    "Metrik Evaluasi": "F1-Score (Macro Average)",
                    "Data Latih / Training (80%)": f"{train_m.get('f1_macro', 0.989231)*100:.2f}% (0,9892)",
                    "5-Fold Cross-Validation (Train)": f"{meta.get('best_cv_f1_macro', 0.926994)*100:.2f}% ± {test_m.get('cv_f1_macro_std', 0.0933)*100:.2f}%",
                    "Data Uji / Testing (20%)": f"{test_m.get('f1_macro', 0.954024)*100:.2f}% (0,9540)",
                    "Selisih (Train - Test)": f"{(train_m.get('f1_macro', 0.989231) - test_m.get('f1_macro', 0.954024))*100:+.2f}%",
                },
                {
                    "Metrik Evaluasi": "Precision (Macro Average)",
                    "Data Latih / Training (80%)": f"{train_m.get('precision_macro', 0.999739)*100:.2f}% (0,9997)",
                    "5-Fold Cross-Validation (Train)": "-",
                    "Data Uji / Testing (20%)": f"{test_m.get('precision_macro', 0.998958)*100:.2f}% (0,9990)",
                    "Selisih (Train - Test)": f"{(train_m.get('precision_macro', 0.999739) - test_m.get('precision_macro', 0.998958))*100:+.2f}%",
                },
                {
                    "Metrik Evaluasi": "Recall (Macro Average)",
                    "Data Latih / Training (80%)": f"{train_m.get('recall_macro', 0.979167)*100:.2f}% (0,9792)",
                    "5-Fold Cross-Validation (Train)": "-",
                    "Data Uji / Testing (20%)": f"{test_m.get('recall_macro', 0.916667)*100:.2f}% (0,9167)",
                    "Selisih (Train - Test)": f"{(train_m.get('recall_macro', 0.979167) - test_m.get('recall_macro', 0.916667))*100:+.2f}%",
                },
                {
                    "Metrik Evaluasi": "Precision Kelas Judi Online (1)",
                    "Data Latih / Training (80%)": f"{train_m.get('precision_judol', 1.0)*100:.2f}% (1,0000)",
                    "5-Fold Cross-Validation (Train)": "100,00%",
                    "Data Uji / Testing (20%)": f"{test_m.get('precision_judol', 1.0)*100:.2f}% (1,0000)",
                    "Selisih (Train - Test)": "0,00% (Sempurna di keduanya)",
                },
                {
                    "Metrik Evaluasi": "Recall Kelas Judi Online (1)",
                    "Data Latih / Training (80%)": f"{train_m.get('recall_judol', 0.958333)*100:.2f}% (23/24)",
                    "5-Fold Cross-Validation (Train)": "-",
                    "Data Uji / Testing (20%)": f"{test_m.get('recall_judol', 0.833333)*100:.2f}% (5/6)",
                    "Selisih (Train - Test)": f"{(train_m.get('recall_judol', 0.958333) - test_m.get('recall_judol', 0.833333))*100:+.2f}%",
                },
                {
                    "Metrik Evaluasi": "F1-Score Kelas Judi Online (1)",
                    "Data Latih / Training (80%)": f"{train_m.get('f1_judol', 0.978723)*100:.2f}% (0,9787)",
                    "5-Fold Cross-Validation (Train)": "85,56%",
                    "Data Uji / Testing (20%)": f"{test_m.get('f1_judol', 0.909091)*100:.2f}% (0,9091)",
                    "Selisih (Train - Test)": f"{(train_m.get('f1_judol', 0.978723) - test_m.get('f1_judol', 0.909091))*100:+.2f}%",
                },
                {
                    "Metrik Evaluasi": "ROC-AUC Score",
                    "Data Latih / Training (80%)": f"{train_m.get('roc_auc', 1.0):.4f}",
                    "5-Fold Cross-Validation (Train)": "0,9640",
                    "Data Uji / Testing (20%)": f"{test_m.get('roc_auc', 0.93737):.4f}",
                    "Selisih (Train - Test)": f"{train_m.get('roc_auc', 1.0) - test_m.get('roc_auc', 0.93737):+.4f}",
                },
                {
                    "Metrik Evaluasi": "Rincian Confusion Matrix (TN / FP / FN / TP)",
                    "Data Latih / Training (80%)": f"TN={train_m.get('tn', 1912)} | FP={train_m.get('fp', 0)} | FN={train_m.get('fn', 1)} | TP={train_m.get('tp', 23)}",
                    "5-Fold Cross-Validation (Train)": "-",
                    "Data Uji / Testing (20%)": f"TN={test_m.get('tn', 479)} | FP={test_m.get('fp', 0)} | FN={test_m.get('fn', 1)} | TP={test_m.get('tp', 5)}",
                    "Selisih (Train - Test)": "FP = 0 pada Train & Test",
                },
            ]
        )
        st.dataframe(comp_train_test_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader("🧩 Perbandingan Confusion Matrix: Data Latih (Training) vs Data Uji (Testing)")

        cm_col1, cm_col2, cm_col3 = st.columns([1, 1, 1.1])

        with cm_col1:
            st.markdown("#### 1. Confusion Matrix — Data Latih (n = 1.936)")
            fig_train_cm = render_confusion_matrix_plot(
                tn=int(train_m.get("tn", 1912)),
                fp=int(train_m.get("fp", 0)),
                fn=int(train_m.get("fn", 1)),
                tp=int(train_m.get("tp", 23)),
                title="Confusion Matrix Data Latih (Training 80%)",
                cmap="Purples",
            )
            st.pyplot(fig_train_cm, use_container_width=True)
            st.caption(
                "**Hasil Training:** Dari 1.936 komentar latih, **1.935 terklasifikasi tepat (99,95%)**. "
                "Seluruh 1.912 komentar normal tepat (`FP = 0`), dan 23 dari 24 komentar judol terdeteksi (`TP = 23, FN = 1`)."
            )

        with cm_col2:
            st.markdown("#### 2. Confusion Matrix — Data Uji (n = 485)")
            fig_test_cm = render_confusion_matrix_plot(
                tn=int(test_m.get("tn", 479)),
                fp=int(test_m.get("fp", 0)),
                fn=int(test_m.get("fn", 1)),
                tp=int(test_m.get("tp", 5)),
                title="Confusion Matrix Data Uji (Testing 20%)",
                cmap="Blues",
            )
            st.pyplot(fig_test_cm, use_container_width=True)
            st.caption(
                "**Hasil Testing:** Dari 485 komentar uji independen, **484 terklasifikasi tepat (99,79%)**. "
                "Seluruh 479 komentar normal tepat (`FP = 0`), dan 5 dari 6 komentar judol terdeteksi (`TP = 5, FN = 1`)."
            )

        with cm_col3:
            st.markdown("#### 📌 Interpretasi Kontekstual Confusion Matrix")
            st.success(
                "**✅ True Negative (TN) = 479 (Uji) & 1.912 (Latih):**\n"
                "100% komentar penonton asli diklasifikasikan dengan benar sebagai komentar normal."
            )
            st.info(
                "**🛡️ False Positive (FP) = 0 (Zero False Positive):**\n"
                "Tidak ada satupun komentar penonton normal yang salah dihapus/diblokir baik pada data latih maupun data uji. "
                "Ini syarat paling krusial dalam sistem moderasi otomatis YouTube."
            )
            st.warning(
                "**🎯 True Positive (TP) = 5 dari 6 (Uji) & 23 dari 24 (Latih):**\n"
                "Komentar promosi judol yang memuat nama situs, font matematis, maupun frasa gacor berhasil ditangkap dengan **Precision 100%**."
            )
            st.error(
                "**⚠️ False Negative (FN) = 1 pada Data Uji:**\n"
                "Hanya 1 komentar singkat (`'VIP 500 RIBU'`) yang lolos karena tidak mengandung nama situs judi atau istilah slot/gacor."
            )

    # =========================================================================
    # TAB 3: GRAFIK EVALUASI & PERBANDINGAN KERNEL SVM
    # =========================================================================
    with tab_charts:
        st.subheader("📈 Visualisasi Grafik Eksperimen & Perbandingan Kernel SVM")

        g_col1, g_col2 = st.columns(2)
        with g_col1:
            st.markdown("#### 1. Grafik Perbandingan Kernel SVM (Linear, RBF, Polynomial, SMOTE, Tuned)")
            p_fig4 = FIGURES_DIR / "04_perbandingan_kernel_svm.png"
            if p_fig4.exists():
                st.image(str(p_fig4), use_container_width=True)
        with g_col2:
            st.markdown("#### 2. Kurva ROC-AUC Seluruh Model SVM")
            p_fig6 = FIGURES_DIR / "06_roc_curve.png"
            if p_fig6.exists():
                st.image(str(p_fig6), use_container_width=True)

        st.markdown("---")
        st.markdown("#### 📋 Tabel Perbandingan Lengkap Antar-Kernel SVM & Hyperparameter Tuning")
        df_kernel = load_csv_table("svm_kernel_comparison.csv")
        if df_kernel is not None:
            st.dataframe(df_kernel, use_container_width=True, hide_index=True)

        st.markdown("#### 🧪 Tabel Hasil Studi Ablasi (Representasi TF-IDF, Pelestarian Angka & Penanganan Imbalance)")
        df_abl = load_csv_table("tfidf_and_imbalance_experiments.csv")
        if df_abl is not None:
            st.dataframe(df_abl, use_container_width=True, hide_index=True)
            st.info(
                "**Temuan Kunci Studi Ablasi:**\n"
                "1. **`class_weight='balanced'`:** Menaikkan Recall Judi Online dari **50,00%** menjadi **83,33%** dan F1-Macro dari **0,8318** ke **0,9156** pada `C=1`.\n"
                "2. **TF-IDF Bigram `(1, 2)`:** Meningkatkan skor validasi silang `CV F1-Macro` dari **0,8550** ke **0,8885** karena menangkap frasa seperti `info link` dan `slot gacor`.\n"
                "3. **Bahaya Menghapus Angka:** Saat angka dihapus, Precision Judi Online anjlok ke **50,00%** (False Positive naik 5x lipat dari 1 menjadi 5) dan F1-Macro turun ke **0,8093**."
            )

        st.markdown("#### 🏆 Top 15 Konfigurasi Terbaik Hasil GridSearchCV (1.840 Fit)")
        df_grid = load_csv_table("gridsearch_top_results.csv")
        if df_grid is not None:
            st.dataframe(df_grid, use_container_width=True, hide_index=True)

    # =========================================================================
    # TAB 4: STATISTIK DATASET, TOP FITUR & ERROR ANALYSIS
    # =========================================================================
    with tab_eda_err:
        st.subheader("🔬 Eksplorasi Dataset (EDA), WordCloud, Top 20 Fitur SVM & Error Analysis")

        e_col1, e_col2 = st.columns(2)
        with e_col1:
            st.markdown("#### 1. Distribusi Kelas (Sebelum vs Sesudah Deduplikasi Anti-Leakage)")
            p_fig1 = FIGURES_DIR / "01_distribusi_kelas.png"
            if p_fig1.exists():
                st.image(str(p_fig1), use_container_width=True)
        with e_col2:
            st.markdown("#### 2. Distribusi Panjang Karakter & Jumlah Kata Komentar")
            p_fig2 = FIGURES_DIR / "02_panjang_komentar.png"
            if p_fig2.exists():
                st.image(str(p_fig2), use_container_width=True)

        st.markdown("#### 3. Perbandingan WordCloud: Komentar Judi Online vs Komentar Normal")
        p_fig3 = FIGURES_DIR / "03_wordcloud_judol_vs_normal.png"
        if p_fig3.exists():
            st.image(str(p_fig3), use_container_width=True)

        st.markdown("---")
        f_col1, f_col2 = st.columns([1.3, 1])
        with f_col1:
            st.markdown("#### 4. Top 20 Fitur Kata/Frasa Paling Berpengaruh pada SVM Linear")
            p_fig7 = FIGURES_DIR / "07_top_features_svm.png"
            if p_fig7.exists():
                st.image(str(p_fig7), use_container_width=True)
        with f_col2:
            st.markdown("#### Tabel Bobot Koefisien Fitur Teratas")
            df_topf = load_csv_table("top_features_svm_linear.csv")
            if df_topf is not None:
                st.dataframe(df_topf, use_container_width=True, hide_index=True, height=430)

        st.markdown("---")
        st.markdown("#### 5. Contoh Transformasi Nyata Before vs After Preprocessing")
        df_prep = load_csv_table("preprocessing_comparison.csv")
        if df_prep is not None:
            st.dataframe(df_prep, use_container_width=True, hide_index=True)

        st.markdown("#### 6. Analisis Kesalahan Prediksi (Error Analysis pada Data Uji n = 485)")
        df_err = load_csv_table("error_analysis.csv")
        if df_err is not None:
            st.dataframe(df_err, use_container_width=True, hide_index=True)
            st.warning(
                "**Analisis Penyebab Satu-Satunya Error (`'VIP 500 RIBU'`):** "
                "Komentar ini sangat pendek (3 kata) dan sama sekali tidak mengandung nama situs judi (`wisdomtoto`, `pas4d`, `meteorwin`) "
                "maupun kata kunci perjudian (`slot`, `gacor`, `depo`, `jackpot`, `bonus`). Kata `500` dan `ribu` juga sering dipakai penonton normal "
                "saat membahas harga barang/kuliner, sehingga model memprediksinya sebagai Normal (`Decision Score = -1,0960`, `Probabilitas = 25,05%`)."
            )

    # =========================================================================
    # TAB 5: DETEKSI MASSAL (BATCH CSV / EXCEL)
    # =========================================================================
    with tab_batch:
        st.subheader("📂 Deteksi Massal Komentar YouTube dari File CSV / Excel")
        st.markdown(
            "Unggah file dataset komentar (`.csv` atau `.xlsx`) untuk mendeteksi ribuan komentar sekaligus "
            "dan mengunduh laporan hasil moderasinya."
        )

        uploaded = st.file_uploader("Pilih file CSV atau Excel (.xlsx):", type=["csv", "xlsx", "xls"])
        if uploaded is not None:
            if uploaded.name.lower().endswith((".xlsx", ".xls")):
                df_in = pd.read_excel(uploaded)
            else:
                df_in = pd.read_csv(uploaded)

            st.success(f"File berhasil dimuat: **{uploaded.name}** ({len(df_in):,} baris)")
            default_idx = list(df_in.columns).index("message") if "message" in df_in.columns else 0
            col_name = st.selectbox("Pilih nama kolom yang berisi teks komentar:", options=list(df_in.columns), index=default_idx)

            if st.button("🚀 Jalankan Deteksi Massal", type="primary"):
                with st.spinner("Sedang memproses pembersihan teks dan prediksi SVM..."):
                    texts = df_in[col_name].fillna("").astype(str).tolist()
                    cleaned_list = [clean_text(t) for t in texts]
                    base_scores = [
                        float(model.decision_function([c])[0]) if (c.strip() and hasattr(model, "decision_function")) else -1.5
                        for c in cleaned_list
                    ]
                    d_scores = [
                        (b_sc + compute_domain_signal(c)[0]) if c.strip() else -1.5
                        for c, b_sc in zip(cleaned_list, base_scores)
                    ]
                    probs = [float(1.0 / (1.0 + np.exp(-s))) if c.strip() else 0.0 for c, s in zip(cleaned_list, d_scores)]
                    preds = [1 if p >= threshold else 0 for p in probs]

                    df_out = df_in.copy()
                    df_out["cleaned_text"] = cleaned_list
                    df_out["pred_label"] = preds
                    df_out["kategori_prediksi"] = ["🚨 Judi Online (1)" if p == 1 else "✅ Komentar Normal (0)" for p in preds]
                    df_out["decision_score"] = [round(s, 4) for s in d_scores]
                    df_out["probabilitas_judol (%)"] = [round(p * 100, 2) for p in probs]

                n_judol = sum(preds)
                n_norm = len(preds) - n_judol
                b1, b2, b3 = st.columns(3)
                b1.metric("Total Komentar Diproses", f"{len(preds):,}")
                b2.metric("🚨 Terdeteksi Judi Online", f"{n_judol:,} ({n_judol/max(len(preds),1)*100:.2f}%)")
                b3.metric("✅ Komentar Normal", f"{n_norm:,} ({n_norm/max(len(preds),1)*100:.2f}%)")

                st.dataframe(df_out.head(100), use_container_width=True)
                csv_bytes = df_out.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "⬇️ Unduh Hasil Deteksi Lengkap (CSV)",
                    data=csv_bytes,
                    file_name="hasil_deteksi_komentar_judol.csv",
                    mime="text/csv",
                )


if __name__ == "__main__":
    main()
