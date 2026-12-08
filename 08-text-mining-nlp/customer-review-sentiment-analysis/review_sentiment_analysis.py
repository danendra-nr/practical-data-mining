"""
Customer Review Sentiment & Complaint Topic Analysis Pipeline
Text Mining & NLP untuk membantu penjual UMKM memahami kepuasan dan keluhan pembeli.
"""

import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

sns.set_theme(style="whitegrid")
plt.rcParams.update({"font.sans-serif": "DejaVu Sans", "font.size": 10})

SLANG_MAP = {
    "ga": "tidak",
    "gk": "tidak",
    "gak": "tidak",
    "nggak": "tidak",
    "ngga": "tidak",
    "tdk": "tidak",
    "bgt": "banget",
    "bngt": "banget",
    "bgus": "bagus",
    "bgs": "bagus",
    "cpt": "cepat",
    "cepet": "cepat",
    "ori": "original",
    "rekomended": "rekomendasi",
    "recomended": "rekomendasi",
    "rekomen": "rekomendasi",
    "mantul": "mantap",
    "bales": "balas",
    "dibales": "dibalas",
    "nyampe": "sampai",
    "sampe": "sampai",
    "dgn": "dengan",
    "yg": "yang",
    "utk": "untuk",
    "sy": "saya",
    "sdh": "sudah",
    "udh": "sudah",
    "blm": "belum",
    "krn": "karena",
    "karna": "karena",
    "tp": "tapi",
    "jd": "jadi",
    "sm": "sama",
    "aja": "saja",
    "dpt": "dapat",
    "dapet": "dapat",
    "beneran": "benar",
    "makasih": "terima kasih",
}

# Stopwords Bahasa Indonesia (mempertahankan kata negasi seperti 'tidak', 'kurang', 'belum')
STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan", "pada",
    "adalah", "sebagai", "juga", "atau", "karena", "oleh", "dalam", "saat",
    "sudah", "saya", "aku", "kamu", "dia", "mereka", "kita", "kami", "nya",
    "sih", "deh", "kok", "lah", "kah", "pun", "ya", "kak", "min", "gan", "sis",
    "pas", "waktu", "kali", "saja", "bisa", "ada", "lagi", "masih", "kalau",
    "kalo", "buat", "sama", "jadi", "baru", "udah", "tapi", "cuma", "hanya",
}


def load_data(file_path: str) -> pd.DataFrame:
    """Membaca dataset ulasan pembeli dari file Excel."""
    return pd.read_excel(file_path)


def clean_and_normalize_text(text: str) -> str:
    """Membersihkan teks, menormalisasi bahasa gaul marketplace, dan menghapus stopwords."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    normalized = []
    for tok in tokens:
        tok = SLANG_MAP.get(tok, tok)
        if tok not in STOPWORDS_ID and len(tok) > 1:
            normalized.append(tok)
    return " ".join(normalized)


def train_and_evaluate(df: pd.DataFrame):
    """Melatih dan membandingkan model klasifikasi sentimen berbasis TF-IDF."""
    X = df["ulasan_bersih"]
    y = df["sentimen"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    candidates = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Linear SVC": LinearSVC(class_weight="balanced", random_state=42),
        "Multinomial NB": MultinomialNB(alpha=0.5),
    }

    results = []
    trained_pipelines = {}

    for name, clf in candidates.items():
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=3000, min_df=3)),
            ("clf", clf),
        ])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="macro")
        results.append({"Model": name, "Accuracy": acc, "Macro F1-Score": f1})
        trained_pipelines[name] = (pipe, preds)

    results_df = pd.DataFrame(results).sort_values("Macro F1-Score", ascending=False)
    best_name = results_df.iloc[0]["Model"]
    best_pipe, best_preds = trained_pipelines[best_name]

    return results_df, best_name, best_pipe, X_test, y_test, best_preds


def extract_top_keywords(df: pd.DataFrame, top_n: int = 10):
    """Mengekstrak kata kunci pembeda sentimen Negatif dan Positif menggunakan Logistic Regression."""
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=2500, min_df=3)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    pipe.fit(df["ulasan_bersih"], df["sentimen"])
    feature_names = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
    classes = list(pipe.named_steps["clf"].classes_)
    coefs = pipe.named_steps["clf"].coef_

    neg_idx = classes.index("Negatif")
    pos_idx = classes.index("Positif")

    top_neg_indices = np.argsort(coefs[neg_idx])[-top_n:][::-1]
    top_pos_indices = np.argsort(coefs[pos_idx])[-top_n:][::-1]

    neg_keywords = list(zip(feature_names[top_neg_indices], coefs[neg_idx][top_neg_indices]))
    pos_keywords = list(zip(feature_names[top_pos_indices], coefs[pos_idx][top_pos_indices]))
    return neg_keywords, pos_keywords


def save_visualizations(
    df: pd.DataFrame,
    y_test: pd.Series,
    y_pred: np.ndarray,
    neg_keywords: list,
    output_path: str,
):
    """Membuat dashboard visualisasi 4-panel yang mudah dipahami penjual."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "Dashboard Analisis Ulasan & Keluhan Pembeli Toko Online",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # 1. Distribusi Sentimen
    order_sent = ["Positif", "Netral", "Negatif"]
    palette_sent = {"Positif": "#2ecc71", "Netral": "#f39c12", "Negatif": "#e74c3c"}
    sent_counts = df["sentimen"].value_counts().reindex(order_sent)
    sns.barplot(
        x=sent_counts.index,
        y=sent_counts.values,
        hue=sent_counts.index,
        palette=palette_sent,
        legend=False,
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Distribusi Sentimen Ulasan Pembeli")
    axes[0, 0].set_ylabel("Jumlah Ulasan")
    axes[0, 0].set_xlabel("")
    for i, v in enumerate(sent_counts.values):
        axes[0, 0].text(i, v + 25, f"{v} ({v / len(df) * 100:.1f}%)", ha="center", fontweight="bold")

    # 2. Topik Keluhan Utama
    complaints = df[df["topik_keluhan"] != "Tidak Ada Keluhan"]["topik_keluhan"].value_counts()
    sns.barplot(
        x=complaints.values,
        y=complaints.index,
        hue=complaints.index,
        palette="Reds_r",
        legend=False,
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Topik Keluhan Terbanyak (Prioritas Perbaikan)")
    axes[0, 1].set_xlabel("Jumlah Kasus Keluhan")
    axes[0, 1].set_ylabel("")
    for i, v in enumerate(complaints.values):
        axes[0, 1].text(v + 3, i, str(v), va="center", fontweight="bold")

    # 3. Confusion Matrix Model Terbaik
    cm = confusion_matrix(y_test, y_pred, labels=order_sent)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=order_sent)
    disp.plot(ax=axes[1, 0], cmap="Blues", colorbar=False)
    axes[1, 0].set_title("Confusion Matrix Klasifikasi Sentimen (Data Uji)")
    axes[1, 0].grid(False)

    # 4. Kata Kunci Pemicu Sentimen Negatif
    words = [w for w, _ in neg_keywords][::-1]
    scores = [s for _, s in neg_keywords][::-1]
    axes[1, 1].barh(words, scores, color="#c0392b", alpha=0.85)
    axes[1, 1].set_title("Top 10 Kata Kunci Pemicu Ulasan Negatif")
    axes[1, 1].set_xlabel("Bobot Pengaruh (Koefisien TF-IDF)")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=300)
    plt.close()


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "dataset_ulasan_toko.xlsx")

    print("1. Memuat dataset ulasan pembeli...")
    df = load_data(data_path)
    print(f"   Total ulasan: {len(df)} | Kolom: {list(df.columns)}")

    print("\n2. Membersihkan & menormalisasi teks ulasan Bahasa Indonesia...")
    df["ulasan_bersih"] = df["ulasan"].apply(clean_and_normalize_text)

    print("\n3. Melatih & membandingkan model klasifikasi sentimen...")
    results_df, best_name, best_pipe, X_test, y_test, best_preds = train_and_evaluate(df)
    print(results_df.to_string(index=False))

    print(f"\n4. Laporan Evaluasi Model Terbaik ({best_name}):")
    print(classification_report(y_test, best_preds, digits=4))

    neg_kw, pos_kw = extract_top_keywords(df, top_n=10)
    print("5. Top 5 Kata Pemicu Keluhan (Negatif):", [w for w, _ in neg_kw[:5]])
    print("   Top 5 Kata Pemicu Pujian (Positif):", [w for w, _ in pos_kw[:5]])

    print("\n6. Ringkasan Keluhan per Kategori Produk:")
    keluhan_kat = (
        df[df["topik_keluhan"] != "Tidak Ada Keluhan"]
        .groupby(["kategori_produk", "topik_keluhan"])
        .size()
        .unstack(fill_value=0)
    )
    print(keluhan_kat)

    fig_path = os.path.join(base_dir, "review_sentiment_insights.png")
    save_visualizations(df, y_test, best_preds, neg_kw, fig_path)
    print(f"\nVisualisasi berhasil disimpan ke: {fig_path}")


if __name__ == "__main__":
    main()
