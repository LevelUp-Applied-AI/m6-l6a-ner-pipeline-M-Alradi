"""
Module 6 Week B — Cross-Lingual Embedding Analysis

Investigate whether multilingual BERT places English and Arabic
climate texts into a shared semantic embedding space.
"""

import arabic_reshaper
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# Configuration
# ============================================================

MODEL_NAME = "bert-base-multilingual-cased"

DATA_PATH = "data/climate_articles.csv"

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

HEATMAP_PATH = OUTPUT_DIR / "cross_lingual_heatmap.png"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# Data Loading
# ============================================================

def load_data(filepath=DATA_PATH):
    """
    Load climate dataset.

    Returns:
        DataFrame
    """
    return pd.read_csv(filepath)


def select_texts(df, n_per_language=10):
    """
    Select English and Arabic texts.

    Args:
        df: climate DataFrame
        n_per_language: number of texts per language

    Returns:
        combined_df
    """

    df_en = (
        df[df["language"] == "en"]
        .dropna(subset=["text"])
        .head(n_per_language)
        .copy()
    )

    df_ar = (
        df[df["language"] == "ar"]
        .dropna(subset=["text"])
        .head(n_per_language)
        .copy()
    )

    combined = pd.concat([df_en, df_ar], ignore_index=True)

    return combined


# ============================================================
# Embedding Functions
# ============================================================

def mean_pooling(last_hidden_state, attention_mask):
    """
    Mean pooling over token embeddings.

    Args:
        last_hidden_state: model hidden states
        attention_mask: attention mask

    Returns:
        pooled embeddings
    """

    mask = attention_mask.unsqueeze(-1).expand(
        last_hidden_state.size()
    ).float()

    masked_embeddings = last_hidden_state * mask

    summed = torch.sum(masked_embeddings, dim=1)

    counts = torch.clamp(mask.sum(dim=1), min=1e-9)

    return summed / counts


def extract_embeddings(texts, tokenizer, model):
    """
    Extract multilingual BERT embeddings.

    Args:
        texts: list of strings
        tokenizer: HF tokenizer
        model: HF model

    Returns:
        numpy array of embeddings
    """

    embeddings = []

    model.eval()

    with torch.no_grad():

        for text in texts:

            encoded = tokenizer(
                text,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt"
            )

            encoded = {
                k: v.to(DEVICE)
                for k, v in encoded.items()
            }

            outputs = model(**encoded)

            pooled = mean_pooling(
                outputs.last_hidden_state,
                encoded["attention_mask"]
            )

            embeddings.append(
                pooled.squeeze().cpu().numpy()
            )

    return np.array(embeddings)


# ============================================================
# Similarity + Visualization
# ============================================================

def compute_similarity_matrix(embeddings):
    """
    Compute cosine similarity matrix.

    Args:
        embeddings: embedding matrix

    Returns:
        similarity matrix
    """
    return cosine_similarity(embeddings)


def shorten(text, limit=20):
    """
    Shorten labels for heatmap and fix Arabic rendering.
    """

    text = str(text).replace("\n", " ")

    if len(text) > limit:
        text = text[:limit] + "..."

    # Detect Arabic characters
    if any("\u0600" <= ch <= "\u06FF" for ch in text):
        text = fix_arabic_text(text)

    return text


def plot_heatmap(similarity_matrix, labels):
    """
    Create and save similarity heatmap.
    """
    
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.figure(figsize=(14, 12))

    sns.heatmap(
        similarity_matrix,
        xticklabels=labels,
        yticklabels=labels,
        cmap="viridis"
    )

    plt.title("Cross-Lingual Similarity Heatmap")
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(fontsize=8)

    plt.tight_layout()

    plt.savefig(HEATMAP_PATH)

    print(f"\nSaved heatmap to: {HEATMAP_PATH}")


# ============================================================
# Analysis Helpers
# ============================================================

def analyze_cross_lingual_similarity(df, similarity_matrix):
    """
    Compare:
    - cross-lingual similarities
    - within-language similarities
    """

    languages = df["language"].tolist()

    cross_scores = []
    within_scores = []

    n = len(df)

    for i in range(n):
        for j in range(i + 1, n):

            score = similarity_matrix[i][j]

            if languages[i] != languages[j]:
                cross_scores.append(score)
            else:
                within_scores.append(score)

    print("\n==============================")
    print("Similarity Analysis")
    print("==============================")

    print(f"Average cross-lingual similarity: "
          f"{np.mean(cross_scores):.4f}")

    print(f"Average within-language similarity: "
          f"{np.mean(within_scores):.4f}")


def show_top_cross_lingual_pairs(df, similarity_matrix, top_k=5):
    """
    Show strongest EN-AR similarity pairs.
    """

    print("\n==============================")
    print("Top Cross-Lingual Pairs")
    print("==============================")

    pairs = []

    n = len(df)

    for i in range(n):
        for j in range(i + 1, n):

            lang_i = df.iloc[i]["language"]
            lang_j = df.iloc[j]["language"]

            if lang_i != lang_j:

                pairs.append({
                    "i": i,
                    "j": j,
                    "score": similarity_matrix[i][j]
                })

    pairs = sorted(
        pairs,
        key=lambda x: x["score"],
        reverse=True
    )

    for pair in pairs[:top_k]:

        i = pair["i"]
        j = pair["j"]

        score = pair["score"]

        text_i = shorten(df.iloc[i]["text"], 80)
        text_j = shorten(df.iloc[j]["text"], 80)

        print(f"\nSimilarity: {score:.4f}")
        print(f"[{df.iloc[i]['language']}] {text_i}")
        print(f"[{df.iloc[j]['language']}] {text_j}")

def fix_arabic_text(text):
    """
    Fix Arabic rendering for matplotlib.
    """

    reshaped = arabic_reshaper.reshape(str(text))
    return reshaped[::-1]


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    print("Loading multilingual model...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModel.from_pretrained(MODEL_NAME)

    model.to(DEVICE)

    print(f"Using device: {DEVICE}")

    # --------------------------------------------------------
    # Load Dataset
    # --------------------------------------------------------

    df = load_data()

    print(f"\nDataset shape: {df.shape}")

    selected_df = select_texts(df, n_per_language=10)

    print(f"Selected texts: {len(selected_df)}")

    print("\nLanguage distribution:")
    print(selected_df["language"].value_counts())

    # --------------------------------------------------------
    # Extract Embeddings
    # --------------------------------------------------------

    texts = selected_df["text"].tolist()

    print("\nExtracting embeddings...")

    embeddings = extract_embeddings(
        texts,
        tokenizer,
        model
    )

    print(f"Embeddings shape: {embeddings.shape}")

    # --------------------------------------------------------
    # Similarity Matrix
    # --------------------------------------------------------

    similarity_matrix = compute_similarity_matrix(
        embeddings
    )

    print("\nSimilarity matrix shape:")
    print(similarity_matrix.shape)

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    labels = [
        f"{lang}: {shorten(text)}"
        for lang, text in zip(
            selected_df["language"],
            selected_df["text"]
        )
    ]

    # --------------------------------------------------------
    # Heatmap
    # --------------------------------------------------------

    plot_heatmap(
        similarity_matrix,
        labels
    )

    # --------------------------------------------------------
    # Analysis
    # --------------------------------------------------------

    analyze_cross_lingual_similarity(
        selected_df,
        similarity_matrix
    )

    show_top_cross_lingual_pairs(
        selected_df,
        similarity_matrix,
        top_k=5
    )

    print("\nDone.")