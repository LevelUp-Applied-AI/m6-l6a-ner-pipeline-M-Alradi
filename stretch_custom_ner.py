"""
Extends the base spaCy NER model with an EntityRuler containing
climate-domain patterns. Runs before/after comparisons and evaluates
performance against the gold standard.

Imports shared helpers from ner_pipeline.py to avoid duplication.
Run: python stretch_custom_ner.py
"""

import sys
import pandas as pd
import spacy
from spacy.pipeline import EntityRuler

sys.path.insert(0, ".")
from ner_pipeline import load_data, extract_spacy_entities, evaluate_ner


# ── 1. Custom patterns ────────────────────────────────────────────────────────
# At least 10 patterns across 4 labels:
#   CLIMATE_EVENT, POLICY, REPORT, THRESHOLD

CUSTOM_PATTERNS = [
    # CLIMATE_EVENT
    {"label": "CLIMATE_EVENT", "pattern": "El Niño"},
    {"label": "CLIMATE_EVENT", "pattern": "La Niña"},
    {"label": "CLIMATE_EVENT", "pattern": "Arctic amplification"},
    {"label": "CLIMATE_EVENT", "pattern": [{"LOWER": "heat"}, {"LOWER": "dome"}]},
    {"label": "CLIMATE_EVENT", "pattern": [{"LOWER": "flash"}, {"LOWER": "drought"}]},

    # POLICY
    {"label": "POLICY", "pattern": "Paris Agreement"},
    {"label": "POLICY", "pattern": "Kyoto Protocol"},
    {"label": "POLICY", "pattern": "Green New Deal"},
    {"label": "POLICY", "pattern": [{"TEXT": "COP"}, {"IS_DIGIT": True}]},        # COP28, COP30, …
    {"label": "POLICY", "pattern": [{"LOWER": "net"}, {"LOWER": "zero"}, {"LOWER": "pledge"}]},

    # REPORT
    {"label": "REPORT", "pattern": [{"TEXT": "IPCC"}, {"LOWER": {"IN": ["report", "assessment"]}}]},
    {"label": "REPORT", "pattern": "Sixth Assessment Report"},
    {"label": "REPORT", "pattern": "Fifth Assessment Report"},
    {"label": "REPORT", "pattern": [{"LOWER": "emissions"}, {"LOWER": "gap"}, {"LOWER": "report"}]},
    {"label": "REPORT", "pattern": [{"LOWER": "state"}, {"LOWER": "of"}, {"LOWER": "the"}, {"LOWER": "climate"}]},

    # THRESHOLD
    {"label": "THRESHOLD", "pattern": [{"LIKE_NUM": True}, {"TEXT": {"REGEX": r"°C|℃"}}, {"LOWER": "target", "OP": "?"}]},
    {"label": "THRESHOLD", "pattern": [{"LIKE_NUM": True}, {"LOWER": "degrees"}, {"LOWER": "celsius"}]},
    {"label": "THRESHOLD", "pattern": "1.5°C"},
    {"label": "THRESHOLD", "pattern": "2°C"},
    {"label": "THRESHOLD", "pattern": [{"LIKE_NUM": True}, {"LOWER": "ppm"}, {"LOWER": "co2", "OP": "?"}]},
]


# ── 2. Pipeline builder ───────────────────────────────────────────────────────

def build_pipeline(position: str = "before_ner") -> spacy.language.Language:
    """Load en_core_web_sm and insert an EntityRuler with climate patterns.

    Args:
        position: "before_ner"  → rules win over the model (higher priority)
                  "after_ner"   → model wins; rules only fill gaps

    Returns:
        A spaCy Language object with the EntityRuler added.
    """
    nlp = spacy.load("en_core_web_sm")

    ruler = nlp.add_pipe(
        "entity_ruler",
        before="ner" if position == "before_ner" else None,
        config={"overwrite_ents": position == "before_ner"},
    )
    ruler.add_patterns(CUSTOM_PATTERNS)
    return nlp


# ── 3. Before / After comparison ─────────────────────────────────────────────

def run_comparison(df: pd.DataFrame) -> dict:
    """Run baseline, ruler-before, and ruler-after on the English corpus.

    Args:
        df: Full climate_articles DataFrame.

    Returns:
        Dict with keys 'baseline', 'before', 'after' → entity DataFrames.
    """
    print("\n=== Running baseline (no ruler) ===")
    nlp_base = spacy.load("en_core_web_sm")
    baseline_df = extract_spacy_entities(df, nlp_base)
    print(f"  Entities found: {len(baseline_df)}")

    print("\n=== Running ruler BEFORE NER (rules override model) ===")
    nlp_before = build_pipeline("before_ner")
    before_df = extract_spacy_entities(df, nlp_before)
    print(f"  Entities found: {len(before_df)}")

    print("\n=== Running ruler AFTER NER (model overrides rules) ===")
    nlp_after = build_pipeline("after_ner")
    after_df = extract_spacy_entities(df, nlp_after)
    print(f"  Entities found: {len(after_df)}")

    return {"baseline": baseline_df, "before": before_df, "after": after_df}


def print_comparison(results: dict) -> None:
    """Print a readable before/after entity-label breakdown."""
    
    print("\n─── Label distribution ─────────────────────────────────────────")
    print(f"{'Label':<20} {'Baseline':>10} {'Before':>10} {'After':>10}")
    print("-" * 55)

    all_labels = sorted(
        set(results["baseline"]["entity_label"].unique())
        | set(results["before"]["entity_label"].unique())
        | set(results["after"]["entity_label"].unique())
    )

    def count(df, label):
        return int((df["entity_label"] == label).sum())

    for label in all_labels:
        b = count(results["baseline"], label)
        bf = count(results["before"], label)
        af = count(results["after"], label)
        print(f"{label:<20} {b:>10} {bf:>10} {af:>10}")

    print()
    # Show sample custom entities found
    custom_labels = ["CLIMATE_EVENT", "POLICY", "REPORT", "THRESHOLD"]
    for label in custom_labels:
        subset = results["before"][results["before"]["entity_label"] == label]
        if not subset.empty:
            examples = subset["entity_text"].unique()[:5].tolist()
            print(f"  {label} examples: {examples}")


# ── 4. Evaluation ─────────────────────────────────────────────────────────────

def run_evaluation(results: dict, gold_df: pd.DataFrame) -> None:
    """Evaluate baseline and ruler-before against gold standard.

    Evaluation is only meaningful for standard labels that exist in the
    gold set (ORG, GPE, DATE, LAW, …). Custom labels are assessed
    qualitatively below.

    Args:
        results: Dict from run_comparison.
        gold_df: Gold-standard entity DataFrame.
    """
    # Determine which labels are in gold
    gold_labels = set(gold_df["entity_label"].unique())
    print(f"\n=== Gold labels: {sorted(gold_labels)} ===")

    def filter_standard(df):
        return df[df["entity_label"].isin(gold_labels)].copy()

    for name in ("baseline", "before", "after"):
        pred = filter_standard(results[name])
        metrics = evaluate_ner(pred, gold_df)
        print(
            f"  [{name:>8}]  "
            f"P={metrics['precision']:.3f}  "
            f"R={metrics['recall']:.3f}  "
            f"F1={metrics['f1']:.3f}"
        )


# ── 5. Qualitative analysis (custom labels) ───────────────────────────────────

def qualitative_analysis(before_df: pd.DataFrame) -> None:
    """Print examples for each custom label to judge correctness."""
    custom_labels = ["CLIMATE_EVENT", "POLICY", "REPORT", "THRESHOLD"]
    print("\n=== Qualitative check – custom labels (ruler BEFORE) ===")
    for label in custom_labels:
        subset = before_df[before_df["entity_label"] == label]
        print(f"\n  {label}  ({len(subset)} total hits)")
        for _, row in subset.head(5).iterrows():
            print(f"    text_id={row['text_id']}  '{row['entity_text']}'")


# ── 6. Write before_after output ──────────────────────────────────────────────

def write_before_after(results: dict, path: str = "before_after.md") -> None:
    lines = ["# Before / After NER Comparison\n"]
    for name, df in results.items():
        lines.append(f"## {name.capitalize()}\n")
        lines.append(f"Total entities: {len(df)}\n")
        counts = df["entity_label"].value_counts().to_dict()
        for label, cnt in sorted(counts.items()):
            lines.append(f"- {label}: {cnt}\n")
        lines.append("\n")

    with open(path, "w") as f:
        f.writelines(lines)
    print(f"\nWrote {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = load_data("data/climate_articles.csv")

    # Before / after comparison
    results = run_comparison(df)
    print_comparison(results)

    # Write output file
    write_before_after(results)

    # Evaluate against gold standard
    gold_df = pd.read_csv("data/gold_entities.csv")
    print("\n=== Evaluation vs gold standard ===")
    run_evaluation(results, gold_df)

    # Qualitative check
    qualitative_analysis(results["before"])

    print("\nDone. See before_after.md for full output.")
