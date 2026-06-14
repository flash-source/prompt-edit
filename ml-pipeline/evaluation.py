import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import json
import warnings
warnings.filterwarnings("ignore")

CLEAN_PATH = "mock_dataset_clean.csv"

CATEGORY_PRIMARY_TOOL = {
    "old_money":        "Sepia",
    "cinematic":        "Color Filter",
    "pinterest":        "Brightness",
    "moody":            "Color Filter",
    "dreamy":           "Fade",
    "film":             "Noise",
    "vibrant":          "Color Filter",
    "dark_underexposed":"Brightness",
    "sharp":            "Sharpen",
    "black_and_white":  "Grayscale",
    "vintage":          "Sepia",
    "pixel":            "Pixelate",
    "invert":           "Invert",
    "blur":             "Blur",
}

TOOL_EXPECTED_CONTROL = {
    "Brightness":   "slider",
    "Color Filter": "slider",
    "Noise":        "slider",
    "Fade":         "slider",
    "Pixelate":     "slider",
    "Blur":         "checkbox",
    "Sharpen":      "checkbox",
    "Sepia":        "checkbox",
    "Grayscale":    "checkbox",
    "Invert":       "checkbox",
}

def compute_tool_hit_rate(df: pd.DataFrame) -> float:
    df["expected_primary"] = df["category"].map(CATEGORY_PRIMARY_TOOL)
    grouped = df.groupby(["category", "prompt_clean"])["tool_name"].apply(list).reset_index()
    grouped["expected_primary"] = grouped["category"].map(CATEGORY_PRIMARY_TOOL)
    grouped["hit"] = grouped.apply(
        lambda r: r["expected_primary"] in r["tool_name"], axis=1
    )
    return grouped["hit"].mean()

def compute_control_consistency(df: pd.DataFrame) -> float:
    df["expected_control"] = df["tool_name"].map(TOOL_EXPECTED_CONTROL)
    valid = df.dropna(subset=["expected_control"])
    return (valid["control_type"] == valid["expected_control"]).mean()

def compute_coverage_score(df: pd.DataFrame) -> float:
    EXPECTED_TOOLS = {
        "old_money":         {"Brightness","Color Filter","Sepia","Sharpen"},
        "cinematic":         {"Brightness","Color Filter","Sharpen","Noise"},
        "pinterest":         {"Brightness","Color Filter","Blur"},
        "moody":             {"Brightness","Color Filter","Sharpen"},
        "dreamy":            {"Fade","Brightness","Color Filter","Noise"},
        "film":              {"Noise","Color Filter","Fade"},
        "vibrant":           {"Color Filter","Brightness"},
        "dark_underexposed": {"Brightness"},
        "sharp":             {"Sharpen"},
        "black_and_white":   {"Grayscale"},
        "vintage":           {"Sepia"},
        "pixel":             {"Pixelate"},
        "invert":            {"Invert"},
        "blur":              {"Blur"},
    }

    grouped = df.groupby(["category", "prompt_clean"])["tool_name"].apply(set).reset_index()
    scores = []
    for _, row in grouped.iterrows():
        expected = EXPECTED_TOOLS.get(row["category"], set())
        if not expected:
            continue
        overlap = len(row["tool_name"] & expected)
        scores.append(overlap / len(expected))
    return np.mean(scores)

def compute_confidence_stats(df: pd.DataFrame) -> dict:
    pct = df["tool_percent"]
    return {
        "mean":   round(pct.mean(), 2),
        "median": round(pct.median(), 2),
        "std":    round(pct.std(), 2),
        "min":    round(pct.min(), 2),
        "max":    round(pct.max(), 2),
    }

def per_category_tool_accuracy(df: pd.DataFrame) -> pd.DataFrame:
    results = []
    for cat, primary in CATEGORY_PRIMARY_TOOL.items():
        cat_df = df[df["category"] == cat]
        if cat_df.empty:
            continue
        grouped = cat_df.groupby("prompt_clean")["tool_name"].apply(list)
        hit_rate = grouped.apply(lambda tools: primary in tools).mean()
        avg_conf = cat_df[cat_df["tool_name"] == primary]["tool_percent"].mean()
        results.append({
            "category":        cat,
            "primary_tool":    primary,
            "hit_rate":        round(hit_rate, 3),
            "avg_confidence":  round(avg_conf, 1) if not np.isnan(avg_conf) else 0.0,
            "num_prompts":     grouped.shape[0],
        })
    return pd.DataFrame(results).sort_values("hit_rate", ascending=False)

def main():
    print("=== Prompt Edit — Evaluation Pipeline ===\n")

    df = pd.read_csv(CLEAN_PATH)
    print(f"Loaded clean dataset: {df.shape[0]} rows, {df['prompt_clean'].nunique()} unique prompts\n")

    hit_rate    = compute_tool_hit_rate(df)
    ctrl_cons   = compute_control_consistency(df)
    coverage    = compute_coverage_score(df)
    conf_stats  = compute_confidence_stats(df)

    print("─── Core Metrics ───────────────────────────────────")
    print(f"  Tool Hit Rate (primary tool recommended):  {hit_rate*100:.1f}%")
    print(f"  Control Type Consistency:                  {ctrl_cons*100:.1f}%")
    print(f"  Coverage Score (avg expected tools found): {coverage*100:.1f}%")
    print(f"\n  Confidence (percent) Distribution:")
    for k, v in conf_stats.items():
        print(f"    {k:8s}: {v}")

    print("\n─── Per-Category Accuracy ──────────────────────────")
    cat_df = per_category_tool_accuracy(df)
    print(cat_df.to_string(index=False))

    print("\n─── Tool Recommendation Frequency ──────────────────")
    tool_freq = df["tool_name"].value_counts()
    total = tool_freq.sum()
    for tool, count in tool_freq.items():
        print(f"  {tool:<16} {count:>4}  ({count/total*100:.1f}%)")

    print("\n─── Category Distribution ───────────────────────────")
    cat_counts = df["category"].value_counts()
    for cat, count in cat_counts.items():
        print(f"  {cat:<22} {count:>4} rows")

    print("\n[✓] Evaluation complete.")

if __name__ == "__main__":
    main()