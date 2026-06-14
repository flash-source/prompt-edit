import pandas as pd
import numpy as np
import re

RAW_PATH = "mock_dataset.csv"
CLEAN_PATH = "mock_dataset_clean.csv"

VALID_TOOLS = {
    "Brightness", "Color Filter", "Sepia", "Sharpen", "Noise",
    "Blur", "Fade", "Grayscale", "Pixelate", "Invert",
}

VALID_CONTROLS = {"slider", "checkbox"}

def normalize_prompt(text: str) -> str:
    text = str(text).strip().lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text

def validate_percent(val):
    try:
        v = float(val)
        return 0 <= v <= 100
    except (ValueError, TypeError):
        return False

def validate_tool_value(val):
    val = str(val).strip()
    return len(val) > 0

def encode_control_type(df: pd.DataFrame) -> pd.DataFrame:
    df["control_type_encoded"] = df["control_type"].map({"slider": 0, "checkbox": 1})
    return df

def encode_category(df: pd.DataFrame) -> pd.DataFrame:
    categories = df["category"].unique()
    cat_map = {cat: i for i, cat in enumerate(sorted(categories))}
    df["category_encoded"] = df["category"].map(cat_map)
    return df

def main():
    print("=== Data Cleaning Pipeline ===\n")

    df = pd.read_csv(RAW_PATH)
    print(f"[1] Raw shape: {df.shape}")

    df["prompt_clean"] = df["prompt"].apply(normalize_prompt)
    print(f"[2] Prompts normalised")

    before = len(df)
    df = df.drop_duplicates(subset=["prompt_clean", "tool_name"])
    after = len(df)
    print(f"[3] Duplicates removed: {before - after} rows dropped → {after} remaining")

    invalid_tools = df[~df["tool_name"].isin(VALID_TOOLS)]
    if not invalid_tools.empty:
        print(f"[4] WARNING: {len(invalid_tools)} rows with unknown tool names")
        print(invalid_tools["tool_name"].value_counts())
    else:
        print(f"[4] All tool names valid ✓")

    invalid_pct = df[~df["tool_percent"].apply(validate_percent)]
    if not invalid_pct.empty:
        print(f"[5] WARNING: {len(invalid_pct)} rows with invalid percent values")
    else:
        print(f"[5] All percent values in [0, 100] ✓")

    invalid_ctrl = df[~df["control_type"].isin(VALID_CONTROLS)]
    if not invalid_ctrl.empty:
        print(f"[6] WARNING: {len(invalid_ctrl)} rows with invalid control types")
    else:
        print(f"[6] All control types valid ✓")

    null_counts = df.isnull().sum()
    print(f"[7] Null counts:\n{null_counts[null_counts > 0] if null_counts.any() else '    None ✓'}")
    df = df.dropna()

    df = encode_control_type(df)
    df = encode_category(df)
    print(f"[8] Categorical fields encoded")

    df["prompt_word_count"] = df["prompt_clean"].apply(lambda x: len(x.split()))
    df["tool_percent_normalized"] = df["tool_percent"] / 100.0
    print(f"[9] Derived features added: prompt_word_count, tool_percent_normalized")

    print(f"\n=== Summary Stats ===")
    print(f"Final shape:          {df.shape}")
    print(f"Unique prompts:       {df['prompt_clean'].nunique()}")
    print(f"Unique categories:    {df['category'].nunique()}")
    print(f"Tool distribution:\n{df['tool_name'].value_counts().to_string()}")
    print(f"\nPercent stats:\n{df['tool_percent'].describe().round(2).to_string()}")
    print(f"\nControl type split:\n{df['control_type'].value_counts().to_string()}")

    df.to_csv(CLEAN_PATH, index=False)
    print(f"\n[✓] Clean dataset saved → {CLEAN_PATH}")

if __name__ == "__main__":
    main()