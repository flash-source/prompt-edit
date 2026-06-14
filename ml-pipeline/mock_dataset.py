import pandas as pd
import json
import random

random.seed(42)

# All tool suggestions mapped from buildPlan.ts
SCENARIOS = [
    {
        "category": "old_money",
        "keywords": ["old money", "luxury", "classy", "timeless", "vogue", "editorial"],
        "tools": [
            {"name": "Brightness", "value": "-6", "percent": 45, "control": "slider"},
            {"name": "Color Filter", "value": "Warm 15", "percent": 55, "control": "slider"},
            {"name": "Sepia", "value": "Off", "percent": 100, "control": "checkbox"},
            {"name": "Sharpen", "value": "Off", "percent": 100, "control": "checkbox"},
        ],
    },
    {
        "category": "cinematic",
        "keywords": ["cinematic", "movie", "film look", "teal and orange", "golden hour"],
        "tools": [
            {"name": "Brightness", "value": "+8", "percent": 50, "control": "slider"},
            {"name": "Color Filter", "value": "Warm 22", "percent": 70, "control": "slider"},
            {"name": "Sharpen", "value": "Off", "percent": 100, "control": "checkbox"},
            {"name": "Noise", "value": "+1", "percent": 40, "control": "slider"},
        ],
    },
    {
        "category": "pinterest",
        "keywords": ["pinterest", "aesthetic", "pinteresty", "soft vibe", "cozy"],
        "tools": [
            {"name": "Brightness", "value": "+6", "percent": 65, "control": "slider"},
            {"name": "Color Filter", "value": "Warm 18", "percent": 60, "control": "slider"},
            {"name": "Blur", "value": "Off", "percent": 100, "control": "checkbox"},
        ],
    },
    {
        "category": "moody",
        "keywords": ["moody", "dark vibe", "dramatic shadows", "low key"],
        "tools": [
            {"name": "Brightness", "value": "-10", "percent": 60, "control": "slider"},
            {"name": "Color Filter", "value": "Cool 18", "percent": 55, "control": "slider"},
            {"name": "Sharpen", "value": "Off", "percent": 100, "control": "checkbox"},
        ],
    },
    {
        "category": "dreamy",
        "keywords": ["dreamy", "soft", "hazy", "ethereal", "floaty", "glow"],
        "tools": [
            {"name": "Fade", "value": "+12", "percent": 60, "control": "slider"},
            {"name": "Brightness", "value": "+7", "percent": 55, "control": "slider"},
            {"name": "Color Filter", "value": "Warm 10", "percent": 45, "control": "slider"},
            {"name": "Noise", "value": "+1", "percent": 20, "control": "slider"},
        ],
    },
    {
        "category": "film",
        "keywords": ["film", "grainy", "analog", "retro"],
        "tools": [
            {"name": "Noise", "value": "+2", "percent": 70, "control": "slider"},
            {"name": "Color Filter", "value": "Warm 20", "percent": 60, "control": "slider"},
            {"name": "Fade", "value": "+8", "percent": 50, "control": "slider"},
        ],
    },
    {
        "category": "vibrant",
        "keywords": ["vibrant", "vivid", "pop", "colorful", "saturated"],
        "tools": [
            {"name": "Color Filter", "value": "Warm 30", "percent": 65, "control": "slider"},
            {"name": "Brightness", "value": "+7", "percent": 55, "control": "slider"},
        ],
    },
    {
        "category": "dark_underexposed",
        "keywords": ["dark", "dim", "underexposed", "brighten", "lighten"],
        "tools": [
            {"name": "Brightness", "value": "+18", "percent": 70, "control": "slider"},
        ],
    },
    {
        "category": "sharp",
        "keywords": ["sharp", "clarity", "detail"],
        "tools": [
            {"name": "Sharpen", "value": "Off", "percent": 100, "control": "checkbox"},
        ],
    },
    {
        "category": "black_and_white",
        "keywords": ["black and white", "bw", "monochrome", "grayscale"],
        "tools": [
            {"name": "Grayscale", "value": "Off", "percent": 100, "control": "checkbox"},
        ],
    },
    {
        "category": "vintage",
        "keywords": ["vintage", "sepia"],
        "tools": [
            {"name": "Sepia", "value": "Off", "percent": 100, "control": "checkbox"},
        ],
    },
    {
        "category": "pixel",
        "keywords": ["pixel", "pixelate", "mosaic"],
        "tools": [
            {"name": "Pixelate", "value": "12", "percent": 60, "control": "slider"},
        ],
    },
    {
        "category": "invert",
        "keywords": ["invert", "negative"],
        "tools": [
            {"name": "Invert", "value": "Off", "percent": 100, "control": "checkbox"},
        ],
    },
    {
        "category": "blur",
        "keywords": ["blur", "out of focus", "misty"],
        "tools": [
            {"name": "Blur", "value": "Off", "percent": 100, "control": "checkbox"},
        ],
    },
]

PROMPT_TEMPLATES = [
    "make it look {kw}",
    "I want a {kw} feel",
    "edit this photo to be more {kw}",
    "give this a {kw} vibe",
    "can you make this {kw}",
    "this should look {kw}",
    "apply a {kw} style to this",
    "transform this into a {kw} photo",
    "I love {kw} photos, edit accordingly",
    "go for a {kw} aesthetic",
    "photo should feel {kw}",
    "i want {kw} editing on this",
    "make this image feel {kw}",
    "edit for a {kw} look",
    "trying to achieve {kw} look",
]

records = []

for scenario in SCENARIOS:
    category = scenario["category"]
    tools = scenario["tools"]
    tool_names = [t["name"] for t in tools]
    num_tools = len(tools)

    for kw in scenario["keywords"]:
        for template in PROMPT_TEMPLATES:
            prompt = template.format(kw=kw)
            for tool in tools:
                records.append({
                    "prompt": prompt,
                    "category": category,
                    "keyword_matched": kw,
                    "tool_name": tool["name"],
                    "tool_value": tool["value"],
                    "tool_percent": tool["percent"],
                    "control_type": tool["control"],
                    "num_tools_recommended": num_tools,
                    "all_tools_recommended": json.dumps(tool_names),
                })

df = pd.DataFrame(records)
df.to_csv("mock_dataset.csv", index=False)

print(f"Dataset shape: {df.shape}")
print(f"Total prompts (unique): {df['prompt'].nunique()}")
print(f"Categories: {df['category'].nunique()}")
print(f"Tools seen: {df['tool_name'].unique()}")
print(df.head(5).to_string())