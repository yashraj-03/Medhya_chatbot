import os
import re
import unicodedata
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
VAL_SIZE = 0.1

REQUIRED_COLS = ["intent", "user_input", "bot_response"]

# Class balance limits for LR
MAX_PER_CLASS = 1000    # cap very frequent classes
MIN_PER_CLASS = 40      # try to reach at least this many per class with light augmentation

# Common templated scaffolds to trim (reduce overfitting to templates)
TEMPLATE_PATTERNS = [
    r"\bwhenever i think about\b",
    r"\bi feel stuck due to\b",
    r"\bi feel overwhelmed because of\b",
    r"\bmy stress keeps growing because of\b",
    r"\bi don[’']t know how to cope with\b",
    r"\blately, i have been struggling with\b",
    r"\bmy mind keeps focusing on\b",
]

# Map obvious greeting/thanks to single tokens to reduce leakage
NORMALIZATION_MAP = {
    "hi": "hello",
    "hey": "hello",
    "good morning": "hello",
    "good evening": "hello",
    "thank you": "thanks",
    "thank u": "thanks",
    "thx": "thanks",
}

DISTRESS_TOKENS = {"anxious","anxiety","panic","overthinking","can’t breathe","cant breathe","lonely","hopeless","worthless","empty","meaningless","cry","broken"}

def normalize_text(s: str) -> str:
    if pd.isna(s):
        return ""
    s = str(s)
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\u2019", "'").replace("’", "'")
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    # apply simple phrase normalization
    for k, v in NORMALIZATION_MAP.items():
        s = re.sub(rf"\b{re.escape(k)}\b", v, s)
    return s

def remove_templates(s: str) -> str:
    text = s
    for pat in TEMPLATE_PATTERNS:
        text = re.sub(pat, "", text).strip()
    text = re.sub(r"^[\s,.\-:;]+", "", text)
    text = re.sub(r"[\s,.\-:;]+$", "", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text if text else s  # keep original if we over-trimmed to empty

def basic_heuristic_relabel(intent: str, user_text: str) -> str:
    # If labeled as greeting/gratitude but clearly distressful, map to anxiety/sadness
    if intent in {"greeting", "gratitude"}:
        if any(tok in user_text for tok in ["panic","overthinking","anxious","anxiety","tight chest","cant breathe","can’t breathe","mind racing","fear","scared"]):
            return "anxiety"
        if any(tok in user_text for tok in ["lonely","hopeless","worthless","empty","meaningless","cry","broken","no joy"]):
            return "sadness"
    return intent

def dedupe_near_exact(df: pd.DataFrame) -> pd.DataFrame:
    # Remove exact duplicates of (intent, user_input)
    df = df.drop_duplicates(subset=["intent","user_input"], keep="first")
    # Remove duplicates of user_input across different intents by keeping the most frequent label for that text
    counts = df.groupby(["user_input","intent"]).size().reset_index(name="n")
    winner = counts.sort_values(["user_input","n"], ascending=[True, False]).drop_duplicates("user_input")
    keep = pd.merge(df, winner[["user_input","intent"]], on=["user_input","intent"], how="inner")
    return keep

def cap_overrepresented(df: pd.DataFrame, max_per_class: int) -> pd.DataFrame:
    parts = []
    rng = np.random.default_rng(RANDOM_STATE)
    for intent, g in df.groupby("intent"):
        if len(g) > max_per_class:
            parts.append(g.sample(n=max_per_class, random_state=RANDOM_STATE))
        else:
            parts.append(g)
    return pd.concat(parts, ignore_index=True)

def light_augment(text: str) -> str:
    # small synonym/phrase substitutions to diversify without changing meaning
    aug = text
    replacements = [
        (r"\bcan[’']?t breathe\b", "breathing feels hard"),
        (r"\boverthinking\b", "thoughts keep spiraling"),
        (r"\btight chest\b", "chest feels tight"),
        (r"\bdeadlines\b", "due dates"),
        (r"\bexams\b", "tests"),
        (r"\bassignments\b", "coursework"),
        (r"\btherapist\b", "counselor"),
        (r"\bbook(ing)?\b", "schedule"),
        (r"\bhello\b", "hi"),
        (r"\bthanks\b", "thank you"),
    ]
    for pat, rep in replacements:
        aug = re.sub(pat, rep, aug)
    if aug == text:
        # fall back: insert a light intensifier
        aug = re.sub(r"\b(really|very|so)\b", "really", aug)
    return normalize_text(aug)

def ensure_minimum_per_class(df: pd.DataFrame, min_per_class: int) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    parts = [df]
    counts = df["intent"].value_counts()
    need = counts[counts < min_per_class]
    for intent, cnt in need.items():
        g = df[df["intent"] == intent]
        if g.empty:
            continue
        deficit = min_per_class - cnt
        # augment by paraphrasing user_input lightly; keep bot_response same
        aug_rows = []
        pool = g.sample(n=min(deficit, len(g)), replace=len(g) < deficit, random_state=RANDOM_STATE)
        for _, row in pool.iterrows():
            aug_rows.append({
                "intent": row["intent"],
                "user_input": light_augment(row["user_input"]),
                "bot_response": row["bot_response"],
            })
        # If still short, repeat with different sampling
        while len(aug_rows) < deficit:
            row = g.sample(n=1, replace=True, random_state=RANDOM_STATE).iloc
            aug_rows.append({
                "intent": row["intent"],
                "user_input": light_augment(row["user_input"]),
                "bot_response": row["bot_response"],
            })
        parts.append(pd.DataFrame(aug_rows[:deficit]))
    return pd.concat(parts, ignore_index=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", type=str, required=True, help="Path to raw Dataset.csv")
    ap.add_argument("--output_dir", type=str, default="data/processed")
    ap.add_argument("--val_size", type=float, default=VAL_SIZE)
    args = ap.parse_args()

    input_path = Path(args.input_csv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[load] {input_path}")
    df = pd.read_csv(input_path)
    # keep only required columns
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df[REQUIRED_COLS].copy()

    # Normalize
    df["intent"] = df["intent"].apply(normalize_text)
    df["user_input"] = df["user_input"].apply(normalize_text)
    df["bot_response"] = df["bot_response"].apply(lambda x: "" if pd.isna(x) else str(x))

    # Drop empty user_input or intent
    df = df[(df["user_input"].str.len() > 0) & (df["intent"].str.len() > 0)].reset_index(drop=True)

    # Trim recurring templates from user_input
    df["user_input"] = df["user_input"].apply(remove_templates)

    # Heuristic relabel of greeting/gratitude with distress tokens
    df["intent"] = df.apply(lambda r: basic_heuristic_relabel(r["intent"], r["user_input"]), axis=1)

    # Crisis normalization: unify variants to crisis_help
    crisis_patterns = [
        r"\bkill myself\b",
        r"\bend my life\b",
        r"\bdon[’']?t want to live\b",
        r"\bcan[’']?t go on\b",
        r"\bgive up\b",
        r"\blife is pointless\b",
        r"\bsuicide\b",
    ]
    crisis_mask = df["user_input"].str.contains("|".join(crisis_patterns), regex=True)
    df.loc[crisis_mask, "intent"] = "crisis_help"

    # Deduplicate and cap overrepresented classes
    before = len(df)
    df = dedupe_near_exact(df)
    after_dedupe = len(df)
    print(f"[dedupe] before={before} after={after_dedupe}")

    df = cap_overrepresented(df, MAX_PER_CLASS)
    print(f"[cap] rows after cap: {len(df)}")

    # Ensure minimum per class with light augmentation
    df = ensure_minimum_per_class(df, MIN_PER_CLASS)
    print(f"[min] rows after min-per-class: {len(df)}")

    # Final shuffle
    df = df.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)

    # Train/Val split (stratified if possible)
    can_strat = df["intent"].nunique() > 1 and df["intent"].value_counts().min() >= 2
    if can_strat:
        train_df, val_df = train_test_split(
            df, test_size=args.val_size, random_state=RANDOM_STATE, stratify=df["intent"]
        )
    else:
        train_df, val_df = df.copy(), df.iloc[0:0].copy()

    # Save minimal columns
    train_out = out_dir / "clean_train.csv"
    val_out = out_dir / "clean_val.csv"
    df_out = out_dir / "clean_all.csv"

    train_df.to_csv(train_out, index=False)
    val_df.to_csv(val_out, index=False)
    df.to_csv(df_out, index=False)

    # Report
    print(f"[save] train={len(train_df)} -> {train_out}")
    print(f"[save] val={len(val_df)} -> {val_out}")
    print("[counts] per-class (train):")
    print(train_df["intent"].value_counts())

if __name__ == "__main__":
    main()
