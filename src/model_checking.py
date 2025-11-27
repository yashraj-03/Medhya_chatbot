import pandas as pd
import joblib
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from pathlib import Path
import numpy as np

# --------------------
# File paths
# --------------------
VAL_FILE = Path("data/processed/augmented_val_with_responses.csv")   # validation dataset
MODEL_FILE = Path("models/intent_classifier_logreg/model.joblib")
RESULTS_FILE = Path("data/processed/test_results.csv")

def main():
    # --------------------
    # Load validation data
    # --------------------
    print("📂 Loading validation dataset...")
    df = pd.read_csv(VAL_FILE)
    print(f"✅ Loaded {len(df)} samples.")

    # --------------------
    # Load trained bundle
    # --------------------
    print("📦 Loading trained model bundle...")
    bundle = joblib.load(MODEL_FILE)
    clf = bundle["pipeline"]
    i2l = bundle["id2label"]
    emb_model_name = bundle["emb_model"]

    # --------------------
    # Load SentenceTransformer
    # --------------------
    print(f"🔗 Loading SentenceTransformer: {emb_model_name}")
    embedder = SentenceTransformer(emb_model_name)

    # --------------------
    # Encode inputs
    # --------------------
    print("🔍 Encoding user inputs...")
    X_val = embedder.encode(
        df["user_input"].tolist(),
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    y_true = df["intent"].tolist()

    # --------------------
    # Predict
    # --------------------
    print("🤖 Running predictions...")
    y_pred_ids = clf.predict(X_val)
    y_pred = [i2l[i] for i in y_pred_ids]

    # --------------------
    # Evaluation
    # --------------------
    acc = accuracy_score(y_true, y_pred)
    print(f"\n✅ Overall Accuracy: {acc:.4f}\n")

    print("📊 Classification Report:\n")
    print(classification_report(y_true, y_pred, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=list(i2l.values()))
    print("🌀 Confusion Matrix:")
    print(cm)

    # --------------------
    # Per-intent accuracy
    # --------------------
    print("\n📌 Per-intent accuracy breakdown:")
    unique_labels = sorted(set(y_true))
    for label in unique_labels:
        mask = np.array(y_true) == label
        correct = sum((np.array(y_pred) == label) & mask)
        total = mask.sum()
        acc_label = correct / total if total > 0 else 0.0
        print(f"  {label:<20}: {acc_label:.4f}  ({correct}/{total})")

    # --------------------
    # Save results
    # --------------------
    df["predicted_intent"] = y_pred
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_FILE, index=False)

    print(f"\n💾 Saved detailed results to {RESULTS_FILE}")

if __name__ == "__main__":
    main()
