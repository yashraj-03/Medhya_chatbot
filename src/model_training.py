import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.utils.class_weight import compute_class_weight
from sentence_transformers import SentenceTransformer
import joblib

# Defaults
EMB_MODEL = "paraphrase-MiniLM-L6-v2"
SEED = 42

def load_csv(train_csv: Path, val_csv: Path):
    tr = pd.read_csv(train_csv).dropna(subset=["user_input","intent"]).reset_index(drop=True)
    va = pd.read_csv(val_csv).dropna(subset=["user_input","intent"]).reset_index(drop=True)
    tr["intent"] = tr["intent"].astype(str)
    va["intent"] = va["intent"].astype(str)
    return tr, va

def build_label_maps(train_df: pd.DataFrame, val_df: pd.DataFrame):
    labels = sorted(pd.unique(pd.concat([train_df["intent"], val_df["intent"]], ignore_index=True)))
    l2i = {l:i for i,l in enumerate(labels)}
    i2l = {i:l for l,i in l2i.items()}
    return l2i, i2l

def embed_texts(model, texts, batch_size=256):
    return model.encode(list(texts), batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", type=str, required=True, help="Path to clean_train.csv")
    ap.add_argument("--val_csv", type=str, required=True, help="Path to clean_val.csv")
    ap.add_argument("--emb_model", type=str, default=EMB_MODEL)
    ap.add_argument("--output_dir", type=str, default="models/intent_classifier_logreg")
    ap.add_argument("--C", type=float, default=2.0)
    ap.add_argument("--max_iter", type=int, default=2000)
    args = ap.parse_args()

    train_csv = Path(args.train_csv)
    val_csv = Path(args.val_csv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[logreg] loading data")
    tr, va = load_csv(train_csv, val_csv)
    l2i, i2l = build_label_maps(tr, va)
    y_tr = tr["intent"].map(l2i).values
    y_va = va["intent"].map(l2i).values

    print("[logreg] embedding with:", args.emb_model)
    st = SentenceTransformer(args.emb_model)
    X_tr = embed_texts(st, tr["user_input"])
    X_va = embed_texts(st, va["user_input"])

    classes = np.unique(y_tr)
    class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_tr)
    class_weight_dict = {int(c): float(w) for c, w in zip(classes, class_weights)}
    print("[logreg] class_weight:", class_weight_dict)

    clf = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("lr", LogisticRegression(
            C=args.C,
            max_iter=args.max_iter,
            class_weight=class_weight_dict,
            n_jobs=-1,
            solver="lbfgs",
            random_state=SEED
        ))
    ])

    print("[logreg] training...")
    clf.fit(X_tr, y_tr)

    print("[logreg] evaluating...")
    y_pred = clf.predict(X_va)
    metrics = {
        "accuracy": float(accuracy_score(y_va, y_pred)),
        "macro_f1": float(f1_score(y_va, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_va, y_pred, average="micro", zero_division=0)),
    }
    print(json.dumps(metrics, indent=2))

    # Safe present-class report
    present_labels = sorted(np.unique(y_va).tolist())
    present_names = [i2l[i] for i in present_labels]
    print("\n[report] present classes only:")
    print(classification_report(y_va, y_pred, labels=present_labels, target_names=present_names, zero_division=0))

    # Exhaustive report across all classes (0-support may appear)
    all_labels = list(range(len(i2l)))
    all_names = [i2l[i] for i in all_labels]
    print("\n[report] all classes (0-support may appear):")
    print(classification_report(y_va, y_pred, labels=all_labels, target_names=all_names, zero_division=0))

    # Save bundle
    bundle = {
        "pipeline": clf,
        "label2id": l2i,
        "id2label": i2l,
        "emb_model": args.emb_model
    }
    joblib.dump(bundle, out_dir / "model.joblib")
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("[logreg] saved to", out_dir)

if __name__ == "__main__":
    main()
