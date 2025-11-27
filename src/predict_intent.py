import os
import argparse
import json
from pathlib import Path
from typing import List, Dict, Any
import subprocess

import numpy as np
import joblib
from sentence_transformers import SentenceTransformer

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models" / "intent_classifier_logreg"
ARTIFACT_PATH = MODEL_DIR / "model.joblib"
INTENT_RESPONSE_MAP = PROJECT_ROOT / "data" / "processed" / "intent_response_map.json"

# Config
TOP_K = 3
CONF_THRESHOLD = 0.25
FALLBACK_INTENT = "__unknown__"
FALLBACK_RESPONSE = "Sorry, I didn’t understand that. Could you rephrase?"

# Crisis override keywords
CRISIS_KEYWORDS = [
    "i want to die", "want to die", "kill myself", "end my life",
    "don’t want to live", "dont want to live", "can't go on", "cant go on",
    "give up", "life is pointless", "suicide"
]

# 🔹 Ollama LLM integration with Windows-safe UTF-8 decoding
def generate_llm_response(prompt: str, model: str = "llama3.1:8b") -> str:
    """
    Generate a response from a local LLM running via Ollama.
    Fully Windows-safe: decodes UTF-8 manually to avoid Unicode errors.
    """
    try:
        result = subprocess.run(
            ["ollama", "run", model, prompt],
            capture_output=True,
            timeout=60
        )
        # Decode safely with UTF-8
        stdout = result.stdout.decode("utf-8", errors="replace")
        return stdout.strip()
    except Exception as e:
        return f"(LLM Error: {e})"


class IntentPredictor:
    def __init__(self, artifact_path: Path = ARTIFACT_PATH, response_map_path: Path = INTENT_RESPONSE_MAP):
        if not artifact_path.exists():
            raise FileNotFoundError(f"Model bundle not found: {artifact_path}")
        bundle = joblib.load(artifact_path)
        self.pipeline = bundle["pipeline"]
        self.label2id = bundle["label2id"]
        self.id2label = bundle["id2label"]
        self.emb_model_name = bundle["emb_model"]
        self.labels_sorted = [self.id2label[i] for i in range(len(self.id2label))]
        self.embedder = SentenceTransformer(self.emb_model_name)

        # Load response map (fallback)
        self.resp_map = {}
        if response_map_path and response_map_path.exists():
            if response_map_path.suffix.lower() == ".json":
                with open(response_map_path, "r", encoding="utf-8") as f:
                    self.resp_map = json.load(f)
            elif response_map_path.suffix.lower() == ".pkl":
                self.resp_map = joblib.load(response_map_path)
        if not self.resp_map:
            self.resp_map = {"__unknown__": FALLBACK_RESPONSE}

    def _embed(self, texts: List[str]) -> np.ndarray:
        texts = [t if isinstance(t, str) else "" for t in texts]
        return self.embedder.encode(texts, batch_size=256, convert_to_numpy=True, normalize_embeddings=True)

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        X = self._embed(texts)
        clf = self.pipeline.named_steps.get("lr", self.pipeline)
        if hasattr(clf, "predict_proba"):
            return self.pipeline.predict_proba(X)
        scores = self.pipeline.decision_function(X)
        if scores.ndim == 1:
            scores = np.stack([-scores, scores], axis=1)
        e = np.exp(scores - scores.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def _crisis_override(self, text: str) -> bool:
        t = (text or "").lower()
        return any(k in t for k in CRISIS_KEYWORDS)

    def predict(self, texts: List[str], top_k: int = TOP_K, threshold: float = CONF_THRESHOLD) -> List[Dict[str, Any]]:
        prob_matrix = self.predict_proba(texts)
        results = []

        for i, probs in enumerate(prob_matrix):
            probs = np.asarray(probs).reshape(-1)
            num_classes = probs.shape[0]
            k = max(1, min(int(top_k), num_classes))
            order = np.argsort(-probs)[:k]
            intents = [self.labels_sorted[j] for j in order]
            scores = [float(probs[j]) for j in order]

            top_intent = intents[0]
            top_score = scores[0]

            # Crisis override
            if self._crisis_override(texts[i]):
                top_intent = "crisis_help"
                top_score = 1.0
            elif top_score < threshold:
                top_intent = FALLBACK_INTENT
                top_score = 0.0

            # 🔹 Generate LLM response
            prompt = (
                f"You are a kind and empathetic mental health support assistant.\n"
                f"User message: {texts[i]}\n"
                f"Detected intent: {top_intent}\n"
                f"Generate a brief, compassionate, and supportive reply in a natural tone."
            )
            response = generate_llm_response(prompt)

            results.append({
                "text": texts[i],
                "intent": top_intent,
                "score": float(top_score),
                "top_intents": intents,
                "top_scores": scores,
                "response": response,
            })
        return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", type=str, default=str(MODEL_DIR))
    ap.add_argument("--text", type=str, default=None)
    ap.add_argument("--file", type=str, default=None)
    ap.add_argument("--top_k", type=int, default=TOP_K)
    ap.add_argument("--threshold", type=float, default=CONF_THRESHOLD)
    ap.add_argument("--server", action="store_true")
    ap.add_argument("--host", type=str, default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    artifact_path = Path(args.model_dir) / "model.joblib"
    predictor = IntentPredictor(artifact_path)

    if args.server:
        try:
            from fastapi import FastAPI
            from pydantic import BaseModel
            import uvicorn
        except ImportError:
            raise ImportError("FastAPI server requires: pip install fastapi uvicorn")

        app = FastAPI(title="Intent Predictor (LogReg + ST embeddings + LLM replies)")

        class Item(BaseModel):
            text: str
            top_k: int = TOP_K
            threshold: float = CONF_THRESHOLD

        @app.post("/predict")
        def predict_endpoint(item: Item):
            return predictor.predict([item.text], top_k=item.top_k, threshold=item.threshold)

        uvicorn.run(app, host=args.host, port=args.port)
        return

    # Non-server mode (interactive or CLI)
    texts = []
    if args.text:
        texts.append(args.text)
    if args.file:
        p = Path(args.file)
        if not p.exists():
            raise FileNotFoundError(f"File not found: {p}")
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    texts.append(line)

    if texts:
        results = predictor.predict(texts, top_k=args.top_k, threshold=args.threshold)
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return

    print("Mental Health Chatbot (LLM integrated) — type 'exit' to quit\n")
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Goodbye! Take care 💙")
            break

        if user_input.lower() in {"quit", "exit", "bye"}:
            print("Bot: Goodbye! Take care 💙")
            break

        res_list = predictor.predict([user_input], top_k=args.top_k, threshold=args.threshold)
        res = res_list[0]
        print(f"(intent: {res['intent']}, score: {res['score']:.3f})")
        print(f"Bot: {res['response']}\n")


if __name__ == "__main__":
    main()
