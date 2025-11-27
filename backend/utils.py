from __future__ import annotations
import os
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Tuple

import joblib
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

# ---------- Paths ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
ARTIFACT_PATH = MODEL_DIR / "model.joblib"

# ---------- Session Store ----------
SESSIONS: Dict[str, Dict[str, Any]] = {}
MAX_HISTORY = 6


def get_session(session_id: str) -> Dict[str, Any]:
    if session_id not in SESSIONS:
        SESSIONS[session_id] = {
            "history": deque(maxlen=MAX_HISTORY),
            "last_intent": None,
            "created_at": time.time(),
            "flags": {},
        }
    return SESSIONS[session_id]


# ---------- Sentiment ----------
POS_WORDS = {
    "glad", "happy", "relieved", "hopeful", "proud", "grateful",
    "thanks", "thank you", "better", "improved", "calm"
}
NEG_WORDS = {
    "sad", "down", "depressed", "anxious", "anxiety", "panic",
    "stressed", "stress", "tired", "exhausted", "lonely", "hopeless",
    "worthless", "angry", "cry", "crying", "hurt", "hurting",
    "bad", "worse", "fail", "failing", "suicide", "die",
    "kill myself", "end my life"
}


def analyze_sentiment(text: str) -> str:
    t = (text or "").lower()
    pos = sum(1 for w in POS_WORDS if w in t)
    neg = sum(1 for w in NEG_WORDS if w in t)
    if neg > pos:
        return "negative"
    if pos > neg:
        return "positive"
    return "neutral"


# ---------- Intent Classifier ----------
CRISIS_KEYWORDS = [
    "i want to die", "want to die", "kill myself", "end my life",
    "don’t want to live", "dont want to live", "can't go on",
    "cant go on", "give up", "life is pointless", "suicide"
]


class IntentPredictor:
    def __init__(self, artifact_path: Path = ARTIFACT_PATH):
        if not artifact_path.exists():
            raise FileNotFoundError(f"Classifier not found at {artifact_path}")
        bundle = joblib.load(artifact_path)
        self.pipeline = bundle["pipeline"]
        self.label2id = bundle["label2id"]
        self.id2label = bundle["id2label"]
        emb_name = bundle.get("emb_model", "paraphrase-MiniLM-L6-v2")
        self.embedder = SentenceTransformer(emb_name)
        self.labels_sorted = [self.id2label[i] for i in range(len(self.id2label))]

    def _embed(self, texts: List[str]) -> np.ndarray:
        texts = [t if isinstance(t, str) else "" for t in texts]
        return self.embedder.encode(
            texts, batch_size=256, convert_to_numpy=True, normalize_embeddings=True
        )

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        X = self._embed(texts)
        clf = self.pipeline
        if hasattr(clf, "predict_proba"):
            return clf.predict_proba(X)
        scores = clf.decision_function(X)
        if scores.ndim == 1:
            scores = np.stack([-scores, scores], axis=1)
        e = np.exp(scores - scores.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, texts: List[str], top_k: int = 3, threshold: float = 0.25) -> List[Dict[str, Any]]:
        prob_matrix = self.predict_proba(texts)
        results: List[Dict[str, Any]] = []
        for i, probs in enumerate(prob_matrix):
            probs = np.asarray(probs).reshape(-1)
            order = np.argsort(-probs)[: int(top_k)]
            intents = [self.labels_sorted[j] for j in order]
            scores = [float(probs[j]) for j in order]
            top_intent, top_score = intents[0], scores[0]

            text_i = (texts[i] or "").lower()
            if any(kw in text_i for kw in CRISIS_KEYWORDS):
                top_intent = "crisis_help"
                top_score = 1.0
            elif top_score < threshold:
                top_intent = "__unknown__"

            results.append({
                "text": texts[i],
                "intent": top_intent,
                "score": top_score,
                "top_intents": intents,
                "top_scores": scores,
            })
        return results


# ---------- Local LLM ----------
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

SYSTEM_PROMPT = (
    "You are a brief, empathetic mental health support assistant for college students. "
    "Always respond warmly in 2–4 short sentences. "
    "Encourage coping (breathing, grounding, small steps) and human connection. "
    "Avoid diagnosis or medical claims. "
    "If user expresses self-harm or crisis, tell them to contact emergency services immediately."
)


def _build_messages(history: Deque[Dict[str, Any]] | None, user_text: str) -> List[Dict[str, str]]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        for turn in list(history)[-MAX_HISTORY:]:
            msgs.append({"role": turn["role"], "content": turn["text"]})
    msgs.append({"role": "user", "content": user_text})
    return msgs


def llm_reply_local(session: Dict[str, Any], user_text: str) -> str:
    msgs = _build_messages(session.get("history"), user_text)
    try:
        r = requests.post(
            OLLAMA_URL,
            json={"model": OLLAMA_MODEL, "messages": msgs, "options": {"temperature": 0.6, "num_predict": 220}},
            timeout=60,
        )
        r.raise_for_status()
        data = r.json()
        if isinstance(data, dict) and "message" in data and "content" in data["message"]:
            return data["message"]["content"].strip()
        if isinstance(data, list):
            return "".join([chunk.get("message", {}).get("content", "") for chunk in data]).strip()
    except Exception:
        return "I'm here with you. Can you share a little more about what’s on your mind?"
    return "I'm here with you. Can you share a little more about what’s on your mind?"


# ---------- Templates ----------
TEMPLATES = {
    "greeting": "Hello! How can I support you today?",
    "gratitude": "I'm glad I could help. Do you want me to share more ideas?",
    "anxiety": "I hear how overwhelming this feels. Inhale for 4s, hold 4s, exhale 6s. Want more ideas?",
    "sadness": "I'm really sorry you're feeling low. Talking can help—want to share what's on your mind?",
    "stress_academic": "School can be a lot. Let's break it down. What’s one small step you can take?",
    "resource_request": "I can share resources. Would you like articles, coping guides, or quick exercises?",
    "peer_support": "Sometimes sharing with peers helps. Want me to suggest safe spaces or group options?",
    "counselor_booking": "It may help to talk to a counselor. Would you like info about booking?",
    "crisis_help": "If you are in immediate danger or considering harming yourself, please call local emergency services (e.g., 988 in the US, 9152987821 in India). You are not alone.",
    "__unknown__": "I want to understand better—could you share a little more?",
}

SUGGESTIONS = {
    "anxiety": ["teach me grounding exercise", "share breathing techniques", "talk to a peer"],
    "sadness": ["I want to talk more", "share coping resources", "connect to a counselor"],
    "stress_academic": ["make a small plan", "study techniques", "talk to a peer mentor"],
    "resource_request": ["articles about anxiety", "reports on mental health", "grounding techniques"],
    "peer_support": ["connect me to a peer", "how to talk to classmates", "group support options"],
    "counselor_booking": ["how do I book", "what to expect in counseling", "resources instead"],
    "greeting": ["I feel stressed", "I need resources", "I want to talk to someone"],
    "gratitude": ["you're welcome", "happy to support", "would you like more resources?"],
    "crisis_help": ["contact emergency services", "share crisis resources"],
    "__unknown__": ["study stress help", "share coping resources", "talk to a peer"],
}


def select_reply(intent: str, score: float, user_text: str, session: Dict[str, Any]) -> Tuple[str, List[str]]:
    if intent == "crisis_help":
        return TEMPLATES["crisis_help"], SUGGESTIONS["crisis_help"]

    base = TEMPLATES.get(intent, TEMPLATES["__unknown__"])
    llm_text = llm_reply_local(session, f"User said: {user_text}\n\nRespond warmly, inspired by: {base}")
    if not llm_text:
        llm_text = base
    return llm_text, SUGGESTIONS.get(intent, SUGGESTIONS["__unknown__"])
