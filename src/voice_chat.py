import os
import tempfile
import asyncio
import sounddevice as sd
import soundfile as sf
import tkinter as tk
from playsound import playsound
from faster_whisper import WhisperModel
import edge_tts
import threading
import numpy as np
import requests
from collections import deque
from typing import Any, Dict, Deque, List, Tuple
from sentence_transformers import SentenceTransformer
import joblib

# ---------------------- CONFIG ----------------------
SAMPLE_RATE = 16000
whisper_model = WhisperModel("medium", device="cpu", compute_type="int8")
RECORD_SECONDS = 5
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.1:8b"

# ---------------------- GLOBALS ----------------------
recording: List[np.ndarray] = []
is_recording = False
session_id = "default_user"
MAX_HISTORY = 6

# ---------------------- SESSION STORE ----------------------
SESSIONS: Dict[str, Dict[str, Any]] = {}

def get_session(session_id: str) -> Dict[str, Any]:
    if session_id not in SESSIONS:
        SESSIONS[session_id] = {"history": deque(maxlen=MAX_HISTORY), "flags": {}, "last_intent": None}
    return SESSIONS[session_id]

session = get_session(session_id)

# ---------------------- INTENT/SENTIMENT ----------------------
POS_WORDS = {"glad","happy","relieved","hopeful","proud","grateful","thanks","thank you","better","improved","calm"}
NEG_WORDS = {"sad","down","depressed","anxious","anxiety","panic","stressed","stress","tired","exhausted","lonely","hopeless",
             "worthless","angry","cry","crying","hurt","hurting","bad","worse","fail","failing","suicide","die","kill myself","end my life"}
CRISIS_KEYWORDS = ["i want to die","want to die","kill myself","end my life","don’t want to live","dont want to live",
                   "can't go on","cant go on","give up","life is pointless","suicide"]

def analyze_sentiment(text: str) -> str:
    t = (text or "").lower()
    pos = sum(1 for w in POS_WORDS if w in t)
    neg = sum(1 for w in NEG_WORDS if w in t)
    if neg > pos:
        return "negative"
    if pos > neg:
        return "positive"
    return "neutral"

class IntentPredictor:
    ARTIFACT_PATH = "models/model.joblib"
    def __init__(self):
        bundle = joblib.load(self.ARTIFACT_PATH)
        self.pipeline = bundle["pipeline"]
        self.label2id = bundle["label2id"]
        self.id2label = bundle["id2label"]
        emb_name = bundle.get("emb_model", "paraphrase-MiniLM-L6-v2")
        self.embedder = SentenceTransformer(emb_name)
        self.labels_sorted = [self.id2label[i] for i in range(len(self.id2label))]
    def _embed(self, texts: List[str]):
        return self.embedder.encode([t if isinstance(t,str) else "" for t in texts],
                                    batch_size=256, convert_to_numpy=True, normalize_embeddings=True)
    def predict_proba(self, texts: List[str]):
        X = self._embed(texts)
        clf = self.pipeline
        if hasattr(clf, "predict_proba"):
            return clf.predict_proba(X)
        scores = clf.decision_function(X)
        if scores.ndim == 1:
            scores = np.stack([-scores, scores], axis=1)
        e = np.exp(scores - scores.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)
    def predict(self, texts: List[str], top_k=3, threshold=0.25):
        prob_matrix = self.predict_proba(texts)
        results: List[Dict[str, Any]] = []
        for i, probs in enumerate(prob_matrix):
            probs = np.asarray(probs).reshape(-1)
            order = np.argsort(-probs)[:top_k]
            intents = [self.labels_sorted[j] for j in order]
            scores = [float(probs[j]) for j in order]
            top_intent, top_score = intents[0], scores[0]
            text_i = (texts[i] or "").lower()
            if any(kw in text_i for kw in CRISIS_KEYWORDS):
                top_intent = "crisis_help"
                top_score = 1.0
            elif top_score < threshold:
                top_intent = "__unknown__"
            results.append({"text": texts[i], "intent": top_intent, "score": top_score,
                            "top_intents": intents, "top_scores": scores})
        return results

intent_predictor = IntentPredictor()

TEMPLATES = {
    "greeting": "Hello! How can I support you today?",
    "gratitude": "I'm glad I could help. Do you want me to share more ideas?",
    "anxiety": "I hear how overwhelming this feels. Inhale for 4s, hold 4s, exhale 6s. Want more ideas?",
    "sadness": "I'm really sorry you're feeling low. Talking can help—want to share what's on your mind?",
    "stress_academic": "School can be a lot. Let's break it down. What’s one small step you can take?",
    "resource_request": "I can share resources. Would you like articles, coping guides, or quick exercises?",
    "peer_support": "Sometimes sharing with peers helps. Want me to suggest safe spaces or group options?",
    "counselor_booking": "It may help to talk to a counselor. Would you like info about booking?",
    "crisis_help": "If you are in immediate danger, please contact emergency services immediately.",
    "__unknown__": "I want to understand better—could you share a little more?"
}

SUGGESTIONS = {k: ["Option1","Option2","Option3"] for k in TEMPLATES.keys()}

def _build_messages(history: Deque[Dict[str,str]]|None, user_text:str) -> List[Dict[str,str]]:
    msgs = [{"role":"system","content":"You are a brief, empathetic mental health support assistant."}]
    if history:
        for turn in list(history)[-MAX_HISTORY:]:
            msgs.append({"role":turn["role"],"content":turn["text"]})
    msgs.append({"role":"user","content":user_text})
    return msgs

def llm_reply_local(session: Dict[str, Any], user_text: str) -> str:
    msgs = _build_messages(session.get("history"), user_text)
    try:
        r = requests.post(OLLAMA_URL, json={"model":OLLAMA_MODEL,"messages":msgs,"options":{"temperature":0.6,"num_predict":220}},timeout=60)
        r.raise_for_status()
        data = r.json()
        if isinstance(data, dict) and "message" in data and "content" in data["message"]:
            return data["message"]["content"].strip()
        if isinstance(data,list):
            return "".join([chunk.get("message",{}).get("content","") for chunk in data]).strip()
    except Exception:
        return "I'm here with you. Can you share a little more about what’s on your mind?"
    return "I'm here with you. Can you share a little more about what’s on your mind?"

def select_reply(intent: str, score: float, user_text: str, session: Dict[str, Any]) -> Tuple[str, List[str]]:
    if intent == "crisis_help":
        return TEMPLATES["crisis_help"], SUGGESTIONS["crisis_help"]
    base = TEMPLATES.get(intent, TEMPLATES["__unknown__"])
    llm_text = llm_reply_local(session, f"User said: {user_text}\n\nRespond warmly, inspired by: {base}")
    if not llm_text:
        llm_text = base
    return llm_text, SUGGESTIONS.get(intent, SUGGESTIONS["__unknown__"])

def integrated_response(user_text: str) -> str:
    sentiment = analyze_sentiment(user_text)
    intent_results = intent_predictor.predict([user_text])
    intent = intent_results[0]["intent"]
    score = intent_results[0]["score"]
    reply_text, suggestions = select_reply(intent, score, user_text, session)
    session["history"].append({"role":"user","text":user_text})
    session["history"].append({"role":"assistant","text":reply_text})
    return reply_text

# ---------------------- AUDIO ----------------------
def record_audio_callback(indata, frames, time, status):
    global recording
    if is_recording:
        recording.append(indata.copy())

def start_recording():
    global recording, is_recording, stream
    if is_recording:
        return
    recording = []
    is_recording = True
    stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=record_audio_callback)
    stream.start()
    status_label.config(text="Recording...")

def stop_recording():
    global is_recording, stream
    if not is_recording:
        return
    is_recording = False
    stream.stop()
    stream.close()
    filename = "temp_audio.wav"
    audio_data = np.vstack(recording)
    sf.write(filename, audio_data, SAMPLE_RATE)
    status_label.config(text="Recording stopped")
    process_audio(filename)

def transcribe_audio(file_path):
    segments, _ = whisper_model.transcribe(file_path, task="translate")
    text = " ".join([seg.text for seg in segments])
    return text.strip()

async def speak(text: str):
    voice = "en-IN-NeerjaNeural"
    communicate = edge_tts.Communicate(text, voice)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        filename = tmp.name
    await communicate.save(filename)
    playsound(filename)
    os.remove(filename)

def process_audio(filename):
    transcription = transcribe_audio(filename)
    transcription_label.config(text=f"You said: {transcription}")
    bot_reply = integrated_response(transcription)
    response_label.config(text=f"Bot: {bot_reply}")
    threading.Thread(target=lambda: asyncio.run(speak(bot_reply))).start()
    os.remove(filename)

# ---------------------- GUI ----------------------
app = tk.Tk()
app.title("Medhya Voice Chat")

record_btn = tk.Button(app, text="Start Recording", command=start_recording)
record_btn.pack(pady=5)

stop_btn = tk.Button(app, text="Stop & Send", command=stop_recording)
stop_btn.pack(pady=5)

status_label = tk.Label(app, text="Idle")
status_label.pack()

transcription_label = tk.Label(app, text="")
transcription_label.pack()

response_label = tk.Label(app, text="")
response_label.pack()

app.mainloop()
