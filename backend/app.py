from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional, List

from backend.utils import IntentPredictor, analyze_sentiment, select_reply, get_session

# Initialize FastAPI
app = FastAPI(title="Chatbot API", version="0.1.0")

# Load predictor
try:
    predictor = IntentPredictor()
    print("[init] IntentPredictor loaded successfully")
except Exception as e:
    predictor = None
    print("[WARN] Could not load IntentPredictor:", e)


# ---------- Schemas ----------
class ChatRequest(BaseModel):
    session_id: str
    text: str
    top_k: Optional[int] = 3
    threshold: Optional[float] = 0.25


class ChatResponse(BaseModel):
    session_id: str
    intent: str
    score: float
    sentiment: str
    reply: str
    suggestions: List[str]


# ---------- Routes ----------
@app.get("/")
def root():
    return {"message": "Chatbot API is running"}


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest):
    if predictor is None:
        return {"error": "IntentPredictor not initialized"}

    session = get_session(req.session_id)
    result = predictor.predict([req.text], top_k=req.top_k, threshold=req.threshold)[0]

    sentiment = analyze_sentiment(req.text)
    reply, suggestions = select_reply(result["intent"], result["score"], req.text, session)

    session["history"].append({"role": "user", "text": req.text})
    session["history"].append({"role": "assistant", "text": reply})

    return ChatResponse(
        session_id=req.session_id,
        intent=result["intent"],
        score=result["score"],
        sentiment=sentiment,
        reply=reply,
        suggestions=suggestions,
    )