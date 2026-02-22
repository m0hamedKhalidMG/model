# main.py
import os
import time
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI(title="MindGarden Emotion API")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------- Lazy Loading (مهم عشان Render ميكراش) --------
classifier = None

def load_model():
    global classifier
    if classifier is None:
        print("Loading emotion model...")
        classifier = pipeline(
            "text-classification",
            model="bhadresh-savani/distilbert-base-uncased-emotion",
            return_all_scores=True
        )
    return classifier


EMOTION_MAPPING = {
    "anger": "Stress",
    "fear": "Anxiety",
    "sadness": "Sadness",
    "joy": "Positivity",
    "love": "Positivity",
    "surprise": "Motivation"
}

class TextInput(BaseModel):
    text: str

class EmotionResponse(BaseModel):
    emotion: str
    confidence: float
    processing_time: float


@app.get("/")
def root():
    return {"message": "MindGarden API Running"}


@app.post("/classify-emotion", response_model=EmotionResponse)
async def classify_emotion(input: TextInput):
    try:
        start_time = time.time()

        model = load_model()
        results = model(input.text)[0]

        top_result = max(results, key=lambda x: x['score'])

        mapped_emotion = EMOTION_MAPPING.get(
            top_result['label'],
            "Calm"
        )

        processing_time = time.time() - start_time

        return EmotionResponse(
            emotion=mapped_emotion,
            confidence=float(top_result['score']),
            processing_time=processing_time
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    return {"status": "healthy"}