from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from ner_news.config import get_model_version, get_max_text_length
from ner_news.recognizer import recognize_entities

app = FastAPI(
    title="Russian News NER API",
    version="1.0.0",
    description="Выделение персон, организаций и географических объектов в русском тексте.",
)

class PredictRequest(BaseModel):
    text: str = Field(min_length=1, examples=["Сергей Лавров встретился с представителями ООН в Москве."])

class Entity(BaseModel):
    start: int
    end: int
    label: str
    text: str

class PredictResponse(BaseModel):
    model_version: str
    entities: list[Entity]

@app.get("/health")
def health():
    return {"status": "ok", "model_ready": True, "model_version": get_model_version()}

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    if not request.text.strip():
        raise HTTPException(status_code=422, detail="Поле text не должно быть пустым")
    if len(request.text) > get_max_text_length():
        raise HTTPException(
            status_code=413,
            detail=f"Длина текста превышает лимит {get_max_text_length()} символов",
        )
    return {
        "model_version": get_model_version(),
        "entities": recognize_entities(request.text),
    }
