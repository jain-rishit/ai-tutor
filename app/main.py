"""Local FastAPI application. Run with python -m uvicorn app.main:app."""

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from . import config as C
from . import images, llm, rag, store

app = FastAPI(title="Folio · AI Tutor")
app.mount("/static", StaticFiles(directory=C.STATIC), name="static")


@app.exception_handler(llm.ModelError)
def model_error(request, exc):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(C.STATIC / "index.html")


@app.get("/sample.pdf", include_in_schema=False)
def sample():
    return FileResponse(C.SAMPLE, media_type="application/pdf")


@app.post("/upload")
def upload(file: UploadFile):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Choose a .pdf file.")
    limit = C.MAX_PDF_MB * 1024 * 1024
    raw = file.file.read(limit + 1)
    if len(raw) > limit:
        raise HTTPException(413, f"Choose a PDF up to {C.MAX_PDF_MB} MB.")
    if not raw.startswith(b"%PDF-"):
        raise HTTPException(400, "File is not a real PDF.")
    try:
        topic, info = rag.prepare(raw)
    except (ValueError, RuntimeError) as exc:
        if isinstance(exc, llm.ModelError):
            raise
        raise HTTPException(422, str(exc)) from exc
    return {"topicId": store.save(topic), **info, "hasDiagrams": topic.sound}


def get_topic(topic_id: str):
    try:
        return store.load(topic_id)
    except ValueError as exc:
        raise HTTPException(400, "Invalid topicId.") from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, "Unknown topicId. Upload a chapter first.") from exc


class ChatIn(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    topicId: str
    question: str = Field(min_length=2, max_length=500)


@app.post("/chat")
def chat(body: ChatIn):
    return rag.answer(body.question, get_topic(body.topicId))


@app.get("/images/{topicId}")
def list_images(topicId: str):
    return images.ITEMS if get_topic(topicId).sound else []
