"""MockMate Phase 3 — real resume parsing + AI interview (Priya).

Run:  uvicorn backend.main:app --host 127.0.0.1 --port 8000
(or just double-click run_mockmate.bat on Windows)

Real AI needs a Gemini API key in the GEMINI_API_KEY environment variable
(or a .env file next to run_mockmate.bat — see .env.example). Without a key
the interview runs on the built-in demo brain and the UI says so honestly.
"""
import os
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load .env (if present) so GEMINI_API_KEY can live there. Never commit .env.
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(BASE_DIR, ".env"))
except ImportError:
    pass

try:
    from .parser import parse_resume
    from . import interview, tts
except ImportError:  # running inside backend/ directly
    from parser import parse_resume
    import interview
    import tts

app = FastAPI(title="MockMate", version="0.3.0")
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
MAX_SIZE = 10 * 1024 * 1024  # 10 MB


def _ai_status():
    status = interview.ai_status()
    status.update(tts.status())
    return status


@app.get("/api/health")
def health():
    return {"status": "ok", "app": "MockMate", "phase": 3,
            "feature": "real resume parsing + AI interview",
            "ai": _ai_status()}


@app.get("/api/ai/status")
def ai_status():
    return _ai_status()


class TTSRequest(BaseModel):
    text: str
    voice: Optional[str] = None
    speed: str = "normal"
    language: str = "English"


@app.post("/api/tts")
def text_to_speech(req: TTSRequest):
    """Priya's real AI voice (Gemini TTS) as WAV audio.

    503 = no key / provider error; the frontend then falls back to the
    browser's built-in voice, so the interview never goes silent.
    """
    try:
        wav = tts.synthesize(req.text, voice=req.voice, speed=req.speed,
                             language=req.language)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except tts.TTSUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return Response(content=wav, media_type="audio/wav",
                    headers={"Cache-Control": "private, max-age=3600"})


@app.post("/api/resume/parse")
async def parse(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400,
                            detail="Please upload a PDF file (.pdf).")
    data = await file.read()
    if len(data) == 0:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(data) > MAX_SIZE:
        raise HTTPException(status_code=400,
                            detail="File is too large. Maximum size is 10 MB.")
    if not data[:5].startswith(b"%PDF"):
        raise HTTPException(status_code=400,
                            detail="This file is not a valid PDF.")
    try:
        result = parse_resume(data)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        raise HTTPException(status_code=422,
                            detail="Could not read this PDF. It may be corrupted "
                                   "or password protected.")
    result["file_name"] = file.filename
    return result


class StartRequest(BaseModel):
    profile: dict
    role: str = "DevOps Engineer"
    level: str = "Fresher"
    language: str = "English"
    question_count: int = 5


class AnswerRequest(BaseModel):
    # Stateless flow (Vercel-safe): frontend sends back the session "state"
    # it received from start/answer. session_id alone still works locally.
    session_id: Optional[str] = None
    answer: str
    state: Optional[dict] = None


class ReportRequest(BaseModel):
    session_id: Optional[str] = None
    state: Optional[dict] = None


@app.post("/api/interview/start")
def interview_start(req: StartRequest):
    if not req.profile:
        raise HTTPException(status_code=400,
                            detail="Please upload and parse a resume first.")
    return interview.start_session(req.profile, req.role, req.level,
                                   req.language, req.question_count)


@app.post("/api/interview/answer")
def interview_answer(req: AnswerRequest):
    try:
        return interview.answer_session(req.session_id, req.answer,
                                        state=req.state)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/interview/report")
def interview_report_stateless(req: ReportRequest):
    """Stateless report: frontend posts the session state it holds."""
    try:
        return interview.report(req.session_id, state=req.state)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/interview/report/{session_id}")
def interview_report(session_id: str):
    try:
        return interview.report(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/")
def index():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


# On Vercel the frontend is served as a static file and may not be inside
# the function bundle — only mount when the folder actually exists.
if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
