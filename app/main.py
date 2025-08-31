import os
import uuid
import shutil
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional
import subprocess
import ffmpeg 

from .summarizer import load_summarizer, summarize_text
from .utils import download_with_ytdlp, safe_filename

WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "cuda")
WHISPER_COMPUTE = os.environ.get("WHISPER_COMPUTE", "float16")
WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL_SIZE", "medium")
WHISPER_CACHE = os.environ.get("WHISPER_CACHE", "/models/whisper")

from faster_whisper import WhisperModel

app = FastAPI(title="Video Summarizer API", version="1.0.0")
_whisper_model = None
_summarizer = None

def get_whisper():
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = WhisperModel(
            WHISPER_MODEL_SIZE,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE,
            download_root=WHISPER_CACHE
        )
    return _whisper_model
def get_summarizer():
    global _summarizer
    if _summarizer is None:
        _summarizer = load_summarizer()
    return _summarizer

class URLIn(BaseModel):
    url: str
    lang: Optional[str] = None
    whisper_model: Optional[str] = None
    summarize: bool = True
    max_summary_words: int = 180
    
@app.get('/')
def root():
    return {"ok": True, "service": "Video Summarizer API", "endpoints": ["/from_url", "/transcribe", "/summarize"]}

@app.post('/from_url')
def from_url(payload: URLIn):
    work_id = str(uuid.uuid4())
    work_dir = f"/outputs/{work_id}"
    os.makedirs(work_dir, exist_ok=True)
    try:
        video_path = os.path.join(work_dir, "video.mp4")
        audio_path = os.path.join(work_dir, "audio.wav")
        download_with_ytdlp(payload.url, video_path)
        (
            ffmpeg
            .input(video_path)
            .output(audio_path, ac=1, ar=16000, f="wav")
            .overwrite_output()
            .run(quiet=True)
        )
        model_name = payload.whisper_model or WHISPER_MODEL_SIZE
        model = get_whisper() if model_name == WHISPER_MODEL_SIZE else WhisperModel(
            model_name,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE,
            download_root=WHISPER_CACHE
        )
        segments, info = model.transcribe(audio_path, beam_size=5, language=payload.lang)
        text = " ".join([seg.text.strip() for seg in segments]).strip()
        result = {
            "ok": True,
            "language": info.language,
            "duration": info.duration,
            "transcript": text,
        }
        if payload.summarize and text:
            summarizer = get_summarizer()
            summary = summarize_text(summarizer, text, max_words=payload.max_summary_words)
            result["summary"] = summary
        return JSONResponse(result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        try:
            shutil.rmtree(work_dir)
        except Exception:
            pass
        
@app.post('/transcribe')
async def transcribe_file(file: UploadFile = File(...), lang: Optional[str] = Form(None), whisper_model: Optional[str] = Form(None)):
    work_id = str(uuid.uuid4())
    work_dir = f"/outputs/{work_id}"
    os.makedirs(work_dir, exist_ok=True)
    try:
        fname = safe_filename(file.filename or "audio")
        audio_path = os.path.join(work_dir, fname)
        with open(audio_path, "wb") as f:
            f.write(await file.read())
        norm_path = os.path.join(work_dir, "audio.wav")
        (
            ffmpeg
            .input(audio_path)
            .output(norm_path, ac=1, ar=16000, f="wav")
            .overwrite_output()
            .run(quiet=True)
        )
        model_name = whisper_model or WHISPER_MODEL_SIZE
        model = get_whisper() if model_name == WHISPER_MODEL_SIZE else WhisperModel(
            model_name,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE,
            download_root=WHISPER_CACHE
        )
        segments, info = model.transcribe(norm_path, beam_size=5, language=lang)
        text = " ".join([seg.text.strip() for seg in segments]).strip()
        return {"ok": True, "language": info.language, "duration": info.duration, "transcript": text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        try:
            shutil.rmtree(work_dir)
        except Exception:
            pass

class SummIn(BaseModel):
    text: str
    max_summary_words: int = 180
    
@app.post('/summarize')
def summarize(payload: SummIn):
    try:
        summarizer = get_summarizer()
        summary = summarize_text(summarizer, payload.text, max_words=payload.max_summary_words)
        return {"ok": True, "summary": summary}
       
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))