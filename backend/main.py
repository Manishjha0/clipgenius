import base64
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from faster_whisper import WhisperModel
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from captions import CAPTION_STYLES, build_caption_concat

app = FastAPI(
    title="ClipGenius API",
    description="AI-powered video clipping platform",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).parent
DATA_DIR = Path(os.environ.get("DATA_DIR", str(BASE_DIR)))
FRONTEND_INDEX = BASE_DIR.parent / "frontend" / "index.html"
UPLOAD_DIR = DATA_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR = DATA_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PROJECTS_META_FILE = OUTPUT_DIR / "projects.json"


def _load_projects_meta() -> dict:
    if not PROJECTS_META_FILE.is_file():
        return {}
    try:
        with PROJECTS_META_FILE.open("r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_projects_meta(meta: dict) -> None:
    with PROJECTS_META_FILE.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def _upsert_project_meta(filename: str, **fields) -> None:
    meta = _load_projects_meta()
    entry = meta.get(filename, {})
    for key, value in fields.items():
        if value is not None:
            entry[key] = value
    entry.setdefault("created_at", datetime.now(timezone.utc).isoformat())
    meta[filename] = entry
    _save_projects_meta(meta)


def _delete_project_meta(filename: str) -> None:
    meta = _load_projects_meta()
    if filename in meta:
        del meta[filename]
        _save_projects_meta(meta)

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm"}
ALLOWED_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
}
MAX_YOUTUBE_DURATION_SECONDS = 3600  # 60 minutes

whisper_model = None
whisper_lock = threading.Lock()
WHISPER_MODEL_NAME = os.environ.get("WHISPER_MODEL", "base")
TRANSCRIBE_JOBS: dict[str, dict] = {}


def find_js_runtime_args() -> list[str]:
    """Locate a JS runtime (deno/node/bun) so yt-dlp can solve YouTube challenges."""
    for runtime in ("deno", "node", "bun"):
        found = shutil.which(runtime)
        if found:
            return ["--js-runtimes", f"{runtime}:{found}", "--remote-components", "ejs:github"]

    # Fallback: check common macOS install locations (e.g. nvm, Homebrew)
    candidate_paths = [
        ("deno", Path.home() / ".deno" / "bin" / "deno"),
        ("node", Path("/opt/homebrew/bin/node")),
        ("node", Path("/usr/local/bin/node")),
    ]
    nvm_dir = Path.home() / ".nvm" / "versions" / "node"
    if nvm_dir.is_dir():
        for node_bin in sorted(nvm_dir.glob("*/bin/node"), reverse=True):
            candidate_paths.append(("node", node_bin))

    for runtime, path in candidate_paths:
        if path.is_file():
            return ["--js-runtimes", f"{runtime}:{path}", "--remote-components", "ejs:github"]

    return []


def get_yt_cookies_args() -> list[str]:
    """Return yt-dlp --cookies args if YT_COOKIES_FILE, YT_COOKIES_B64, or YT_COOKIES is set."""
    cookies_file_env = os.environ.get("YT_COOKIES_FILE", "").strip()
    if cookies_file_env and Path(cookies_file_env).is_file():
        return ["--cookies", cookies_file_env]

    cookies_content = None
    b64_val = os.environ.get("YT_COOKIES_B64", "").strip()
    if b64_val:
        try:
            cleaned_b64 = "".join(b64_val.split())
            cookies_content = base64.b64decode(cleaned_b64).decode("utf-8")
        except Exception:
            cookies_content = None

    if not cookies_content:
        raw_val = os.environ.get("YT_COOKIES", "").strip()
        if raw_val:
            cookies_content = raw_val

    if not cookies_content:
        return []

    cookies_path = OUTPUT_DIR / ".yt_cookies.txt"
    cookies_path.write_text(cookies_content, encoding="utf-8")
    try:
        os.chmod(cookies_path, 0o600)
    except OSError:
        pass
    return ["--cookies", str(cookies_path)]


def validate_youtube_url(raw_url: str) -> str:
    """Validate that the URL points to a specific YouTube video."""
    url = (raw_url or "").strip()
    if not url:
        raise HTTPException(status_code=400, detail="Please enter a YouTube URL.")

    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()

    if parsed.scheme not in {"http", "https"} or host not in ALLOWED_YOUTUBE_HOSTS:
        raise HTTPException(
            status_code=400,
            detail="Please provide a valid YouTube video URL.",
        )

    video_id = None
    if host == "youtu.be":
        parts = [p for p in parsed.path.split("/") if p]
        if parts:
            video_id = parts[0]
    else:
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [None])[0]
        else:
            match = re.match(r"^/(embed|shorts|live|v)/([a-zA-Z0-9_-]{11})", parsed.path)
            if match:
                video_id = match.group(2)

    if not video_id or not re.fullmatch(r"[a-zA-Z0-9_-]{11}", video_id):
        raise HTTPException(
            status_code=400,
            detail="Could not find a valid YouTube video ID in that URL.",
        )

    return f"https://www.youtube.com/watch?v={video_id}"


def format_yt_dlp_error(stderr: str) -> str:
    """Extract a clean, user-friendly error message from yt-dlp stderr."""
    error_lines = [
        line.replace("ERROR:", "").strip()
        for line in (stderr or "").splitlines()
        if "ERROR:" in line
    ]
    raw_msg = error_lines[-1] if error_lines else (stderr or "").strip()[-300:]
    lower = raw_msg.lower()

    if "private video" in lower:
        return "This YouTube video is private and cannot be imported."
    if "video unavailable" in lower or "removed" in lower:
        return "This YouTube video is unavailable or has been removed."
    if "sign in to confirm your age" in lower or "age-restricted" in lower:
        return "This YouTube video is age-restricted and requires authentication."
    if "sign in to confirm you" in lower or "not a bot" in lower:
        return "YouTube requires authentication from this cloud server IP. Add YT_COOKIES_B64 in Railway Variables (or upload the video file directly)."
    if "members-only" in lower or "join this channel" in lower:
        return "This YouTube video is members-only and cannot be imported."
    if "not available in your country" in lower or "geo" in lower:
        return "This YouTube video is geo-restricted in your region."
    if "live event" in lower or "premiere" in lower:
        return "Live streams and upcoming premieres cannot be imported."
    if raw_msg:
        return f"YouTube import failed: {raw_msg}"
    return "YouTube import failed. Please check the URL and try again."


@app.get("/")
def home():
    if FRONTEND_INDEX.is_file():
        return FileResponse(FRONTEND_INDEX, media_type="text/html")
    return {
        "message": "Welcome to ClipGenius API",
        "status": "running",
    }


@app.get("/health")
def health():
    cookies_args = get_yt_cookies_args()
    cookies_count = 0
    if len(cookies_args) == 2 and Path(cookies_args[1]).is_file():
        cookies_count = sum(
            1
            for line in Path(cookies_args[1]).read_text(encoding="utf-8", errors="ignore").splitlines()
            if line.strip() and not line.startswith("#")
        )
    return {
        "message": "Welcome to ClipGenius API",
        "status": "running",
        "js_runtime_configured": bool(find_js_runtime_args()),
        "yt_cookies_configured": bool(cookies_args),
        "yt_cookies_count": cookies_count,
    }


@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    extension = Path(file.filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format",
        )

    filename = f"{uuid.uuid4()}{extension}"
    destination = UPLOAD_DIR / filename

    try:
        with destination.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    finally:
        await file.close()

    _upsert_project_meta(
        filename,
        title=Path(file.filename or filename).stem,
        original_filename=file.filename or filename,
        source="upload",
    )

    return {
        "message": "Video uploaded successfully",
        "filename": filename,
        "video_url": f"/video/{filename}",
        "status": "uploaded",
    }


@app.get("/youtube-info")
def youtube_info(url: str):
    clean_url = validate_youtube_url(url)

    command = [
        sys.executable,
        "-m",
        "yt_dlp",
        *find_js_runtime_args(),
        *get_yt_cookies_args(),
        "--no-playlist",
        "--no-warnings",
        "--dump-json",
        "--no-download",
        clean_url,
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=45,
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(
            status_code=408,
            detail="Timed out fetching YouTube video info. Please try again.",
        )

    if result.returncode != 0:
        raise HTTPException(status_code=400, detail=format_yt_dlp_error(result.stderr))

    try:
        info = json.loads(result.stdout.splitlines()[0])
    except (IndexError, json.JSONDecodeError):
        raise HTTPException(
            status_code=500,
            detail="Could not parse YouTube video metadata.",
        )

    duration = info.get("duration") or 0
    is_live = bool(info.get("is_live"))
    warning = None
    can_import = True

    if is_live:
        can_import = False
        warning = "Live streams cannot be imported."
    elif duration > MAX_YOUTUBE_DURATION_SECONDS:
        can_import = False
        warning = "Videos longer than 60 minutes are not supported."

    return {
        "id": info.get("id"),
        "title": info.get("title") or "Untitled YouTube Video",
        "channel": info.get("channel") or info.get("uploader") or "Unknown channel",
        "duration": duration,
        "thumbnail": info.get("thumbnail"),
        "is_live": is_live,
        "can_import": can_import,
        "warning": warning,
        "webpage_url": clean_url,
    }


@app.post("/import-youtube")
def import_youtube(
    url: str,
    title: str | None = None,
    channel: str | None = None,
    duration: float | None = None,
):
    clean_url = validate_youtube_url(url)

    video_id = str(uuid.uuid4())
    output_template = str(UPLOAD_DIR / f"{video_id}.%(ext)s")

    # Prefer native H.264+AAC MP4 up to 1080p for fast download + universal browser playback
    # without slow full video re-encoding.
    format_selector = (
        "bv*[vcodec^=avc1][ext=mp4][height<=1080]+ba[acodec^=mp4a][ext=m4a]/"
        "bv*[ext=mp4][height<=1080]+ba[ext=m4a]/"
        "bv*[height<=1080]+ba/"
        "b[ext=mp4]/b"
    )

    command = [
        sys.executable,
        "-m",
        "yt_dlp",
        *find_js_runtime_args(),
        *get_yt_cookies_args(),
        "--no-playlist",
        "--no-warnings",
        "--no-progress",
        "--max-filesize",
        "500M",
        "--match-filter",
        f"!is_live & duration <= {MAX_YOUTUBE_DURATION_SECONDS}",
        "-f",
        format_selector,
        "--merge-output-format",
        "mp4",
        "-o",
        output_template,
        "--print",
        "after_move:filepath",
        clean_url,
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=900,
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(
            status_code=408,
            detail="Video import timed out. Try a shorter video.",
        )

    if result.returncode != 0:
        raise HTTPException(status_code=400, detail=format_yt_dlp_error(result.stderr))

    downloaded_path = None
    for line in reversed(result.stdout.splitlines()):
        candidate = Path(line.strip())
        if candidate.is_file() and candidate.parent.resolve() == UPLOAD_DIR.resolve():
            downloaded_path = candidate
            break

    if downloaded_path is None:
        combined = f"{result.stdout}\n{result.stderr}".lower()
        if "does not pass filter" in combined or "is_live" in combined or "duration" in combined:
            raise HTTPException(
                status_code=400,
                detail="This video was skipped because it is a live stream or exceeds the 60-minute limit.",
            )
        if "file is larger than max-filesize" in combined:
            raise HTTPException(
                status_code=400,
                detail="This video exceeds the 500MB size limit.",
            )
        raise HTTPException(
            status_code=500,
            detail="The video could not be saved. Try a different YouTube link.",
        )

    if downloaded_path.suffix.lower() not in ALLOWED_EXTENSIONS:
        downloaded_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="The imported video has an unsupported format.",
        )

    _upsert_project_meta(
        downloaded_path.name,
        title=title or f"YouTube Video ({downloaded_path.stem[:8]})",
        channel=channel,
        duration=duration,
        source="youtube",
        youtube_url=clean_url,
    )

    return {
        "message": "YouTube video imported successfully",
        "filename": downloaded_path.name,
        "video_url": f"/video/{downloaded_path.name}",
        "status": "imported",
    }


def _get_whisper_model() -> WhisperModel:
    global whisper_model
    with whisper_lock:
        if whisper_model is None:
            whisper_model = WhisperModel(
                WHISPER_MODEL_NAME,
                device="cpu",
                compute_type="int8",
            )
    return whisper_model


def _run_transcription(filename: str, job: dict | None = None) -> dict:
    video_path = UPLOAD_DIR / filename
    if not video_path.is_file() or video_path.name != filename:
        raise FileNotFoundError("Video not found")

    if job is not None:
        job["stage"] = "Loading speech model..."

    model = _get_whisper_model()

    if job is not None:
        job["stage"] = "Transcribing audio..."

    segments, info = model.transcribe(
        str(video_path),
        beam_size=1,
        word_timestamps=True,
    )

    total_duration = round(info.duration, 2) if getattr(info, "duration", None) else 0
    if job is not None:
        job["duration"] = total_duration

    transcription = []
    for segment in segments:
        words = []
        for w in getattr(segment, "words", None) or []:
            w_text = (w.word or "").strip()
            if w_text:
                words.append(
                    {
                        "word": w_text,
                        "start": round(w.start, 2),
                        "end": round(w.end, 2),
                    }
                )
        transcription.append(
            {
                "start": round(segment.start, 2),
                "end": round(segment.end, 2),
                "text": segment.text.strip(),
                "words": words,
            }
        )
        if job is not None and total_duration > 0:
            job["progress"] = min(99, int((segment.end / total_duration) * 100))

    transcript_data = {
        "filename": filename,
        "language": info.language,
        "duration": total_duration,
        "transcription": transcription,
    }

    transcript_file = OUTPUT_DIR / f"{Path(filename).stem}.json"
    with transcript_file.open("w", encoding="utf-8") as f:
        json.dump(transcript_data, f, ensure_ascii=False, indent=2)

    _upsert_project_meta(
        filename,
        duration=total_duration,
        language=info.language,
    )

    return transcript_data


@app.post("/transcribe/{filename}")
def transcribe_video(filename: str):
    video_path = UPLOAD_DIR / filename

    if not video_path.is_file() or video_path.name != filename:
        raise HTTPException(status_code=404, detail="Video not found")

    try:
        return _run_transcription(filename)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/transcribe-start/{filename}")
def transcribe_video_start(filename: str):
    video_path = UPLOAD_DIR / filename

    if not video_path.is_file() or video_path.name != filename:
        raise HTTPException(status_code=404, detail="Video not found")

    job_id = str(uuid.uuid4())
    job = {
        "job_id": job_id,
        "filename": filename,
        "status": "processing",
        "stage": "Starting transcription...",
        "progress": 0,
        "duration": 0,
        "error": None,
        "result": None,
    }
    TRANSCRIBE_JOBS[job_id] = job

    def worker():
        try:
            result = _run_transcription(filename, job=job)
            job["progress"] = 100
            job["stage"] = "Done"
            job["result"] = result
            job["status"] = "done"
        except Exception as e:
            job["status"] = "error"
            job["error"] = str(e)

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job_id, "status": "processing"}


@app.get("/jobs/{job_id}")
def get_job_status(job_id: str):
    job = TRANSCRIBE_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "stage": job["stage"],
        "progress": job["progress"],
        "duration": job["duration"],
        "error": job["error"],
    }


HOOK_PATTERN = re.compile(
    r"\b(wow|secret|mistake|truth|wrong|never|why|how|imagine|important|best|worst|actually|here's|listen)\b",
    re.IGNORECASE,
)
EMOTIONAL_PATTERN = re.compile(
    r"\b(love|hate|fear|dead|crazy|amazing|killed|incredible|shocking|insane|unbelievable|funny|cool)\b",
    re.IGNORECASE,
)


def _generate_hook_title(text: str) -> str:
    """Turn the opening clause of a highlight into a crisp, punchy title."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return "Viral Moment"
    # Take first sentence or clause
    first_clause = re.split(r"(?<=[.?!])\s+", cleaned)[0]
    words = first_clause.split()
    if len(words) > 10:
        first_clause = " ".join(words[:10]).rstrip(",;:") + "..."
    return first_clause[0].upper() + first_clause[1:]


def _score_text(text: str, duration: float) -> tuple[int, int, float, list[str]]:
    score = 0
    virality = 52
    reasons: list[str] = []

    words = text.split()
    word_count = len(words)
    pacing_wps = round(word_count / max(duration, 1.0), 2)

    # Strong opening hook check (first 12 words)
    opening = " ".join(words[:12])
    if "?" in opening or HOOK_PATTERN.search(opening):
        score += 3
        virality += 16
        reasons.append("Strong opening hook")
    elif "?" in text:
        score += 2
        virality += 10
        reasons.append("Curiosity / question")

    if "!" in text:
        score += 1
        virality += 6
        reasons.append("High energy")

    if HOOK_PATTERN.search(text):
        score += 2
        virality += 10
        if "Strong opening hook" not in reasons:
            reasons.append("Hook keywords")

    if EMOTIONAL_PATTERN.search(text):
        score += 2
        virality += 10
        reasons.append("Emotional punch")

    if 2.0 <= pacing_wps <= 3.6 and word_count >= 12:
        score += 1
        virality += 8
        reasons.append("Fast engaging pacing")

    if 12 <= duration <= 45 and word_count >= 15:
        score += 2
        virality += 10
        reasons.append("Ideal short-form length")
    elif word_count >= 5 and duration <= 12:
        score += 1
        virality += 4
        reasons.append("Punchy quick clip")

    virality = max(45, min(99, virality))
    return score, virality, pacing_wps, reasons


def _build_windows(segments: list[dict], target_min: float = 12.0, target_max: float = 35.0) -> list[dict]:
    """Group adjacent transcript segments into coherent clip windows."""
    if not segments:
        return []


def get_yt_cookies_args() -> list[str]:
    """Return yt-dlp --cookies args if YT_COOKIES_FILE, YT_COOKIES_B64, or YT_COOKIES is set."""
    cookies_file_env = os.environ.get("YT_COOKIES_FILE", "").strip()
    if cookies_file_env and Path(cookies_file_env).is_file():
        return ["--cookies", cookies_file_env]

    cookies_content = None
    b64_val = os.environ.get("YT_COOKIES_B64", "").strip()
    if b64_val:
        try:
            cleaned_b64 = "".join(b64_val.split())
            cookies_content = base64.b64decode(cleaned_b64).decode("utf-8")
        except Exception:
            cookies_content = None

    if not cookies_content:
        raw_val = os.environ.get("YT_COOKIES", "").strip()
        if raw_val:
            cookies_content = raw_val

    if not cookies_content:
        return []

    cookies_path = OUTPUT_DIR / ".yt_cookies.txt"
    cookies_path.write_text(cookies_content, encoding="utf-8")
    try:
        os.chmod(cookies_path, 0o600)
    except OSError:
        pass
    return ["--cookies", str(cookies_path)]

    windows: list[dict] = []
    n = len(segments)
    i = 0

    while i < n:
        start = segments[i]["start"]
        end = segments[i]["end"]
        texts = [segments[i]["text"].strip()]
        j = i + 1

        while j < n:
            next_end = segments[j]["end"]
            gap = segments[j]["start"] - end
            if gap > 2.5:
                break
            if (next_end - start) > target_max:
                break
            end = next_end
            texts.append(segments[j]["text"].strip())
            j += 1
            if (end - start) >= target_min and texts[-1].endswith((".", "?", "!")):
                break

        combined_text = " ".join(t for t in texts if t).strip()
        duration = round(end - start, 2)
        if combined_text and duration > 0.5:
            windows.append(
                {
                    "start": round(start, 2),
                    "end": round(end, 2),
                    "duration": duration,
                    "text": combined_text,
                }
            )

        # Advance by at least 1 segment; avoid heavy overlap
        i = max(i + 1, j)

    return windows


@app.get("/highlights/{filename}")
def detect_highlights(filename: str):
    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    transcript_file = OUTPUT_DIR / f"{Path(filename).stem}.json"

    if not transcript_file.is_file():
        raise HTTPException(
            status_code=404,
            detail="Transcript not found. Transcribe the video first.",
        )

    with transcript_file.open("r", encoding="utf-8") as f:
        data = json.load(f)

    segments = data.get("transcription", [])
    windows = _build_windows(segments)

    scored = []
    for win in windows:
        score, virality, pacing_wps, reasons = _score_text(win["text"], win["duration"])
        scored.append(
            {
                "title": _generate_hook_title(win["text"]),
                "start": win["start"],
                "end": win["end"],
                "duration": win["duration"],
                "text": win["text"],
                "score": score,
                "virality_score": virality,
                "pacing_wps": pacing_wps,
                "reasons": reasons or ["Spoken segment"],
            }
        )

    # Prefer positively scored moments; fall back to longest spoken windows so clips are always offered
    highlights = [h for h in scored if h["score"] > 0]
    if not highlights:
        highlights = sorted(scored, key=lambda item: len(item["text"]), reverse=True)
    else:
        highlights.sort(key=lambda item: (item["virality_score"], item["duration"]), reverse=True)

    return {
        "filename": filename,
        "duration": data.get("duration", 0),
        "language": data.get("language"),
        "total_highlights": len(highlights),
        "highlights": highlights[:6],
    }


ASPECT_SPECS = {
    "9:16": {
        "size": (1080, 1920),
        "tag": "9x16",
        "filter": "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1[base]",
    },
    "9:16-blur": {
        "size": (1080, 1920),
        "tag": "9x16blur",
        "filter": (
            "[0:v]split=2[bg][fg];"
            "[bg]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,gblur=sigma=28[bgb];"
            "[fg]scale=1080:1920:force_original_aspect_ratio=decrease[fgb];"
            "[bgb][fgb]overlay=(W-w)/2:(H-h)/2,setsar=1[base]"
        ),
    },
    "1:1": {
        "size": (1080, 1080),
        "tag": "1x1",
        "filter": "[0:v]scale=1080:1080:force_original_aspect_ratio=increase,crop=1080:1080,setsar=1[base]",
    },
    "16:9": {
        "size": (1920, 1080),
        "tag": "16x9",
        "filter": "[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:black,setsar=1[base]",
    },
}


@app.post("/create-clip/{filename}")
def create_clip(
    filename: str,
    start: float,
    end: float,
    caption_style: str = "hormozi",
    aspect_ratio: str = "9:16",
):
    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    video_path = UPLOAD_DIR / filename

    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Video not found")

    if start < 0 or end <= start:
        raise HTTPException(status_code=400, detail="Invalid timestamps")

    if aspect_ratio not in ASPECT_SPECS:
        raise HTTPException(status_code=400, detail="Unsupported aspect ratio")

    if caption_style != "none" and caption_style not in CAPTION_STYLES:
        raise HTTPException(status_code=400, detail="Unsupported caption style")

    spec = ASPECT_SPECS[aspect_ratio]
    start_r = round(start, 2)
    end_r = round(end, 2)
    clip_duration = round(end_r - start_r, 2)

    clip_name = f"{Path(filename).stem}_{start_r}_{end_r}_{spec['tag']}_{caption_style}.mp4"
    clip_path = OUTPUT_DIR / clip_name

    # Load transcript for animated captions if requested
    transcript_segments: list[dict] = []
    if caption_style != "none":
        transcript_file = OUTPUT_DIR / f"{Path(filename).stem}.json"
        if transcript_file.is_file():
            try:
                with transcript_file.open("r", encoding="utf-8") as f:
                    transcript_segments = json.load(f).get("transcription", [])
            except Exception:
                transcript_segments = []

    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            concat_file = None
            if caption_style != "none" and transcript_segments:
                concat_file = build_caption_concat(
                    transcript_segments=transcript_segments,
                    clip_start=start_r,
                    clip_end=end_r,
                    canvas_size=spec["size"],
                    style_name=caption_style,
                    work_dir=Path(tmp_dir),
                )

            if concat_file is not None:
                filter_complex = f"{spec['filter']};[base][1:v]overlay=0:0:shortest=1[vout]"
                command = [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    str(start_r),
                    "-t",
                    str(clip_duration),
                    "-i",
                    str(video_path),
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_file),
                    "-filter_complex",
                    filter_complex,
                    "-map",
                    "[vout]",
                    "-map",
                    "0:a?",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-preset",
                    "fast",
                    "-movflags",
                    "+faststart",
                    "-shortest",
                    str(clip_path),
                ]
            else:
                filter_complex = spec["filter"]
                command = [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    str(start_r),
                    "-t",
                    str(clip_duration),
                    "-i",
                    str(video_path),
                    "-filter_complex",
                    filter_complex,
                    "-map",
                    "[base]",
                    "-map",
                    "0:a?",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-preset",
                    "fast",
                    "-movflags",
                    "+faststart",
                    str(clip_path),
                ]

            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=300,
            )

        if result.returncode != 0:
            raise HTTPException(status_code=500, detail=result.stderr[-2000:])

        return {
            "message": "Clip created successfully",
            "filename": clip_name,
            "aspect_ratio": aspect_ratio,
            "caption_style": caption_style,
            "has_captions": concat_file is not None,
            "download_url": f"/download/{clip_name}",
        }

    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=500, detail="Video processing timed out")


@app.get("/download/{filename}")
def download_clip(filename: str):
    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    clip_path = OUTPUT_DIR / filename

    if not clip_path.is_file():
        raise HTTPException(status_code=404, detail="Clip not found")

    return FileResponse(
        path=clip_path,
        media_type="video/mp4",
        filename=filename,
    )


@app.get("/thumbnail/{filename}")
def get_thumbnail(filename: str, time: float):
    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    video_path = UPLOAD_DIR / filename

    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Video not found")

    if time < 0:
        raise HTTPException(status_code=400, detail="Invalid timestamp")

    time_r = round(time, 2)
    thumbnail_name = f"{Path(filename).stem}_{time_r}.jpg"
    thumbnail_path = OUTPUT_DIR / thumbnail_name

    if not thumbnail_path.exists():
        command = [
            "ffmpeg",
            "-y",
            "-ss",
            str(time_r),
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(thumbnail_path),
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=60,
        )

        if result.returncode != 0:
            raise HTTPException(status_code=500, detail="Could not generate thumbnail")

    return FileResponse(thumbnail_path, media_type="image/jpeg")


@app.get("/video/{filename}")
def get_video(filename: str):
    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    video_path = UPLOAD_DIR / filename

    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Video not found")

    if video_path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported video format")

    media_type, _ = mimetypes.guess_type(str(video_path))
    return FileResponse(
        video_path,
        media_type=media_type or "video/mp4",
    )


CLIP_FILENAME_RE = re.compile(
    r"^(.+)_([0-9]+(?:\.[0-9]+)?)_([0-9]+(?:\.[0-9]+)?)(?:_([a-z0-9]+)_([a-z0-9]+))?\.mp4$"
)


def _list_clips_by_stem() -> dict[str, list[dict]]:
    clips_by_stem: dict[str, list[dict]] = {}
    for clip_file in OUTPUT_DIR.glob("*.mp4"):
        if not clip_file.is_file():
            continue
        match = CLIP_FILENAME_RE.match(clip_file.name)
        if not match:
            continue
        stem, start_s, end_s = match.group(1), float(match.group(2)), float(match.group(3))
        stat = clip_file.stat()
        clips_by_stem.setdefault(stem, []).append(
            {
                "filename": clip_file.name,
                "source_stem": stem,
                "start": start_s,
                "end": end_s,
                "duration": round(max(0.0, end_s - start_s), 2),
                "size_mb": round(stat.st_size / (1024 * 1024), 2),
                "created_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
                "download_url": f"/download/{clip_file.name}",
            }
        )
    return clips_by_stem


@app.get("/projects")
def list_projects():
    meta = _load_projects_meta()
    clips_by_stem = _list_clips_by_stem()
    projects = []

    for video_file in UPLOAD_DIR.iterdir():
        if not video_file.is_file() or video_file.suffix.lower() not in ALLOWED_EXTENSIONS:
            continue

        filename = video_file.name
        stem = video_file.stem
        stat = video_file.stat()
        entry = meta.get(filename, {})

        transcript_file = OUTPUT_DIR / f"{stem}.json"
        has_transcript = transcript_file.is_file()
        duration = entry.get("duration")
        language = entry.get("language")

        if has_transcript and (duration is None or language is None):
            try:
                with transcript_file.open("r", encoding="utf-8") as f:
                    tr_data = json.load(f)
                duration = duration or tr_data.get("duration")
                language = language or tr_data.get("language")
            except Exception:
                pass

        created_at = entry.get("created_at") or datetime.fromtimestamp(
            stat.st_mtime, tz=timezone.utc
        ).isoformat()

        projects.append(
            {
                "filename": filename,
                "title": entry.get("title") or f"Video {stem[:8]}",
                "source": entry.get("source") or "upload",
                "channel": entry.get("channel"),
                "youtube_url": entry.get("youtube_url"),
                "duration": duration,
                "language": language,
                "size_mb": round(stat.st_size / (1024 * 1024), 2),
                "has_transcript": has_transcript,
                "clips_count": len(clips_by_stem.get(stem, [])),
                "created_at": created_at,
                "mtime": stat.st_mtime,
                "video_url": f"/video/{filename}",
                "thumbnail_url": f"/thumbnail/{filename}?time=1",
            }
        )

    projects.sort(key=lambda item: item["mtime"], reverse=True)
    for p in projects:
        p.pop("mtime", None)

    return {"total": len(projects), "projects": projects}


@app.delete("/projects/{filename}")
def delete_project(filename: str):
    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    video_path = UPLOAD_DIR / filename
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Project not found")

    stem = Path(filename).stem
    video_path.unlink(missing_ok=True)
    (OUTPUT_DIR / f"{stem}.json").unlink(missing_ok=True)
    for thumb in OUTPUT_DIR.glob(f"{stem}_*.jpg"):
        thumb.unlink(missing_ok=True)
    _delete_project_meta(filename)

    return {"message": "Project deleted", "filename": filename}


@app.get("/clips")
def list_clips():
    meta = _load_projects_meta()
    stem_to_meta = {}
    for fname, entry in meta.items():
        stem_to_meta[Path(fname).stem] = {
            "filename": fname,
            "title": entry.get("title"),
            "source": entry.get("source"),
        }

    clips = []
    for clip_file in OUTPUT_DIR.glob("*.mp4"):
        if not clip_file.is_file():
            continue
        stat = clip_file.stat()
        match = CLIP_FILENAME_RE.match(clip_file.name)
        if match:
            stem = match.group(1)
            start_s = float(match.group(2))
            end_s = float(match.group(3))
            aspect_tag = match.group(4) or "9x16"
            cap_style = match.group(5) or "none"
            duration = round(max(0.0, end_s - start_s), 2)
        else:
            stem = clip_file.stem
            start_s = None
            end_s = None
            aspect_tag = "9x16"
            cap_style = "none"
            duration = None

        src_info = stem_to_meta.get(stem, {})
        clips.append(
            {
                "filename": clip_file.name,
                "source_stem": stem,
                "source_filename": src_info.get("filename"),
                "project_title": src_info.get("title") or f"Video {stem[:8]}",
                "source": src_info.get("source") or "upload",
                "start": start_s,
                "end": end_s,
                "duration": duration,
                "aspect_tag": aspect_tag,
                "caption_style": cap_style,
                "size_mb": round(stat.st_size / (1024 * 1024), 2),
                "created_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
                "mtime": stat.st_mtime,
                "download_url": f"/download/{clip_file.name}",
            }
        )

    clips.sort(key=lambda item: item["mtime"], reverse=True)
    for c in clips:
        c.pop("mtime", None)

    return {"total": len(clips), "clips": clips}


@app.delete("/clips/{filename}")
def delete_clip(filename: str):
    if Path(filename).name != filename or not filename.endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Invalid clip filename")

    clip_path = OUTPUT_DIR / filename
    if not clip_path.is_file():
        raise HTTPException(status_code=404, detail="Clip not found")

    clip_path.unlink(missing_ok=True)
    return {"message": "Clip deleted", "filename": filename}
