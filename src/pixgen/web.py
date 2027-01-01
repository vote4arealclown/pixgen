"""FastAPI web interface for pixgen.

Generation runs on a single background worker (the CPU can only do one
inference at a time anyway); the UI polls /api/jobs/{id} until it finishes.
GET /api/status exposes live diagnostics: current job, queue, memory, models.
"""

from __future__ import annotations

import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import engine, gallery, service, sizes, styles

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="pixgen")

_executor = ThreadPoolExecutor(max_workers=1)
_jobs: dict[str, dict] = {}
_STARTED_AT = time.time()
_MAX_TRACKED_JOBS = 50


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)
    seed: int | None = None
    steps: int = Field(default=4, ge=1, le=8)
    style: str | None = None
    model: str = "lcm"  # "lcm" (detailed, supports negative prompts) or "turbo" (fast)
    negative_prompt: str | None = None  # only used by the lcm model
    count: int = Field(default=1, ge=1, le=20)  # variations to queue
    size: str = sizes.DEFAULT_SIZE  # output size preset (see /api/sizes)
    color: bool = False  # default output is black & white


class RefineRequest(BaseModel):
    prompt: str = Field(min_length=1)
    seed: int | None = None
    steps: int = Field(default=2, ge=1, le=8)
    strength: float = Field(default=0.6, gt=0.0, le=1.0)


class Box(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    width: float = Field(gt=0.0, le=1.0)
    height: float = Field(gt=0.0, le=1.0)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x, self.y, self.width, self.height)


class InpaintRequest(BaseModel):
    prompt: str = Field(min_length=1)
    box: Box
    seed: int | None = None
    steps: int = Field(default=4, ge=1, le=8)


class UpscaleRequest(BaseModel):
    prompt: str | None = None  # defaults to the source image's prompt
    seed: int | None = None
    steps: int = Field(default=20, ge=4, le=50)


def _submit(kind: str, label: str, fn, **kwargs) -> dict:
    job_id = uuid.uuid4().hex[:12]
    _jobs[job_id] = {
        "id": job_id,
        "kind": kind,
        "label": label,
        "status": "queued",
        "entry": None,
        "error": None,
        "progress": None,
        "queued_at": time.time(),
        "started_at": None,
        "finished_at": None,
    }

    def on_progress(done: int, total: int) -> None:
        _jobs[job_id]["progress"] = {"done": done, "total": total}

    def run():
        _jobs[job_id].update(status="running", started_at=time.time())
        try:
            entry = fn(on_progress=on_progress, **kwargs)
            _jobs[job_id].update(status="done", entry=asdict(entry))
        except Exception as exc:
            _jobs[job_id].update(status="error", error=str(exc))
        finally:
            _jobs[job_id]["finished_at"] = time.time()

    _executor.submit(run)

    finished = [j for j in _jobs.values() if j["status"] in ("done", "error")]
    if len(_jobs) > _MAX_TRACKED_JOBS and finished:
        oldest = min(finished, key=lambda j: j["queued_at"])
        del _jobs[oldest["id"]]

    return _jobs[job_id]


def _job_view(job: dict, now: float) -> dict:
    end = job["finished_at"] or now
    start = job["started_at"] or job["queued_at"]
    return {
        "id": job["id"],
        "kind": job["kind"],
        "label": job["label"],
        "status": job["status"],
        "error": job["error"],
        "progress": job["progress"],
        "elapsed_seconds": round(end - start),
        "result_id": job["entry"]["id"] if job["entry"] else None,
    }


def _rss_mb() -> int:
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return 0


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/images")
def list_images() -> list[dict]:
    return [asdict(e) for e in reversed(gallery.list_entries())]


@app.get("/api/styles")
def list_styles() -> list[dict]:
    return [{"id": key, "suffix": suffix} for key, suffix in styles.STYLES.items()]


@app.get("/api/sizes")
def list_sizes() -> list[dict]:
    return [
        {
            "id": name,
            "out_width": s.out_width,
            "out_height": s.out_height,
            "gen_width": s.gen_width,
            "gen_height": s.gen_height,
        }
        for name, s in sizes.SIZES.items()
    ]


@app.get("/api/status")
def status() -> dict:
    now = time.time()
    jobs = sorted(_jobs.values(), key=lambda j: j["queued_at"])
    current = next((j for j in jobs if j["status"] == "running"), None)
    queued = [j for j in jobs if j["status"] == "queued"]
    images = list(gallery.GALLERY_DIR.glob("*.png"))
    return {
        "busy": current is not None,
        "current_job": _job_view(current, now) if current else None,
        "queue_length": len(queued),
        "recent_jobs": [_job_view(j, now) for j in reversed(jobs[-10:])],
        "models_loaded": engine.loaded_models(),
        "dtype": engine.get_dtype(),
        "memory_mb": _rss_mb(),
        "uptime_seconds": round(now - _STARTED_AT),
        "gallery_count": len(images),
        "gallery_size_mb": round(sum(f.stat().st_size for f in images) / 1e6, 1),
    }


@app.post("/api/generate", status_code=202)
def generate(req: GenerateRequest) -> dict:
    if req.style and req.style not in styles.STYLES:
        raise HTTPException(status_code=400, detail=f"unknown style {req.style!r}")
    if req.model not in ("turbo", "lcm"):
        raise HTTPException(status_code=400, detail=f"unknown model {req.model!r}")
    if req.size not in sizes.SIZES:
        raise HTTPException(status_code=400, detail=f"unknown size {req.size!r}")
    jobs = []
    for i in range(req.count):
        # with an explicit seed, vary it per variation so images differ
        seed = req.seed + i if req.seed is not None else None
        jobs.append(_submit(
            "generate", req.prompt, service.generate_image,
            prompt=req.prompt, seed=seed, steps=req.steps, style=req.style,
            model=req.model, negative_prompt=req.negative_prompt,
            size=req.size, color=req.color,
        ))
    # single worker runs jobs FIFO, so when the last one is done they all are
    return {"id": jobs[-1]["id"], "count": req.count, "jobs": [j["id"] for j in jobs]}


@app.post("/api/refine/{image_id}", status_code=202)
def refine(image_id: str, req: RefineRequest) -> dict:
    try:
        gallery.get_entry(image_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"no image with id {image_id}")
    if req.steps * req.strength < 1:
        raise HTTPException(
            status_code=400,
            detail=f"steps x strength must be >= 1 (got {req.steps} x {req.strength}) — increase steps or strength",
        )
    return _submit(
        "refine", f"#{image_id}: {req.prompt}", service.refine_image,
        image_id=image_id, prompt=req.prompt, seed=req.seed, steps=req.steps,
        strength=req.strength,
    )


@app.post("/api/inpaint/{image_id}", status_code=202)
def inpaint(image_id: str, req: InpaintRequest) -> dict:
    try:
        gallery.get_entry(image_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"no image with id {image_id}")
    return _submit(
        "inpaint", f"#{image_id}: {req.prompt}", service.inpaint_image,
        image_id=image_id, prompt=req.prompt, box=req.box.as_tuple(), seed=req.seed,
        steps=req.steps,
    )


@app.post("/api/upscale/{image_id}", status_code=202)
def upscale(image_id: str, req: UpscaleRequest) -> dict:
    try:
        gallery.get_entry(image_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"no image with id {image_id}")
    return _submit(
        "upscale", f"#{image_id}", service.upscale_image,
        image_id=image_id, prompt=req.prompt, seed=req.seed, steps=req.steps,
    )


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> dict:
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail=f"no job with id {job_id}")
    return _jobs[job_id]


gallery.GALLERY_DIR.mkdir(exist_ok=True)
app.mount("/gallery", StaticFiles(directory=gallery.GALLERY_DIR), name="gallery")
