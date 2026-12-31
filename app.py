# -*- coding: utf-8 -*-
"""
PaddleOCR API service (FastAPI) — cho tool tờ khai hải quan.

- BE gửi TẤT CẢ file trong (các) folder → service OCR TUẦN TỰ theo queue (FIFO) →
  khi XONG trả 1 response gom theo folder/file (text + tọa độ).
- Trang tiến trình (GET /) để theo dõi + kéo-thả file OCR thử.

Chạy:  ./run.sh   (hoặc: uvicorn app:app --host 0.0.0.0 --port 8077)
BE gọi: POST http://192.168.100.79:8077/ocr   (multipart, field "files")

Cách gửi file để service biết folder:
  - đặt filename = "<folder>/<tên file>"  (khuyến nghị — BE set tên part như vậy), HOẶC
  - gửi kèm form field "folder" (áp cho mọi file không có "/").

Mặc định BLOCKING: BE đợi tới khi OCR xong hết → nhận 1 JSON đầy đủ.
Thêm ?async=1 để nhận {job_id} ngay rồi poll GET /ocr/{job_id}.
"""
import os
import io
import uuid
import time
import json
import queue
import shutil
import threading
import tempfile
import webbrowser
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.responses import JSONResponse, HTMLResponse

import logging

import ocr_core

# Lọc access-log: KHÔNG in các request thăm dò (/api/status, /favicon.ico, GET /) cho đỡ
# ngập log. Vẫn giữ POST /ocr và các request khác (để biết BE gọi OCR lúc nào).
class _AccessLogFilter(logging.Filter):
    def filter(self, record):
        msg = record.getMessage()
        return not any(p in msg for p in ('/api/status', '/favicon.ico', '"GET / HTTP'))

logging.getLogger("uvicorn.access").addFilter(_AccessLogFilter())

# Logger riêng cho OCR timing. basicConfig đảm bảo có handler in ra console kể cả khi
# chạy ngoài uvicorn; nếu root đã có handler (uvicorn) thì basicConfig là no-op.
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
log = logging.getLogger("ocr")
log.setLevel(logging.INFO)

PORT = int(os.environ.get("OCR_PORT", "8077"))
OPEN_BROWSER = ocr_core._env_bool("OCR_OPEN_BROWSER", True)
TEMPLATES = Path(__file__).parent / "templates"

app = FastAPI(title="PaddleOCR Service")

# ───────────────────── Queue + worker (TUẦN TỰ) ─────────────────────
JOBS = {}                 # job_id -> job dict
JOBS_LOCK = threading.Lock()
WORK_Q: "queue.Queue[str]" = queue.Queue()
MAX_KEEP = 50             # giữ tối đa 50 job gần nhất trong RAM
_PAGE_TIMES = []          # (ms, n_pages) các file gần nhất → ước lượng ETA


def _avg_ms_per_page():
    tot_ms = sum(m for m, _ in _PAGE_TIMES)
    tot_pg = sum(p for _, p in _PAGE_TIMES)
    return round(tot_ms / tot_pg, 1) if tot_pg else 0.0


def _now():
    return time.time()


def _public_job(job, include_result=True):
    """Bản job để trả JSON (bỏ field nội bộ + path tạm của server)."""
    j = {k: v for k, v in job.items() if k not in ("event", "tmpdir")}
    j["files"] = [{k: v for k, v in fe.items() if k != "path"} for fe in job.get("files", [])]
    if not include_result:
        j.pop("result", None)
    return j


def _worker_loop():
    while True:
        job_id = WORK_Q.get()
        job = JOBS.get(job_id)
        if not job:
            WORK_Q.task_done()
            continue
        job["status"] = "running"
        job["started_at"] = _now()
        # Thời gian chờ trong hàng đợi (nhận job → bắt đầu OCR).
        wait_ms = round((job["started_at"] - job.get("created_at", job["started_at"])) * 1000, 1)
        log.info("OCR ▶ job %s bắt đầu: %d file (chờ queue %.0fms)",
                 job_id, job.get("n_files", 0), wait_ms)
        folders = {}
        try:
            for fe in job["files"]:
                fe["status"] = "running"
                fe["started_at"] = _now()
                t0 = time.perf_counter()
                log.info("OCR   ▶ %s/%s", fe["folder"], fe["name"])

                def on_page(done, total, _fe=fe):
                    _fe["pages_done"] = done
                    _fe["n_pages"] = total

                try:
                    res = ocr_core.ocr_file(fe["path"], on_page=on_page,
                                            want_image=job.get("with_image", False))
                    fe["status"] = "done"
                    fe["ms"] = round((time.perf_counter() - t0) * 1000, 1)
                    fe["n_pages"] = len(res["pages"])
                    fe["pages_done"] = fe["n_pages"]
                    fe["words"] = sum(len(p["words"]) for p in res["pages"])
                    _PAGE_TIMES.append((fe["ms"], max(1, fe["n_pages"])))
                    del _PAGE_TIMES[:-20]  # giữ 20 file gần nhất
                    folders.setdefault(fe["folder"], {"files": {}})
                    folders[fe["folder"]]["files"][fe["name"]] = {
                        "pages": res["pages"],
                        "total_ms": res["total_ms"],
                    }
                    log.info("OCR   ✓ %s/%s: %.0fms · %d trang · %d từ",
                             fe["folder"], fe["name"], fe["ms"], fe["n_pages"], fe["words"])
                except Exception as e:  # 1 file lỗi không chặn cả job
                    fe["status"] = "error"
                    fe["error"] = str(e)
                    fe["ms"] = round((time.perf_counter() - t0) * 1000, 1)
                    folders.setdefault(fe["folder"], {"files": {}})
                    folders[fe["folder"]]["files"][fe["name"]] = {"error": str(e)}
                    log.warning("OCR   ✗ %s/%s: %s (sau %.0fms)",
                                fe["folder"], fe["name"], e, fe["ms"])
            job["result"] = {"model": ocr_core.model_info(), "folders": folders}
            job["status"] = "done"
        except Exception as e:
            job["status"] = "error"
            job["error"] = str(e)
            log.warning("OCR ✗ job %s lỗi: %s", job_id, e)
        finally:
            job["finished_at"] = _now()
            total_ms = round((job["finished_at"] - job["started_at"]) * 1000, 1)
            log.info("OCR ■ job %s xong (%s): %d file trong %.0fms",
                     job_id, job["status"], job.get("n_files", 0), total_ms)
            # dọn file tạm
            td = job.get("tmpdir")
            if td and os.path.isdir(td):
                shutil.rmtree(td, ignore_errors=True)
            job["event"].set()
            WORK_Q.task_done()


threading.Thread(target=_worker_loop, daemon=True).start()


@app.on_event("startup")
def _startup():
    # Khởi tạo model sớm (tải lần đầu có thể lâu) ở thread nền, không chặn server.
    threading.Thread(target=ocr_core.get_ocr, daemon=True).start()
    if OPEN_BROWSER:
        try:
            webbrowser.open(f"http://localhost:{PORT}/")
        except Exception:
            pass


def _prune_jobs():
    with JOBS_LOCK:
        if len(JOBS) <= MAX_KEEP:
            return
        done = sorted((j for j in JOBS.values() if j["status"] in ("done", "error")),
                      key=lambda j: j.get("finished_at", 0))
        for j in done[: len(JOBS) - MAX_KEEP]:
            JOBS.pop(j["id"], None)


# ───────────────────── Endpoints ─────────────────────
@app.get("/health")
def health():
    return {"ok": True, "model": ocr_core.model_info(), "queue": WORK_Q.qsize()}


@app.get("/", response_class=HTMLResponse)
def index():
    html = (TEMPLATES / "progress.html").read_text(encoding="utf-8")
    return HTMLResponse(html)


@app.get("/api/status")
def api_status():
    with JOBS_LOCK:
        jobs = [_public_job(j, include_result=False) for j in JOBS.values()]
    jobs.sort(key=lambda j: j.get("created_at", 0), reverse=True)
    return {"queue": WORK_Q.qsize(), "model": ocr_core.model_info(),
            "avg_ms_per_page": _avg_ms_per_page(), "now": _now(), "jobs": jobs}


@app.get("/ocr/{job_id}")
def get_job(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        return JSONResponse({"error": "job không tồn tại"}, status_code=404)
    return _public_job(job)


@app.post("/ocr")
async def ocr(request: Request,
              files: list[UploadFile] = File(...),
              folder: str = Form("default"),
              with_image: int = Form(0),
              async_: int = 0):
    # FastAPI map query ?async=1 vào async_ nếu đặt alias; đọc thủ công cho chắc:
    is_async = str(request.query_params.get("async", async_)).strip() in ("1", "true", "yes")
    want_img = str(request.query_params.get("with_image", with_image)).strip() in ("1", "true", "yes")

    t0 = time.perf_counter()
    names = ", ".join((uf.filename or "?") for uf in files)
    log.info("OCR nhận %d file: %s", len(files), names)

    job_id = uuid.uuid4().hex[:12]
    tmpdir = tempfile.mkdtemp(prefix=f"ocr_{job_id}_")
    file_entries = []
    for uf in files:
        raw = await uf.read()
        name = uf.filename or "file"
        fld = folder
        if "/" in name:                     # filename = "folder/name"
            fld, name = name.split("/", 1)
        safe = name.replace(os.sep, "_")
        dest = os.path.join(tmpdir, f"{len(file_entries):03d}_{safe}")
        with open(dest, "wb") as f:
            f.write(raw)
        file_entries.append({
            "folder": fld, "name": name, "path": dest,
            "status": "queued", "pages_done": 0, "n_pages": 0, "words": 0, "ms": 0,
        })

    job = {
        "id": job_id,
        "created_at": _now(),
        "status": "queued",
        "n_files": len(file_entries),
        "files": file_entries,
        "with_image": want_img,
        "event": threading.Event(),
        "tmpdir": tmpdir,
    }
    with JOBS_LOCK:
        JOBS[job_id] = job
    _prune_jobs()
    WORK_Q.put(job_id)

    if is_async:
        return {"job_id": job_id, "status": "queued", "n_files": len(file_entries)}

    # BLOCKING: đợi worker xử lý xong → trả 1 response đầy đủ.
    job["event"].wait()

    dt = time.perf_counter() - t0
    log.info("OCR trả job %s: %d file trong %.2fs (gồm cả chờ queue)",
             job_id, len(file_entries), dt)

    return _public_job(job)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=PORT, workers=1)
