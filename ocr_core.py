# -*- coding: utf-8 -*-
"""
Lõi OCR dùng chung cho service — tách từ run_ocr.py gốc.
Render PDF/ảnh -> OCR (PaddleOCR PP-OCRv6/v5) -> danh sách "word/line" + tọa độ.

Trả cho mỗi vùng text:
  - text, score
  - polygon [[x,y]x4]  (pixel theo ảnh render)
  - box    [x0,y0,x1,y1] (axis-aligned, pixel)
  - box_norm [x0,y0,x1,y1] (0..1 theo bề rộng/cao ảnh)  <- Java dùng để map sang preview 150 DPI
  - cx, cy (tâm, 0..1)

LƯU Ý Mac Apple Silicon: ép 1 luồng TRƯỚC khi import paddle để tránh segfault.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("FLAGS_use_mkldnn", "0")

import io
import time
import threading
from pathlib import Path

# ───────────────────── Cấu hình model (giống run_ocr.py) ─────────────────────
VER = os.environ.get("PADDLE_VER", "v6").lower()
TIER = os.environ.get("PADDLE_TIER", "medium").lower()
_DET_OVERRIDE = os.environ.get("PADDLE_DET_MODEL")
_REC_OVERRIDE = os.environ.get("PADDLE_REC_MODEL")
if VER == "v6":
    DET_MODEL = _DET_OVERRIDE or f"PP-OCRv6_{TIER}_det"
    REC_MODEL = _REC_OVERRIDE or f"PP-OCRv6_{TIER}_rec"
else:
    DET_MODEL = _DET_OVERRIDE or "PP-OCRv5_mobile_det"
    REC_MODEL = _REC_OVERRIDE or "latin_PP-OCRv5_mobile_rec"

RENDER_SCALE = float(os.environ.get("PADDLE_RENDER_SCALE", "2"))  # 2 ≈ 144 DPI
# Cạnh dài tối đa của ảnh render. Paddle tự resize nếu >4000 (tốn thêm thời gian) →
# cap sẵn ở 3000 cho nhanh, vẫn đủ nét OCR. Tăng nếu scan chữ quá nhỏ.
MAX_SIDE = int(os.environ.get("PADDLE_MAX_SIDE", "3000"))


def _env_bool(name, default=False):
    return os.environ.get(name, "1" if default else "0").strip().lower() in ("1", "true", "yes", "on")


# Mặc định BẬT doc-orient: AWB scan hay bị XOAY 90° → Paddle tự xoay trang về đứng và
# ánh xạ tọa độ box NGƯỢC về ảnh gốc (an toàn, highlight vẫn khớp preview). textline/unwarp
# mặc định TẮT để không tách/đảo chuỗi ngang (vd dãy số AWB) và không làm lệch box.
# TẮT doc-orient của Paddle: nó xoay ảnh nội bộ và trả tọa độ theo ảnh ĐÃ xoay → lệch khi
# ta phục vụ ảnh gốc. Thay vào đó TA tự OCR ở nhiều chiều rồi quy tọa độ VỀ ẢNH GỐC (xem
# _ocr_multi) → phục vụ ảnh gốc, highlight luôn khớp; user tự xoay preview nếu muốn.
USE_DOC_ORIENT = _env_bool("PADDLE_DOC_ORIENT", False)
# BẬT text-line orientation: đọc đúng các DÒNG chữ bị xoay mà KHÔNG xoay cả ảnh → tọa độ vẫn
# ở không gian ảnh gốc. Thay cho doc-orient (vốn xoay cả ảnh làm lệch tọa độ).
USE_TEXTLINE = _env_bool("PADDLE_TEXTLINE", True)
USE_UNWARP = _env_bool("PADDLE_UNWARP", False)

# AWB scan nằm NGANG: xoay ảnh phục vụ (image_b64) về ĐỨNG và biến đổi tọa độ box cùng chiều
# → preview hiển thị đứng + highlight vẫn khớp. Góc tự nhận từ doc-orient của Paddle; nếu
# nhận sai chiều, đặt AWB_FORCE_ROTATE = 90|180|270 (độ xoay THEO CHIỀU KIM ĐỒNG HỒ).
# MẶC ĐỊNH: GIỮ ảnh đúng chiều GỐC (không tự xoay) → highlight luôn khớp vì ảnh & tọa độ
# cùng không gian. User tự bấm nút xoay ở app nếu muốn đọc cho dễ (highlight xoay theo).
SERVE_UPRIGHT = _env_bool("AWB_SERVE_UPRIGHT", False)
try:
    FORCE_ROTATE = int(os.environ.get("AWB_FORCE_ROTATE", "-1"))
except ValueError:
    FORCE_ROTATE = -1

# OCR NHIỀU CHIỀU: OCR ảnh gốc ở các góc xoay rồi quy tọa độ VỀ ẢNH GỐC, gộp các từ tin cậy
# cao. Nhờ vậy: con dấu ĐỨNG trên trang scan ngang (đọc ở góc 0) + chữ chính nằm ngang (đọc
# ở góc 90/270) đều ra, và MỌI tọa độ cùng không gian ảnh gốc → phục vụ ảnh gốc, khớp tuyệt đối.
# MẶC ĐỊNH TẮT multi-pass: OCR 3 lượt/trang quá nặng trên CPU (treo/crash). Chỉ bật khi cần
# thử (AWB_MULTI_OCR=1). Mặc định 1 lượt (deg=0) + text-line orientation là đủ & an toàn.
MULTI_OCR = _env_bool("AWB_MULTI_OCR", False)
_MULTI_DEGS = (0, 90, 270)
try:
    MULTI_MIN_SCORE = float(os.environ.get("AWB_MULTI_MIN_SCORE", "0.40"))
except ValueError:
    MULTI_MIN_SCORE = 0.40

_ocr = None
_ocr_lock = threading.Lock()


def get_ocr():
    """Khởi tạo PaddleOCR 1 lần (lazy, thread-safe)."""
    global _ocr
    if _ocr is None:
        with _ocr_lock:
            if _ocr is None:
                from paddleocr import PaddleOCR
                print(f"[ocr] init det={DET_MODEL} rec={REC_MODEL} "
                      f"orient={USE_DOC_ORIENT} textline={USE_TEXTLINE} unwarp={USE_UNWARP}")
                _ocr = PaddleOCR(
                    device="cpu",
                    text_detection_model_name=DET_MODEL,
                    text_recognition_model_name=REC_MODEL,
                    use_doc_orientation_classify=USE_DOC_ORIENT,
                    use_doc_unwarping=USE_UNWARP,
                    use_textline_orientation=USE_TEXTLINE,
                )
    return _ocr


def model_info():
    return {"det_model": DET_MODEL, "rec_model": REC_MODEL,
            "render_scale": RENDER_SCALE, "render_dpi": round(RENDER_SCALE * 72, 1),
            "doc_orient": USE_DOC_ORIENT, "textline": USE_TEXTLINE, "unwarp": USE_UNWARP}


def _to_list(v):
    return v.tolist() if hasattr(v, "tolist") else v


def _poly_to_box(poly):
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return [min(xs), min(ys), max(xs), max(ys)]


# ───────────────────── Xoay ảnh về ĐỨNG (AWB scan ngang) ─────────────────────
def _rot_img_cw(png_bytes, deg):
    """Xoay ảnh PNG theo CHIỀU KIM ĐỒNG HỒ deg∈{90,180,270}. Trả (png_bytes, (w,h)) mới."""
    deg %= 360
    if deg == 0:
        return png_bytes, None
    from PIL import Image
    im = Image.open(io.BytesIO(png_bytes))
    if deg == 90:
        im = im.transpose(Image.ROTATE_270)      # PIL ROTATE_270 = 90° CW
    elif deg == 180:
        im = im.transpose(Image.ROTATE_180)
    elif deg == 270:
        im = im.transpose(Image.ROTATE_90)        # PIL ROTATE_90 = 90° CCW = 270° CW
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue(), (im.width, im.height)


def _pt_cw(x, y, w, h, deg):
    """Điểm (x,y) trong ảnh gốc WxH → tọa độ sau khi xoay ảnh CW deg (khớp _rot_img_cw)."""
    deg %= 360
    if deg == 90:
        return (h - y, x)
    if deg == 180:
        return (w - x, h - y)
    if deg == 270:
        return (y, w - x)
    return (x, y)


def _doc_angle(res):
    """Góc hướng ảnh gốc (CW so với đứng) do doc-orient của Paddle nhận. Không có → 0."""
    try:
        d = res.json
        if callable(d):
            d = d()
        if "res" in d:
            d = d["res"]
        dp = d.get("doc_preprocessor_res") or {}
        a = dp.get("angle")
        if a is None:
            a = d.get("orientation")
        return int(a) if a is not None else 0
    except Exception:
        return 0


def _correction_cw(res, words, w, h):
    """Độ cần xoay ảnh phục vụ (CW) để về ĐỨNG. Ưu tiên AWB_FORCE_ROTATE, rồi doc-orient,
    cuối cùng heuristic (nhiều box CAO hơn RỘNG → chữ dọc → xoay 90)."""
    if FORCE_ROTATE in (0, 90, 180, 270):
        return FORCE_ROTATE
    L = _doc_angle(res)                         # hướng hiện tại của ảnh (CW), do PP doc-ori
    if L in (90, 180, 270):
        return (360 - L) % 360                  # undo: xoay ngược lại về đứng
    if words and len(words) >= 5:
        import statistics
        wss = [b["box"][2] - b["box"][0] for b in words]
        hss = [b["box"][3] - b["box"][1] for b in words]
        if statistics.median(hss) > statistics.median(wss) * 1.3:
            return 90                           # chữ dọc → xoay (chiều mặc định; override nếu ngược)
    return 0


def _apply_upright(png_bytes, words, w, h, deg):
    """Xoay ảnh + biến đổi tọa độ mọi word sang không gian ảnh ĐỨNG. Trả (png, nw, nh)."""
    rp, newdim = _rot_img_cw(png_bytes, deg)
    if not newdim:
        return png_bytes, w, h
    nw, nh = newdim
    wf = float(nw) or 1.0
    hf = float(nh) or 1.0
    for b in words:
        poly = [list(_pt_cw(px, py, w, h, deg)) for px, py in b["polygon"]]
        b["polygon"] = [[round(float(x), 1), round(float(y), 1)] for x, y in poly]
        box = _poly_to_box(poly)
        b["box"] = [round(float(v), 1) for v in box]
        b["box_norm"] = [round(box[0] / wf, 5), round(box[1] / hf, 5),
                         round(box[2] / wf, 5), round(box[3] / hf, 5)]
        b["cx"] = round((box[0] + box[2]) / 2 / wf, 5)
        b["cy"] = round((box[1] + box[3]) / 2 / hf, 5)
    return rp, nw, nh


def _extract_words(res, w, h):
    data = res.json
    if callable(data):
        data = data()
    if "res" in data:
        data = data["res"]
    texts = data.get("rec_texts", [])
    scores = data.get("rec_scores", [])
    polys = data.get("rec_polys", [])
    out = []
    for i, (text, poly) in enumerate(zip(texts, polys)):
        poly = _to_list(poly)
        if not poly or len(poly) < 4:
            continue
        box = _poly_to_box(poly)
        score = float(scores[i]) if i < len(scores) else 0.0
        wf = float(w) or 1.0
        hf = float(h) or 1.0
        out.append({
            "id": i,
            "text": str(text),
            "score": round(score, 4),
            "polygon": [[round(float(x), 1), round(float(y), 1)] for x, y in poly],
            "box": [round(float(v), 1) for v in box],
            "box_norm": [round(box[0] / wf, 5), round(box[1] / hf, 5),
                         round(box[2] / wf, 5), round(box[3] / hf, 5)],
            "cx": round((box[0] + box[2]) / 2 / wf, 5),
            "cy": round((box[1] + box[3]) / 2 / hf, 5),
        })
    return out


def _ocr_multi(png_bytes, w, h):
    """OCR ảnh ở các góc xoay (0/90/270 CW), QUY tọa độ về KHÔNG GIAN ẢNH GỐC (WxH), gộp các
    từ tin cậy cao. Trả danh sách words trong không gian ảnh gốc."""
    import tempfile
    ocr = get_ocr()
    degs = _MULTI_DEGS if MULTI_OCR else (0,)
    merged = []
    for deg in degs:
        if deg == 0:
            img_bytes, rw, rh = png_bytes, w, h
        else:
            img_bytes, dim = _rot_img_cw(png_bytes, deg)
            if not dim:
                continue
            rw, rh = dim
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tf.write(img_bytes)
            tmp = tf.name
        try:
            res = ocr.predict(tmp)
            words = _extract_words(res[0], rw, rh) if res else []
        except Exception as ex:
            print(f"[ocr] pass deg={deg} lỗi: {ex}")
            words = []
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        # Quy tọa độ của ảnh-đã-xoay VỀ ảnh gốc: xoay ngược (CW 360-deg).
        if deg != 0:
            inv = (360 - deg) % 360
            wf = float(w) or 1.0
            hf = float(h) or 1.0
            for b in words:
                poly = [list(_pt_cw(px, py, rw, rh, inv)) for px, py in b["polygon"]]
                b["polygon"] = [[round(float(x), 1), round(float(y), 1)] for x, y in poly]
                box = _poly_to_box(poly)
                b["box"] = [round(float(v), 1) for v in box]
                b["box_norm"] = [round(box[0] / wf, 5), round(box[1] / hf, 5),
                                 round(box[2] / wf, 5), round(box[3] / hf, 5)]
                b["cx"] = round((box[0] + box[2]) / 2 / wf, 5)
                b["cy"] = round((box[1] + box[3]) / 2 / hf, 5)
        # deg=0 là chiều gốc → GIỮ nguyên mọi từ (baseline). Các chiều phụ (90/270) chỉ thêm
        # từ tin cậy cao để tránh nhiễu, bỏ trùng vị trí.
        good = words if deg == 0 else [b for b in words if b.get("score", 0) >= MULTI_MIN_SCORE]
        merged = _merge_words(merged, good, w, h) if merged else list(good)
    return merged


def _norm_txt(s):
    import re
    return re.sub(r'[^0-9A-Z]', '', (s or '').upper())


def _merge_words(primary, extra, w, h):
    """Gộp 'extra' vào 'primary', bỏ từ trùng vị trí + nội dung với 1 từ đã có (tránh nhân đôi
    vùng đọc được ở nhiều chiều). 'extra' đã được lọc theo độ tin cậy trước khi gọi."""
    dx = (w or 1) * 0.02
    dy = (h or 1) * 0.02
    merged = list(primary)
    nid = (max((wd.get("id", 0) for wd in primary), default=-1)) + 1
    for e in extra:
        et = _norm_txt(e.get("text"))
        if not et:
            continue
        ecx = (e["box"][0] + e["box"][2]) / 2
        ecy = (e["box"][1] + e["box"][3]) / 2
        dup = False
        for p in primary:
            pcx = (p["box"][0] + p["box"][2]) / 2
            pcy = (p["box"][1] + p["box"][3]) / 2
            if abs(pcx - ecx) <= dx and abs(pcy - ecy) <= dy and _norm_txt(p.get("text")) == et:
                dup = True
                break
        if dup:
            continue
        e = dict(e)
        e["id"] = nid
        e["src"] = "stamp"          # đánh dấu từ lượt phụ (debug)
        nid += 1
        merged.append(e)
    return merged


def _render_pdf(path):
    """PDF -> list ảnh PNG bytes (RENDER_SCALE) + (w,h)."""
    import fitz
    pages = []
    doc = fitz.open(path)
    try:
        for page in doc:
            # Cap scale để cạnh dài ≤ MAX_SIDE (tránh Paddle resize nội bộ → nhanh hơn).
            longest_pt = max(page.rect.width, page.rect.height) or 1.0
            scale = min(RENDER_SCALE, MAX_SIDE / longest_pt)
            if scale <= 0:
                scale = RENDER_SCALE
            pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
            pages.append((pix.tobytes("png"), pix.width, pix.height))
    finally:
        doc.close()
    return pages


def _load_image(path):
    """Ảnh (png/jpg...) -> [(png_bytes, w, h)] (1 "trang")."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    longest = max(im.width, im.height) or 1
    if longest > MAX_SIDE:  # thu nhỏ ảnh quá lớn cho nhanh
        r = MAX_SIDE / longest
        im = im.resize((max(1, int(im.width * r)), max(1, int(im.height * r))))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return [(buf.getvalue(), im.width, im.height)]


def ocr_file(path, on_page=None, want_image=False):
    """
    OCR 1 file (pdf hoặc ảnh). Trả dict:
      { "pages": [ {page, width, height, render_ms, ocr_ms, words:[...], image_b64?} ], "total_ms" }
    on_page(page_index, n_pages): callback cập nhật tiến trình (tùy chọn).
    want_image=True → kèm image_b64 (PNG đã render/XOAY ĐÚNG CHIỀU bởi doc-orient) để BE
      hiển thị preview khớp tuyệt đối với tọa độ box_norm (cho AWB scan nằm ngang).
    """
    import base64 as _b64
    path = Path(path)
    ext = path.suffix.lower()
    t_all = time.perf_counter()

    t0 = time.perf_counter()
    if ext in (".pdf",):
        rendered = _render_pdf(str(path))
    elif ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"):
        rendered = _load_image(str(path))
    else:
        raise ValueError(f"Định dạng không hỗ trợ OCR: {ext} (gửi PDF hoặc ảnh; .docx hãy convert PDF ở BE)")
    render_ms_total = (time.perf_counter() - t0) * 1000

    ocr = get_ocr()
    pages = []
    for idx, (png_bytes, w, h) in enumerate(rendered):
        if on_page:
            on_page(idx, len(rendered))
        t1 = time.perf_counter()
        # OCR nhiều chiều, tọa độ QUY VỀ ẢNH GỐC (WxH). Phục vụ CHÍNH ẢNH GỐC → highlight khớp.
        words = _ocr_multi(png_bytes, w, h)
        ocr_ms = (time.perf_counter() - t1) * 1000

        page_obj = {
            "page": idx + 1,
            "width": w,
            "height": h,
            "orient_cw": 0,                      # phục vụ ảnh gốc, không xoay (user tự xoay ở app)
            "render_ms": round(render_ms_total / len(rendered), 1),
            "ocr_ms": round(ocr_ms, 1),
            "words": words,
        }
        if want_image:
            # ẢNH GỐC (không xoay) → box_norm cùng không gian → khớp tuyệt đối. User tự xoay app.
            page_obj["image_b64"] = _b64.b64encode(png_bytes).decode("ascii")
        pages.append(page_obj)
    if on_page:
        on_page(len(rendered), len(rendered))
    return {"pages": pages, "total_ms": round((time.perf_counter() - t_all) * 1000, 1)}
