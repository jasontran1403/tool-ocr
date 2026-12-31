# PaddleOCR Service (tool tờ khai hải quan)

Chuyển `pdf-extractor` thành **API service**: BE gửi file → OCR **tuần tự theo queue** →
trả về **text + tọa độ** gom theo folder/file. Có trang tiến trình + kéo-thả.

AI model giờ **chỉ trả giá trị trích xuất** (không trả tọa độ); service này trả **data + tọa độ**;
Java dùng tọa độ để "boxing" đúng vùng (và lọc trùng theo label/vùng lân cận).

## 1. Chạy trên Mac mini M4

```bash
cd ocr_service
chmod +x run.sh
./run.sh
```

Lần đầu tự tạo `.venv` + cài thư viện (tải model PP-OCRv6 lần đầu hơi lâu).
Service chạy ở `http://0.0.0.0:8077` → BE gọi `http://192.168.100.79:8077`.
Mở sẵn trang tiến trình ở `http://localhost:8077/`.

> Nếu `PP-OCRv6_medium` segfault trên máy: `PADDLE_TIER=small ./run.sh`.
> Model v5 nhẹ hơn: `PADDLE_VER=v5 ./run.sh`.

### Biến môi trường
| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `OCR_PORT` | 8077 | cổng service |
| `PADDLE_VER` | v6 | v6 (mạnh) / v5 (nhẹ) |
| `PADDLE_TIER` | medium | tiny / small / medium (chỉ v6) |
| `PADDLE_RENDER_SCALE` | 2 | 2 ≈ 144 DPI; tăng 3 cho scan chữ nhỏ |
| `PADDLE_DOC_ORIENT` | 1 (bật) | tự xoay trang scan 90/180/270 (AWB), box map về ảnh gốc |
| `PADDLE_TEXTLINE` | 0 | xoay từng dòng — TẮT để không tách/đảo dãy số ngang |
| `OCR_OPEN_BROWSER` | 1 | tự mở trang tiến trình khi khởi động |

## 2. API cho Backend

### `POST /ocr`  (multipart/form-data)
- `files`: nhiều part. Để service biết folder, **đặt filename part = `"<folder>/<tên file>"`**
  (vd `LG26122109/awb.pdf`). File không có `/` sẽ thuộc form field `folder` (mặc định `default`).
- Gửi **tất cả file của folder** trong 1 request (NK: thông báo hàng đến + invoice + awb; XK: invoice).
- `.docx` KHÔNG OCR trực tiếp → **BE convert sang PDF trước khi gửi** (BE đã có `PdfConversionService`).
- Mặc định **BLOCKING**: BE đợi đến khi OCR xong hết → nhận **1 JSON đầy đủ**.
  BE nên đặt read-timeout rộng (vài phút). Thêm `?async=1` để nhận `{job_id}` rồi poll `GET /ocr/{job_id}`.

Ví dụ (curl):
```bash
curl -F "files=@awb.pdf;filename=LG26122109/awb.pdf" \
     -F "files=@invoice.pdf;filename=LG26122109/invoice.pdf" \
     http://192.168.100.79:8077/ocr
```

### Response
```jsonc
{
  "id": "ab12cd34ef56",
  "status": "done",
  "n_files": 2,
  "files": [ {"folder":"LG26122109","name":"awb.pdf","status":"done","n_pages":1,"words":214,"ms":5234.1} ],
  "result": {
    "model": {"det_model":"PP-OCRv6_medium_det","render_scale":2.0,"render_dpi":144.0,"doc_orient":true},
    "folders": {
      "LG26122109": {
        "files": {
          "awb.pdf": {
            "total_ms": 5234.1,
            "pages": [
              {
                "page": 1, "width": 1700, "height": 2338, "render_ms": 40.2, "ocr_ms": 5180.0,
                "words": [
                  {
                    "id": 0, "text": "WAYBILL 13 9740 7631", "score": 0.985,
                    "polygon": [[x,y],[x,y],[x,y],[x,y]],   // 4 điểm, pixel ảnh render
                    "box": [x0,y0,x1,y1],                    // axis-aligned, pixel
                    "box_norm": [0.52,0.73,0.78,0.76],       // 0..1  ← Java dùng cái này
                    "cx": 0.65, "cy": 0.745                   // tâm 0..1
                  }
                ]
              }
            ]
          }
        }
      }
    }
  }
}
```

### Tọa độ dùng thế nào ở Java
`box_norm` / `cx,cy` là **0..1** theo ảnh render → **không phụ thuộc DPI**. Java nhân với
kích thước ảnh preview 150 DPI của chính nó là ra bbox khớp. Lưu cả `result` vào cột
`awb_ocr_json` (hoặc chung `ocr_json`) của invoice; reconcile dựng `OcrWordIndex` từ đây rồi
dò giá trị như `PdfWordIndex`.

### Lọc giá trị TRÙNG (quan trọng)
Service trả **mọi dòng OCR**; việc chọn đúng là của Java theo **vùng/label lân cận**.
Ví dụ "Số kiện = 2": tìm dòng `2` có `box` gần cụm label `Total Packages` + `BOX`
(so khoảng cách tâm), bỏ các số `2` ở nơi khác. (Đây là lớp matching Java sẽ viết ở bước sau.)

## 3. Trang tiến trình
`http://localhost:8077/` — xem queue, từng job/file (trang, số vùng, thời gian, lỗi),
xem JSON kết quả, và **kéo-thả PDF/ảnh** để OCR thử ngay.

## 4. Luồng BE (gợi ý)
WORKER bấm "Trích xuất data" → BE chạy song song:
- 1–2 thread gọi **Anthropic Batches** (NK/XK) — chỉ lấy **giá trị**.
- 1 thread gọi **`POST /ocr`** service này với toàn bộ file các folder — lấy **tọa độ**.

Gộp: giá trị (AI) + tọa độ (OCR) → reconcile boxing.
