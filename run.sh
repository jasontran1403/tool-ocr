#!/usr/bin/env bash
# Chạy PaddleOCR service trên Mac mini M4.
# Lần đầu: tạo venv + cài thư viện. Các lần sau chỉ bật server.
# chmod +x run.sh && ./run.sh
set -e
cd "$(dirname "$0")"

# 1 luồng → tránh segfault Paddle trên Apple Silicon
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       VECLIB_MAXIMUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE FLAGS_use_mkldnn=0

export OCR_PORT="${OCR_PORT:-8077}"
# AWB scan hay xoay 90° → để BẬT doc-orient (mặc định đã bật trong code).
# export PADDLE_DOC_ORIENT=1
# export PADDLE_TIER=small   # nếu medium bị segfault, hạ bậc
# export OCR_OPEN_BROWSER=0  # không tự mở trình duyệt

if [ ! -d ".venv" ]; then
  echo "== Tạo virtualenv + cài thư viện (lần đầu, hơi lâu) =="
  python3 -m venv .venv
  source .venv/bin/activate
  python -m pip install -U pip
  pip install -r requirements.txt
else
  source .venv/bin/activate
fi

echo "== Service chạy ở http://0.0.0.0:${OCR_PORT}  (BE gọi http://192.168.100.79:${OCR_PORT}/ocr) =="
exec uvicorn app:app --host 0.0.0.0 --port "${OCR_PORT}" --workers 1
