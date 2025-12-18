# PoC: Ollama (Qwen2.5 3B + bge-m3) + Qdrant (Vector DB)

Mục tiêu: host local inference cho LLM (Qwen2.5 3B) + embedding (bge-m3) bằng **Ollama**, lưu vectors vào **Qdrant**, và test end-to-end (embed → index → search → RAG).

## Yêu cầu

- Windows 10/11
- Python 3.10+ (khuyến nghị 3.11)
- Ollama đã cài và đã pull model:
  - `qwen2.5:3b` (LLM)
  - `bge-m3` (embedding)
- Qdrant:
  - **Option A (không cần Docker)**: Qdrant local mode (embedded) qua `qdrant-client`
  - **Option B**: Qdrant server (Docker)
  - **Option C**: Qdrant Cloud (khuyến nghị cho production)

## Quickstart (chạy ngay)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

.\.venv\Scripts\python.exe .\scripts\01_smoke_ollama.py
```

## 1) Tạo venv + cài dependencies

Chạy trong PowerShell tại root repo:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2) Chạy Qdrant local (Docker)

Nếu bạn có Docker Desktop:

```powershell
docker run --rm -p 6333:6333 -p 6334:6334 `
  -v ${PWD}\qdrant_storage:/qdrant/storage `
  qdrant/qdrant:latest
```

Mặc định Qdrant REST API: `http://localhost:6333`

### Không có Docker? (Qdrant local mode)

Bạn vẫn test được “Qdrant vector DB” mà không cần server, bằng **local mode** của `qdrant-client` (lưu on-disk trong thư mục `qdrant_local/`):

```powershell
$env:QDRANT_MODE="local"
$env:QDRANT_PATH="qdrant_local"
```

## 3) Smoke test Ollama (LLM + Embedding)

```powershell
.\.venv\Scripts\python.exe .\scripts\01_smoke_ollama.py
```

Nếu OK bạn sẽ thấy:
- LLM trả về một câu trả lời
- Embedding trả về vector (in ra dimension + 3 số đầu)

## 4) Index dữ liệu vào Qdrant

```powershell
.\.venv\Scripts\python.exe .\scripts\02_index_qdrant.py
```

Script sẽ:
- tạo collection `demo_docs` với vector size đúng theo embedding model
- embed 1 vài documents mẫu
- upsert vào Qdrant

## 5) Search + RAG với Qwen2.5 3B

```powershell
.\.venv\Scripts\python.exe .\scripts\03_rag_chat.py "Qdrant dùng để làm gì?" --k 3
```

## 6) Index thư mục CSV (documents của bạn)

Bạn có thể ingest một folder chứa nhiều file `.csv` (mỗi row → text → chunk → embed → upsert).

### (A) Không có Docker: Qdrant local mode

```powershell
$env:QDRANT_MODE="local"
$env:QDRANT_PATH="qdrant_local"
.\.venv\Scripts\python.exe .\scripts\04_index_csv_folder.py "D:\path\to\your\csv_folder" --collection products_all --recreate
```

### (B) Có Qdrant server: remote mode

```powershell
$env:QDRANT_MODE="remote"
$env:QDRANT_URL="http://localhost:6333"
.\.venv\Scripts\python.exe .\scripts\04_index_csv_folder.py "D:\path\to\your\csv_folder" --collection products_all --recreate
```

### Qdrant Cloud (endpoint của bạn)

Qdrant Cloud thường cần API key:

```powershell
$env:QDRANT_MODE="remote"
$env:QDRANT_URL="https://df829542-797e-4e7d-8ce0-b0b41b0f50cd.us-east4-0.gcp.cloud.qdrant.io"
$env:QDRANT_API_KEY="YOUR_QDRANT_API_KEY"
.\.venv\Scripts\python.exe .\scripts\04_index_csv_folder.py .\datasource --glob "products*.csv" --collection products_all --recreate
```

### Lỗi SSL `CERTIFICATE_VERIFY_FAILED` (mạng công ty / proxy)

Nếu bạn gặp lỗi kiểu:
`qdrant_client.http.exceptions.ResponseHandlingException: [SSL: CERTIFICATE_VERIFY_FAILED] ... self-signed certificate`

Thường là do mạng công ty/proxy “chèn” chứng chỉ. Cách xử lý chuẩn là export CA cert ra file `.pem/.crt` và cấu hình Python tin chứng chỉ đó, ví dụ:

```powershell
$env:SSL_CERT_FILE="C:\path\to\company_root_ca.pem"
```

### Tuỳ chọn hữu ích

- Giới hạn để test nhanh:

```powershell
.\.venv\Scripts\python.exe .\scripts\04_index_csv_folder.py "D:\csvs" --max-files 1 --max-rows-per-file 50
```

- CSV của bạn dùng dấu `;`? (thường gặp)

Script mặc định delimiter là `;`. Nếu CSV dùng dấu khác:

```powershell
.\.venv\Scripts\python.exe .\scripts\04_index_csv_folder.py "D:\csvs" --delimiter ","
```

- Tự sniff delimiter:

```powershell
.\.venv\Scripts\python.exe .\scripts\04_index_csv_folder.py "D:\csvs" --delimiter auto
```

- Re-index từ đầu (xoá collection và tạo lại):

```powershell
.\.venv\Scripts\python.exe .\scripts\04_index_csv_folder.py "D:\csvs" --recreate
```

- Re-run an toàn (không nhân bản points): bỏ `--recreate`

Script dùng UUID ổn định theo `file + row + chunk`, nên chạy lại sẽ upsert đè lên cùng point id (không duplicate).

- Đổi collection:

```powershell
.\.venv\Scripts\python.exe .\scripts\04_index_csv_folder.py "D:\csvs" --collection my_csv_collection
```

## Cấu hình (tuỳ chọn)

Tạo file `.env` (hoặc dùng biến môi trường).
Lưu ý: một số IDE (như Cursor) có thể ẩn `.env` khỏi tree, nhưng file vẫn tồn tại trên disk và `python-dotenv` vẫn load được.

```dotenv
OLLAMA_HOST=http://localhost:11434
OLLAMA_LLM_MODEL=qwen2.5:3b
OLLAMA_EMBED_MODEL=bge-m3
QDRANT_MODE=remote

# Qdrant remote/cloud
QDRANT_URL=https://<your-cluster>.<region>.cloud.qdrant.io
QDRANT_API_KEY=<your_api_key>
QDRANT_COLLECTION=products_all

# Qdrant local mode (only if QDRANT_MODE=local)
QDRANT_PATH=qdrant_local
```


