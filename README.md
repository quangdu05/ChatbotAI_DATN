# Product Advisor RAG

Hệ thống tư vấn laptop, điện thoại và máy tính bảng bằng tiếng Việt. PostgreSQL
lưu catalog chuẩn, ChromaDB thực hiện truy xuất ngữ nghĩa và DeepSeek tạo câu
tư vấn chỉ từ những sản phẩm đã được truy xuất.

## Kiến trúc

```text
CSV/website bán lẻ / Trang quản trị tri thức (FastAPI)
    → chuẩn hóa và kiểm định
    → PostgreSQL (catalog + lịch sử hội thoại + tài liệu tư vấn + RBAC/audit v5)
    → embedding multilingual-e5-small
    → ChromaDB (product_catalog + advisory_knowledge, hot-reload)
    → LangGraph StateGraph (contextualize → hard filter / general_advice → DeepSeek ChatOpenAI → rolling summarize)
    → CLI chat / Streamlit Web UI (:8501) / FastAPI Knowledge Admin (:8000)
```

Hard filter xử lý category, hãng, giá, RAM và bộ nhớ trước khi mô hình ngôn ngữ
tạo câu trả lời. PostgreSQL hiện có 103 sản phẩm; ChromaDB chứa 98 sản phẩm còn
hàng (25/11/2026). Bộ đánh giá với nhãn mở rộng theo catalog đạt 30/30 câu
filter, 6/6 câu semantic và Precision@3 bằng 94,1%. Với nhãn cũ, sau nhập là
29/30, 4/6 và 64,7%; xem [đối chiếu trước/sau](docs/evaluation/import-2026-11-25.md).

Giá đứng một mình được hiểu là mức giá mục tiêu với biên ±10%: câu
`laptop nào 30 triệu` chỉ truy xuất laptop từ 27 đến 33 triệu. Các cách nói
`dưới`, `không quá`, `trên`, `ít nhất` và `từ ... đến ...` vẫn dùng đúng cận ghi rõ.

## Cấu trúc dự án

```text
DATN/
├── src/product_advisor/
│   ├── catalog/       # schema, chuẩn hóa và kiểm định dữ liệu
│   ├── db/            # kết nối, migration v5, repository catalog/chat/admin
│   ├── ingestion/     # thu thập và làm mới dữ liệu nhà bán lẻ
│   ├── rag/           # filter, retrieval, ProductCatalogRetriever, KnowledgeRetriever, index & evaluate
│   ├── llm/           # prompt LangChain và client DeepSeek (ChatOpenAI)
│   ├── chat/          # LangGraph StateGraph, ChatSessionStore và CLI chat
│   ├── web/           # giao diện web Streamlit (Chat :8501)
│   ├── admin/         # trang quản trị tri thức FastAPI (RBAC, cẩm nang, đồng bộ tự động :8000)
│   ├── config.py      # đường dẫn và cấu hình dùng chung
│   └── cli.py         # giao diện lệnh thống nhất
├── tests/
│   ├── unit/
│   ├── integration/
│   └── support/
├── docs/
├── data/              # dữ liệu local, không commit
├── chroma_db/         # vector index local, không commit
├── pyproject.toml
└── docker-compose.yml
```

Chi tiết trách nhiệm và chiều phụ thuộc nằm trong
[tài liệu kiến trúc](docs/architecture.md).

## Cài đặt

Yêu cầu Python 3.11 và Docker Desktop nếu sử dụng PostgreSQL local.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

`pyproject.toml` chứa dependency trực tiếp. `requirements.lock` lưu phiên bản
đầy đủ của môi trường đã dùng để phát triển.

Sao chép `.env.example` thành `.env`, sau đó cấu hình:

```dotenv
DEEPSEEK_API_KEY=YOUR_DEEPSEEK_API_KEY
DEEPSEEK_MODEL=deepseek-chat
DEEPSEEK_BASE_URL=https://api.deepseek.com

POSTGRES_DB=rag_products
POSTGRES_USER=rag_user
POSTGRES_PASSWORD=CHANGE_ME_FOR_LOCAL_DEVELOPMENT
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
```

## Giao diện lệnh

```powershell
.\.venv\Scripts\python.exe -m product_advisor --help
```

Chuẩn hóa và kiểm định dữ liệu:

```powershell
.\.venv\Scripts\python.exe -m product_advisor data prepare `
  data\staging\batch.csv data\canonical\batch.csv
.\.venv\Scripts\python.exe -m product_advisor data validate --strict
```

Khởi tạo và quản lý PostgreSQL:

```powershell
docker compose up -d postgres
.\.venv\Scripts\python.exe -m product_advisor db init
.\.venv\Scripts\python.exe -m product_advisor db import data\canonical
.\.venv\Scripts\python.exe -m product_advisor db validate
.\.venv\Scripts\python.exe -m product_advisor db export data\exports\products.csv
```

Làm mới giá và tồn kho theo đúng SKU FPT Shop:

```powershell
.\.venv\Scripts\python.exe -m product_advisor retail refresh `
  data\staging\batch.csv data\canonical\batch.csv --update-staging
```

Thu danh sách ứng viên từ sitemap công khai:

```powershell
.\.venv\Scripts\python.exe -m product_advisor retail collect
```

Xây lại vector index sau khi PostgreSQL đã được kiểm định:

```powershell
.\.venv\Scripts\python.exe -m product_advisor index build
```

Chạy chương trình hỏi đáp nhiều lượt trên terminal:

```powershell
.\.venv\Scripts\python.exe -m product_advisor chat
```

Các lệnh trong phiên `chat`:
- `/new`: tạo cuộc trò chuyện mới.
- `/sessions`: liệt kê các phiên đã lưu.
- `/session <id>`: chuyển sang một phiên cũ và nạp lại lịch sử.
- `/history`: xem lịch sử và tóm tắt ngữ cảnh (nếu có) của phiên hiện tại.
- `exit`: thoát chương trình.

Hệ thống sử dụng LangChain (`ProductCatalogRetriever`, `ChatOpenAI`) và LangGraph
`StateGraph` để xử lý hỏi đáp nhiều lượt: câu hỏi nối tiếp có thể được viết lại
thành `standalone_query` để truy xuất mới (`retrieve_new`) hoặc hỏi sâu/so sánh
trực tiếp trên danh sách sản phẩm vừa truy xuất (`follow_up_products`). Khi hội
thoại vượt quá `6` lượt chưa tóm tắt, nhánh `summarize` thực hiện rolling
summarization các lượt cũ hơn và giữ nguyên `3` lượt gần nhất cùng toàn bộ
lịch sử thô trong PostgreSQL schema v4 (`chat_sessions`, `chat_messages`; tự
động fallback sang RAM nếu PostgreSQL chưa chạy).

Khởi chạy giao diện web Streamlit (trang Chat tư vấn):

```powershell
.\.venv\Scripts\python.exe -m product_advisor web
.\.venv\Scripts\python.exe -m product_advisor web --port 8501 --host 127.0.0.1 --headless
```

Khởi chạy trang Web Quản trị Nội dung Tri thức (FastAPI + Swagger `/docs`):

```powershell
.\.venv\Scripts\python.exe -m product_advisor admin
.\.venv\Scripts\python.exe -m product_advisor admin --port 8000 --host 127.0.0.1
```

Mặc định `db init` tạo tài khoản khởi tạo `admin` / `admin123` (có thể cấu hình qua `ADMIN_BOOTSTRAP_USERNAME` và `ADMIN_BOOTSTRAP_PASSWORD` trong `.env`) cùng 5 bài cẩm nang tư vấn mẫu. Trang quản trị hỗ trợ RBAC 3 vai trò (`admin`, `editor`, `viewer`), nhật ký thao tác `audit_logs`, quản lý Catalog 33 cột, upload cẩm nang `.md`/`.txt`/`.pdf`, duyệt ứng viên staging, import/export CSV và trình lập lịch đồng bộ tự động ChromaDB (hot-reload sang trang Chat).

## Kiểm thử

Unit test không yêu cầu PostgreSQL, ChromaDB thật hoặc kết nối mạng:

```powershell
.\.venv\Scripts\python.exe -m unittest discover `
  -s tests\unit -p "test_*.py" -v
```

Integration test dùng PostgreSQL tạm và ChromaDB hiện có. Test PostgreSQL được
skip với thông báo rõ ràng khi dịch vụ chưa chạy:

```powershell
$env:HF_HUB_OFFLINE='1'
.\.venv\Scripts\python.exe -m unittest discover `
  -s tests\integration -p "test_*.py" -v
```

Đánh giá retrieval local, không gọi LLM:

```powershell
$env:HF_HUB_OFFLINE='1'
.\.venv\Scripts\python.exe -m product_advisor evaluate
.\.venv\Scripts\python.exe -m product_advisor evaluate --qu
.\.venv\Scripts\python.exe -m product_advisor evaluate --ablation
```

Đánh giá End-to-End qua LLM và gộp toàn bộ kết quả vào 1 file duy nhất ([full_evaluation_report.md](docs/evaluation/results/full_evaluation_report.md)):

```powershell
$env:HF_HUB_OFFLINE='1'
.\.venv\Scripts\python.exe -m product_advisor evaluate --e2e --provider default --profile-name nvidia_nemotron --disable-thinking true --delay-seconds 3.0
.\.venv\Scripts\python.exe -m product_advisor evaluate --e2e --provider openrouter --profile-name openrouter_ernie --disable-thinking true --delay-seconds 3.0
.\.venv\Scripts\python.exe -m product_advisor evaluate --merge data/logs/evaluation/e2e_nvidia_nemotron.json data/logs/evaluation/e2e_openrouter_ernie.json --ablation-json data/logs/evaluation/retrieval_ablation.json --output docs/evaluation/results/full_evaluation_report.md
```

## Tài liệu

- [Kiến trúc tổng thể](docs/architecture.md)
- [Schema dữ liệu](docs/data/schema.md)
- [Nguồn dữ liệu](docs/data/sources.md)
- [Bộ đánh giá RAG](docs/evaluation/rag.md)
- [Trạng thái dự án](docs/project/status.md)
- [Kế hoạch hoàn thiện](docs/project/completion-plan.md)
- [Tài liệu bàn giao](docs/project/handoff.md)

`data/`, `chroma_db/` và `.env` là dữ liệu local và không được đưa lên Git.

## Crawl đa nhà bán theo lịch

Schema PostgreSQL v3 lưu nhiều offer cho cùng một sản phẩm. View canonical 33
cột tự chọn offer còn hàng có giá thấp nhất, vì vậy retrieval và CSV cũ vẫn
tương thích. Ba nguồn được hỗ trợ là `fpt`, `tgdd` và `cellphones`.

```powershell
# Khám phá ứng viên; dữ liệu chỉ vào staging
.\.venv\Scripts\python.exe -m product_advisor retail collect --retailer all

# Xem và gắn trạng thái duyệt, không tự import vào canonical
.\.venv\Scripts\python.exe -m product_advisor retail review `
  data\staging\retail\cellphones_candidates.json

# Chạy workflow dùng cho lịch tự động
.\.venv\Scripts\python.exe -m product_advisor retail run discovery --retailer all
.\.venv\Scripts\python.exe -m product_advisor retail run refresh `
  --retailer all --rebuild-index

# Kiểm tra độ phủ theo các phân khúc giá đã chốt
.\.venv\Scripts\python.exe -m product_advisor retail coverage

# Đối chiếu ứng viên với catalog và tạo shortlist cần duyệt
.\.venv\Scripts\python.exe -m product_advisor retail promote

# Nguồn hãng đã đối chiếu được lưu riêng; chạy lại promote để áp bằng chứng
# vào toàn bộ hàng đợi. Trạng thái verified vẫn chỉ là chờ người dùng duyệt.
# data\staging\retail\promotion_source_evidence.csv
# data\staging\retail\promotion_review_queue.csv
# data\staging\retail\promotion_ready_for_approval.csv

# Sau khi người dùng xác nhận toàn bộ danh sách ready là đúng, duyệt theo lô:
.\.venv\Scripts\python.exe -m product_advisor retail review `
  data\staging\retail\promotion_ready_for_approval.csv --set approved

# Tạo draft canonical 33 cột và báo cáo các thông số còn thiếu:
.\.venv\Scripts\python.exe -m product_advisor retail normalize

# Bảng thông số hãng đã duyệt được áp theo retailer/SKU, không sửa trực tiếp draft:
# data\staging\retail\approved_spec_enrichment.csv
# Có thể chỉ định bảng khác bằng --spec-enrichment <file.csv>.
# Lần chạy sau giữ ID từ draft hiện có; không xóa draft khi còn ứng viên chờ.
# Đủ trường chưa đồng nghĩa đủ nội dung tư vấn; chỉ nhập batch đã biên soạn.

# Mở promotion_review_queue.csv để duyệt toàn bộ ứng viên theo mức ưu tiên;
# lệnh promote không tự gắn approved.

# Cài lịch 02:00, 08:00 và 20:00 bằng Windows Task Scheduler
.\scripts\install-crawl-tasks.ps1
```

Máy phải bật và PostgreSQL phải sẵn sàng. Scheduled Tasks dùng
`StartWhenAvailable`, không chạy chồng hai instance. Mỗi lần chạy được ghi vào
`crawl_runs`; lỗi từng URL nằm trong `crawl_errors`.
