# Product Advisor RAG

Hệ thống tư vấn laptop, điện thoại và máy tính bảng bằng tiếng Việt. PostgreSQL
lưu catalog chuẩn, ChromaDB thực hiện truy xuất ngữ nghĩa và DeepSeek tạo câu
tư vấn chỉ từ những sản phẩm đã được truy xuất.

## Kiến trúc

```text
CSV/website bán lẻ
    → chuẩn hóa và kiểm định
    → PostgreSQL
    → embedding multilingual-e5-small
    → ChromaDB
    → hard filter + semantic retrieval + rerank
    → DeepSeek
```

Hard filter xử lý category, hãng, giá, RAM và bộ nhớ trước khi mô hình ngôn ngữ
tạo câu trả lời. ChromaDB hiện chứa 68 sản phẩm còn hàng. Bộ đánh giá local đạt
30/30 câu filter, 6/6 câu semantic và Precision@3 bằng 94,1%.

## Cấu trúc dự án

```text
DATN/
├── src/product_advisor/
│   ├── catalog/       # schema, chuẩn hóa và kiểm định dữ liệu
│   ├── db/            # kết nối, migration, repository và import/export
│   ├── ingestion/     # thu thập và làm mới dữ liệu FPT Shop
│   ├── rag/           # filter, retrieval, index và evaluation
│   ├── llm/           # prompt và DeepSeek client
│   ├── chat/          # dịch vụ hỏi đáp tương tác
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
DEEPSEEK_MODEL=deepseek-flash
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

Chạy chương trình hỏi đáp:

```powershell
.\.venv\Scripts\python.exe -m product_advisor chat
```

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

Đánh giá retrieval local, không gọi DeepSeek:

```powershell
$env:HF_HUB_OFFLINE='1'
.\.venv\Scripts\python.exe -m product_advisor evaluate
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
