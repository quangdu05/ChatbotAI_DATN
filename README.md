# RAG Chatbot tư vấn sản phẩm

Đồ án xây dựng chatbot tư vấn laptop, điện thoại và tablet bằng tiếng Việt, sử dụng **Retrieval-Augmented Generation (RAG)**.

Chương trình tìm sản phẩm phù hợp trong dữ liệu có sẵn trước, sau đó dùng Gemini để tạo câu tư vấn. Cách làm này giúp hạn chế việc mô hình tự bịa tên, giá hoặc cấu hình sản phẩm.

## Luồng hoạt động

```text
Câu hỏi người dùng
    -> tách điều kiện loại sản phẩm và giá
    -> đọc vector index được xây từ SQLite
    -> ChromaDB lọc và tìm tối đa 3 sản phẩm gần nghĩa nhất
    -> Gemini viết câu tư vấn từ các sản phẩm đã tìm được
    -> hiển thị kết quả trên terminal
```

Filter cứng luôn chạy trước Gemini. Vì vậy, Gemini không phải thành phần quyết định sản phẩm có đúng loại và đúng giới hạn giá hay không.

## Chức năng hiện có

- Tư vấn hai nhóm sản phẩm: laptop và smartphone.
- Hiểu điều kiện giá `<`, `<=`, `>` và `>=`.
- Lọc theo 19 hãng đang có trong dữ liệu, không phân biệt chữ hoa/thường.
- Lọc khoảng giá inclusive như `từ 10 đến 15 triệu`.
- Lọc RAM chính xác với `RAM 16GB` hoặc `16GB RAM`.
- Lọc bộ nhớ chính xác với `SSD 512GB`, `512GB SSD` hoặc `bộ nhớ 256GB`; `1TB` được đổi thành `1024GB`.
- Hỗ trợ một số cách hỏi có dấu và không dấu, ví dụ:
  - `laptop dưới 15 triệu`
  - `laptop không quá 10 triệu`
  - `điện thoại trên 20 triệu`
  - `dien thoai tren 20 trieu`
- Tìm kiếm ngữ nghĩa bằng embedding tiếng Việt.
- Lưu vector trong ChromaDB để không phải index lại sau mỗi lần chạy.
- Lưu dữ liệu sản phẩm có cấu trúc và lịch sử giá/tồn kho trong SQLite.
- Dùng Gemini để giải thích ngắn gọn lý do đề xuất.
- Không gọi Gemini khi không tìm thấy sản phẩm.
- Cache câu trả lời trong cùng một phiên chạy để giảm số request API.
- Mở rộng truy vấn về pin bằng từ khóa tiếng Anh để khớp dữ liệu sản phẩm hiện tại.
- Có test tự động và bộ 30 câu hỏi đánh giá RAG.

## Công nghệ sử dụng

- Python 3.11
- SQLite (thư viện `sqlite3` có sẵn trong Python)
- ChromaDB
- Sentence Transformers
- Embedding model `intfloat/multilingual-e5-small`
- Gemini API với model mặc định `gemini-3.5-flash`
- `python-dotenv`

## Cấu trúc chính

```text
DATN/
├── data/                       # SQLite, CSV nhập/xuất và backup; không đưa lên Git
│   └── products.db             # Nguồn dữ liệu sản phẩm chính
├── chroma_db/                  # Vector index được tái tạo từ SQLite
├── source/
│   ├── database.py             # Khởi tạo, import, validate và export SQLite
│   ├── build_index.py          # Đọc SQLite và xây lại ChromaDB
│   ├── query.py                # Filter, retrieval và gọi Gemini
│   ├── test_filters.py         # Test tự động, không gọi API thật
│   └── evaluate_rag.py         # Chạy 30 câu đánh giá local
├── .env.example                # Mẫu cấu hình Gemini
├── BO_DANH_GIA_RAG.md          # Bộ câu hỏi và kết quả đánh giá
├── TIEN_DO_DO_AN.md            # Tiến độ và hướng phát triển
└── README.md
```

`source/app.py` là entrypoint tương thích và chuyển thẳng sang `source/query.py`;
nó không còn đọc CSV hoặc tự ghi ChromaDB.

## Cài đặt trên Windows

Mở PowerShell tại thư mục dự án.

### 1. Tạo và kích hoạt môi trường ảo

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Nếu PowerShell chặn script kích hoạt, vẫn có thể dùng trực tiếp `.\.venv\Scripts\python.exe` trong các lệnh phía dưới.

### 2. Cài thư viện

```powershell
python -m pip install chromadb sentence-transformers langchain-core python-dotenv google-genai
```

### 3. Cấu hình Gemini

Sao chép file cấu hình mẫu:

```powershell
Copy-Item .env.example .env
```

Mở `.env` và thay giá trị mẫu bằng API key của bạn:

```dotenv
GEMINI_API_KEY=YOUR_GEMINI_API_KEY
GEMINI_MODEL=gemini-3.5-flash
```

Không chia sẻ hoặc commit file `.env`. File này đã được thêm vào `.gitignore`.

## Chuẩn bị dữ liệu, SQLite và ChromaDB

Đặt CSV đã xác minh vào `data/canonical/`, sau đó nhập vào SQLite. SQLite là
nguồn chính; CSV chỉ dùng để nhập, xuất backup và bàn giao.

Kiểm tra canonical data trước khi build:

```powershell
.\.venv\Scripts\python.exe -m source.validate_data --strict
```

Giá được kiểm tra tối đa 30 ngày và tồn kho tối đa 7 ngày. Với batch dùng giá
FPT Shop, làm mới đúng SKU bằng:

```powershell
.\.venv\Scripts\python.exe -m source.refresh_retail_data `
  data\staging\ten_batch.csv data\canonical\ten_batch.csv --update-staging
```

Tạo SQLite và import toàn bộ canonical hiện tại:

```powershell
.\.venv\Scripts\python.exe -m source.database init
.\.venv\Scripts\python.exe -m source.database import-canonical data\canonical
.\.venv\Scripts\python.exe -m source.database validate
```

Import chạy trong một transaction: một dòng lỗi sẽ khiến cả batch bị rollback.
Mỗi thay đổi giá hoặc tồn kho được lưu trong `price_availability_history`;
import lại dữ liệu không đổi không tạo snapshot trùng.

Xuất CSV backup từ SQLite:

```powershell
.\.venv\Scripts\python.exe -m source.database export data\exports\products.csv
```

Tạo ChromaDB lần đầu hoặc xây lại sau khi dữ liệu thay đổi:

```powershell
.\.venv\Scripts\python.exe source\build_index.py
```

`build_index.py` kiểm định toàn bộ bảng `products` và chỉ index sản phẩm
`in_stock`. Không cần chạy lệnh này mỗi lần hỏi; chỉ rebuild sau khi SQLite đã
được cập nhật, validate và kiểm thử thành công.

## Chạy chương trình

```powershell
.\.venv\Scripts\python.exe source\query.py
```

Ví dụ câu hỏi:

```text
laptop cho sinh viên dưới 15 triệu
điện thoại trên 20 triệu
smartphone trên 30 triệu
```

Gõ `exit` để thoát.

## Request Gemini

- Chỉ khởi động chương trình: **0 request**.
- Một câu hỏi mới có sản phẩm phù hợp: thường **1 request**.
- Câu hỏi không có sản phẩm phù hợp: **0 request**.
- Hỏi lại đúng câu trong cùng phiên chạy: **0 request** nhờ cache.
- Cache hiện chưa được lưu sau khi tắt chương trình.

Không nên chạy hàng loạt câu hỏi qua Gemini khi tài khoản có quota thấp.

## Kiểm thử không tốn API

Chạy toàn bộ test tự động:

```powershell
$env:HF_HUB_OFFLINE='1'
.\.venv\Scripts\python.exe -m unittest discover -s source -p "test_*.py" -v
```

Các test Gemini sử dụng mock, không gửi request thật.

Chạy bộ 30 câu đánh giá filter và retrieval:

```powershell
$env:HF_HUB_OFFLINE='1'
.\.venv\Scripts\python.exe -m source.evaluate_rag
```

Kết quả gần nhất:

- Test tự động: **89/89 đạt** (bao gồm filter, retrieval, Gemini mock, schema,
  SQLite, collector, tồn kho và CLI Windows).
- Đánh giá filter và khả dụng local: **30/30 câu đạt**.
- Retrieval semantic top 3: **6/6 câu đạt**, Precision@3 **77,8%**.
- Số request Gemini dùng cho lần đánh giá local: **0**.

Chi tiết nằm trong [Bộ đánh giá RAG](BO_DANH_GIA_RAG.md).

## Giới hạn hiện tại

- Filter hỗ trợ loại sản phẩm, hãng, giá, RAM và bộ nhớ.
- RAM và bộ nhớ mới hỗ trợ giá trị chính xác; chưa hỗ trợ `<`, `<=`, `>` hoặc `>=`.
- Một con số như `16GB` đứng riêng sẽ không được đoán là RAM hay bộ nhớ.
- Chưa có giao diện web và lịch sử hội thoại.
- Chất lượng lời tư vấn Gemini vẫn cần được đánh giá thủ công theo từng đợt nhỏ.
- Dữ liệu schema 2.2 đang ở **69/100 sản phẩm đã xác minh**: 25 laptop,
  26 smartphone và 18 tablet. Trong đó 64 sản phẩm còn hàng được phép index;
  5 laptop hết hàng được giữ để truy vết nhưng không được phục vụ.
- SQLite hiện có 69 sản phẩm và 69 snapshot giá/tồn kho; strict validator đạt
  69/69, export khớp 69 dòng và loader tạo đúng 64 document `in_stock`.
- ChromaDB hiện vẫn dùng bộ legacy 50 sản phẩm. Chưa rebuild cho đến khi dữ liệu
  mới đủ 100 sản phẩm và vượt toàn bộ cổng chất lượng.

## Hướng phát triển

1. Thêm chế độ chỉ tìm kiếm local, không gọi Gemini.
2. Đánh giá câu trả lời Gemini theo từng đợt nhỏ để tiết kiệm quota.
3. Đánh giá câu trả lời Gemini theo từng đợt nhỏ trước khi mở rộng thêm filter.
4. Mở rộng nguồn dữ liệu ngoài CSV.
5. Xây dựng giao diện và lưu lịch sử hội thoại sau khi phần RAG ổn định.

Xem trạng thái chi tiết tại [Tiến độ đồ án](TIEN_DO_DO_AN.md).

Schema bắt buộc, quy tắc nguồn và cách audit dữ liệu nằm tại
[Schema dữ liệu sản phẩm](DATA_SCHEMA.md).

URL và ngày xác minh của dữ liệu mới được ghi tại
[Nhật ký nguồn dữ liệu](DATA_SOURCES.md).
