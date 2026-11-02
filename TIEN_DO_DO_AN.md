# Tiến độ đồ án RAG tư vấn sản phẩm

## 1. Mục tiêu đồ án

Xây dựng chatbot tư vấn sản phẩm bằng tiếng Việt theo hướng **RAG**
(*Retrieval-Augmented Generation*). Hệ thống trả lời dựa trên dữ liệu sản phẩm có sẵn thay vì để mô hình ngôn ngữ tự bịa thông tin.

Luồng hoạt động dự kiến:

```text
Câu hỏi người dùng
        ↓
Tách điều kiện lọc (loại sản phẩm, giá)
        ↓
ChromaDB truy xuất sản phẩm phù hợp theo filter + ngữ nghĩa
        ↓
LLM tạo câu tư vấn từ các sản phẩm đã truy xuất
        ↓
Câu trả lời tiếng Việt
```

## 2. Dữ liệu hiện có

- Nguồn dữ liệu hiện tại: file CSV trong thư mục `data/`.
- Nhóm sản phẩm: `laptop` và `smartphone`.
- Các thông tin chính đã được lưu: hãng, model, giá và mô tả/cấu hình sản phẩm.
- Khi dữ liệu thay đổi, chạy `source/build_index.py` để tạo lại ChromaDB.

## 3. Những phần đã hoàn thành

### 3.1. Chuẩn bị Vector Database

- Đã dùng ChromaDB để lưu dữ liệu sản phẩm và vector embedding.
- Đã dùng embedding model `intfloat/multilingual-e5-small`, hỗ trợ tiếng Việt.
- Vector database được lưu tại `chroma_db/`, nên không cần nạp lại CSV mỗi lần đặt câu hỏi.
- `source/query.py` chỉ mở ChromaDB hiện có để tìm kiếm.

### 3.2. Lọc dữ liệu trước khi tìm kiếm ngữ nghĩa

Đã xây dựng hàm `extract_filter()` trong `source/query.py` để tách điều kiện
cứng từ câu hỏi trước khi truy xuất:

- Loại sản phẩm: laptop hoặc smartphone.
- Giá với bốn toán tử riêng biệt: `<`, `<=`, `>`, `>=`.
- Hỗ trợ tiếng Việt có dấu và không dấu, ví dụ:
  - `laptop dưới 15 triệu`
  - `laptop không quá 10 triệu`
  - `điện thoại trên 20 triệu`
  - `dien thoai tren 20 trieu`

Ví dụ, câu hỏi `điện thoại trên 20 triệu` tạo điều kiện:

```python
{
    "$and": [
        {"category": {"$eq": "smartphone"}},
        {"price_vnd": {"$gt": 20_000_000}},
    ]
}
```

Filter được gửi trực tiếp cho ChromaDB. Sau đó embedding chỉ xếp hạng những
sản phẩm đã đúng loại và đúng mức giá, nên không bị lẫn laptop hoặc sản phẩm
giá thấp.

### 3.3. Kiểm thử filter tự động

- Đã có file `source/test_filters.py`.
- Đã kiểm tra các câu hỏi về laptop, smartphone, giới hạn giá, không có kết
  quả và câu không dấu.
- Kết quả gần nhất: **13/13 test đạt**.

Chạy lại kiểm thử bằng lệnh PowerShell:

```powershell
.\.venv\Scripts\python.exe -m unittest source.test_filters -v
```

## 4. Hiện đang ở đâu?

Phần **truy xuất dữ liệu (Retrieval)** đã hoạt động ở mức cơ bản và filter giá/
loại sản phẩm đã được kiểm thử. Hiện chương trình đang in trực tiếp danh sách
sản phẩm tìm được trên terminal.

Đồ án đang chuẩn bị chuyển sang bước **tích hợp LLM** để biến danh sách này
thành câu trả lời tư vấn tự nhiên, ví dụ giải thích sản phẩm nào phù hợp sinh
viên và lý do lựa chọn.

## 5. Bước tiếp theo

1. Chọn LLM để tích hợp; phương án phù hợp hiện tại là Gemini API vì máy không
   cần chạy LLM nặng cục bộ.
2. Tạo API key và lưu vào file `.env`; không ghi API key trực tiếp vào mã nguồn.
3. Cài SDK của nhà cung cấp LLM.
4. Trong `source/query.py`, gửi cho LLM:
   - câu hỏi gốc của người dùng;
   - các sản phẩm ChromaDB đã lọc và truy xuất;
   - hướng dẫn chỉ dùng dữ liệu được cung cấp, không bịa giá/cấu hình.
5. Bổ sung bộ câu hỏi đánh giá RAG để đo tỷ lệ trả lời đúng và làm báo cáo đồ án.

## 6. Lưu ý quan trọng

- Không chạy `source/app.py` cho luồng hỏi đáp hiện tại vì file này có thể nạp
  lại dữ liệu cũ vào ChromaDB.
- Chỉ chạy `source/build_index.py` khi CSV hoặc dữ liệu nguồn đã thay đổi.
- Khi hỏi sản phẩm, chạy `source/query.py`.
- LLM không thay thế filter: filter bảo đảm điều kiện cứng; LLM chỉ diễn đạt
  câu trả lời dựa trên kết quả đã đúng điều kiện.
