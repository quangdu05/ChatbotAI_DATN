# TIẾN ĐỘ ĐỒ ÁN RAG TƯ VẤN SẢN PHẨM

> Cập nhật gần nhất: 03/11/2026

## 1. Mục tiêu

Xây dựng chương trình tư vấn laptop và điện thoại bằng tiếng Việt theo mô hình RAG.

Luồng xử lý hiện tại:

```text
Câu hỏi của người dùng
    -> tách điều kiện loại sản phẩm và giá
    -> ChromaDB tìm tối đa 3 sản phẩm phù hợp
    -> Gemini chỉ dùng các sản phẩm đó để viết câu tư vấn
    -> in kết quả trên terminal
```

Filter cứng quyết định loại sản phẩm và giới hạn giá. Gemini chỉ viết câu trả lời, không được tự sửa filter hoặc bịa thông tin sản phẩm.

## 2. Công nghệ đang dùng

- Python 3.11 trong môi trường `.venv`.
- Dữ liệu nguồn: `data/datasets all.csv`.
- Vector database: ChromaDB lưu trong `chroma_db/`.
- Embedding: `intfloat/multilingual-e5-small`.
- LLM: Gemini, model mặc định `gemini-3.5-flash`.
- Cấu hình bí mật: `.env`; file mẫu: `.env.example`.

## 3. Phần đã hoàn thành

### Dữ liệu và ChromaDB

- Đã đưa 50 sản phẩm vào collection `product_catalog`: 25 laptop và 25 smartphone.
- ChromaDB được lưu lâu dài, nên hỏi lại không cần nạp CSV và tạo embedding cho toàn bộ sản phẩm.
- Chỉ chạy lại `source/build_index.py` khi dữ liệu nguồn thay đổi.

### Filter

Hàm `extract_filter()` trong `source/query.py` hiện hỗ trợ:

- Loại sản phẩm: `laptop` và `smartphone`/`điện thoại`.
- Giá với bốn toán tử riêng: `<`, `<=`, `>` và `>=`.
- Câu tiếng Việt có dấu và không dấu.

Ví dụ: `điện thoại trên 20 triệu` được đổi thành điều kiện smartphone có giá lớn hơn 20.000.000 VND. Filter được áp dụng trước tìm kiếm ngữ nghĩa nên kết quả không được sai loại hoặc vượt giới hạn giá.

### Gemini

- Đã đọc `GEMINI_API_KEY` và `GEMINI_MODEL` từ `.env` bằng `python-dotenv`.
- Đã kết nối thành công với `gemini-3.5-flash`.
- Gemini nhận câu hỏi và tối đa 3 sản phẩm do ChromaDB truy xuất.
- Prompt yêu cầu chỉ dùng dữ liệu được cung cấp, không bịa tên, giá hoặc cấu hình.
- Nếu không có sản phẩm, chương trình báo không tìm thấy và không gọi Gemini.
- Nếu thiếu key hoặc API lỗi, danh sách sản phẩm vẫn được in ra.
- Có cache trong bộ nhớ: hỏi lại đúng câu trong cùng một lần chạy thì không gọi API lần nữa. Cache mất khi tắt chương trình.

### Kiểm thử

- `source/test_filters.py` có 19 test cho filter, dữ liệu thật trong ChromaDB, prompt, lỗi API và cache.
- Các test Gemini đều dùng mock, không gửi request thật.
- `source/evaluate_rag.py` chạy bộ 30 câu trong `BO_DANH_GIA_RAG.md` bằng embedding và ChromaDB, không gọi Gemini.
- Kết quả gần nhất: 19/19 test tự động đạt và 30/30 câu đánh giá local đạt.
- Chưa chạy Gemini cho toàn bộ 30 câu vì 20 câu có kết quả sẽ tốn 20 request API.
- Người dùng đã thử thủ công một câu dưới 20 triệu; filter và câu tư vấn Gemini đều đúng.

## 4. Cách chạy

Chạy từ thư mục gốc `E:\DATN` bằng PowerShell.

### Hỏi đáp có dùng Gemini

```powershell
.\.venv\Scripts\python.exe source\query.py
```

- Khởi động chương trình chưa tốn request Gemini.
- Mỗi câu hỏi mới có sản phẩm phù hợp thường tốn 1 request.
- Câu không có sản phẩm tốn 0 request.
- Hỏi lại đúng câu trong cùng phiên chạy tốn 0 request nhờ cache.
- Gõ `exit` để thoát.

### Chạy test tự động, không tốn API

```powershell
.\.venv\Scripts\python.exe -m unittest source.test_filters -v
```

### Đánh giá 30 câu local, không tốn API

```powershell
$env:HF_HUB_OFFLINE='1'
.\.venv\Scripts\python.exe -m source.evaluate_rag
```

## 5. File quan trọng

- `source/query.py`: filter, truy xuất ChromaDB, tạo prompt và gọi Gemini.
- `source/build_index.py`: đọc CSV và xây dựng lại ChromaDB.
- `source/test_filters.py`: test tự động, không gọi API thật.
- `source/evaluate_rag.py`: chạy 30 câu đánh giá local.
- `BO_DANH_GIA_RAG.md`: bộ 30 câu hỏi và tiêu chí đánh giá.
- `.env`: API key thật, không được commit hoặc chia sẻ.
- `.env.example`: mẫu cấu hình, không chứa key thật.

Không dùng `source/app.py` cho luồng hỏi đáp hiện tại vì đây là file thử nghiệm cũ.

## 6. Giới hạn hiện tại

- Filter mới hỗ trợ loại sản phẩm và một điều kiện giá.
- Chưa hỗ trợ filter RAM, bộ nhớ, hãng hoặc khoảng giá như “từ 10 đến 15 triệu”.
- Chưa có giao diện web và lịch sử hội thoại.
- Cache Gemini chỉ tồn tại trong RAM, chưa lưu qua lần khởi động sau.
- Bộ đánh giá local kiểm tra filter và retrieval; chất lượng lời tư vấn Gemini vẫn cần chấm thủ công theo từng đợt nhỏ để tiết kiệm quota.

## 7. Bước tiếp theo đề xuất

1. Thêm chế độ chỉ tìm kiếm local để có thể thử câu hỏi mà chắc chắn không gọi Gemini.
2. Chạy thử Gemini theo từng đợt nhỏ, tối đa 5 câu, rồi ghi kết quả vào `BO_DANH_GIA_RAG.md`.
3. Kiểm tra chất lượng retrieval cho các nhu cầu như sinh viên, gaming, camera và pin.
4. Sau khi phần hiện tại ổn định, bổ sung filter hãng, RAM, bộ nhớ và khoảng giá; mỗi filter mới phải có test.
5. Cuối cùng mới làm giao diện và lưu lịch sử hội thoại.

## 8. Lưu ý cho agent tiếp theo

- Giữ cấu trúc và code hiện tại; chỉnh từng phần nhỏ, dễ giải thích cho người mới học RAG.
- Không tự gọi Gemini hoặc chạy hàng loạt nếu chưa báo trước số request và được người dùng đồng ý.
- Không đọc, in hoặc commit giá trị `GEMINI_API_KEY`.
- Không xây lại ChromaDB nếu dữ liệu CSV chưa thay đổi.
- Luôn chạy test local sau khi sửa filter, retrieval, prompt hoặc cache.
- Bảo đảm filter cứng chạy trước Gemini; LLM không phải nguồn quyết định giá và category.
