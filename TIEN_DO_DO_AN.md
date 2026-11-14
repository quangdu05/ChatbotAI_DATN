# TIẾN ĐỘ ĐỒ ÁN RAG TƯ VẤN SẢN PHẨM

> Cập nhật gần nhất: 13/11/2026

## 1. Mục tiêu

Xây dựng chương trình tư vấn laptop, điện thoại và tablet bằng tiếng Việt theo mô hình RAG.

Luồng xử lý hiện tại:

```text
Câu hỏi của người dùng
    -> tách điều kiện loại sản phẩm và giá
    -> dùng vector index được xây từ SQLite
    -> ChromaDB tìm tối đa 3 sản phẩm phù hợp
    -> Gemini chỉ dùng các sản phẩm đó để viết câu tư vấn
    -> in kết quả trên terminal
```

Filter cứng quyết định loại sản phẩm và giới hạn giá. Gemini chỉ viết câu trả lời, không được tự sửa filter hoặc bịa thông tin sản phẩm.

## 2. Công nghệ đang dùng

- Python 3.11 trong môi trường `.venv`.
- SQLite `data/products.db` là nguồn dữ liệu sản phẩm chính; CSV trong
  `data/canonical/` dùng để nhập, xuất backup và bàn giao.
- Vector database: ChromaDB lưu trong `chroma_db/`.
- Embedding: `intfloat/multilingual-e5-small`.
- LLM: Gemini, model mặc định `gemini-3.5-flash`.
- Cấu hình bí mật: `.env`; file mẫu: `.env.example`.

## 3. Phần đã hoàn thành

### Dữ liệu và ChromaDB

- Đã đưa 50 sản phẩm vào collection `product_catalog`: 25 laptop và 25 smartphone.
- SQLite hiện lưu 69 sản phẩm schema 2.2 cùng 69 snapshot giá/tồn kho; import
  lại dữ liệu không đổi không tạo snapshot trùng.
- ChromaDB được lưu lâu dài, nên mỗi lần hỏi không cần đọc lại SQLite và tạo
  embedding cho toàn bộ sản phẩm.
- `source/build_index.py` chỉ đọc SQLite và chỉ index sản phẩm `in_stock`.

### Filter

Hàm `extract_filter()` trong `source/query.py` hiện hỗ trợ:

- Loại sản phẩm: `laptop` và `smartphone`/`điện thoại`.
- Giá với bốn toán tử riêng: `<`, `<=`, `>` và `>=`.
- Khoảng giá inclusive, ví dụ `từ 10 đến 15 triệu`.
- 19 hãng hiện có trong dữ liệu, không phân biệt chữ hoa/thường.
- RAM chính xác với `RAM 16GB` hoặc `16GB RAM`.
- Bộ nhớ chính xác với `SSD 512GB`, `512GB SSD` hoặc `bộ nhớ 256GB`; `1TB` được đổi thành `1024GB`.
- Câu tiếng Việt có dấu và không dấu.

Ví dụ: `điện thoại trên 20 triệu` được đổi thành điều kiện smartphone có giá lớn hơn 20.000.000 VND. Filter được áp dụng trước tìm kiếm ngữ nghĩa nên kết quả không được sai loại hoặc vượt giới hạn giá.

Câu hỏi có intent về pin được bổ sung từ khóa tiếng Anh trước khi tạo embedding để phù hợp với `rag_document` hiện tại. Câu hỏi gốc vẫn được giữ nguyên cho filter và Gemini.

### Gemini

- Đã đọc `GEMINI_API_KEY` và `GEMINI_MODEL` từ `.env` bằng `python-dotenv`.
- Đã kết nối thành công với `gemini-3.5-flash`.
- Gemini nhận câu hỏi và tối đa 3 sản phẩm do ChromaDB truy xuất.
- Prompt yêu cầu chỉ dùng dữ liệu được cung cấp, không bịa tên, giá hoặc cấu hình.
- Nếu không có sản phẩm, chương trình báo không tìm thấy và không gọi Gemini.
- Nếu thiếu key hoặc API lỗi, danh sách sản phẩm vẫn được in ra.
- Có cache trong bộ nhớ: hỏi lại đúng câu trong cùng một lần chạy thì không gọi API lần nữa. Cache mất khi tắt chương trình.

### Kiểm thử

- `source/test_filters.py` có 46 test cho filter, mở rộng truy vấn, dữ liệu thật trong ChromaDB, đánh giá semantic, prompt, lỗi API và cache.
- Các test Gemini đều dùng mock, không gửi request thật.
- `source/evaluate_rag.py` chạy bộ 30 câu trong `BO_DANH_GIA_RAG.md` bằng embedding và ChromaDB, không gọi Gemini.
- Kết quả gần nhất của phần RAG legacy: 46/46 test filter/retrieval đạt;
  filter/khả dụng đạt 30/30 câu.
- Retrieval semantic đạt 6/6 câu, Precision@3 là 77,8%.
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
- `source/database.py`: khởi tạo, import, validate và export SQLite.
- `source/build_index.py`: đọc SQLite và xây dựng lại ChromaDB.
- `source/test_filters.py`: test tự động, không gọi API thật.
- `source/evaluate_rag.py`: chạy 30 câu đánh giá local.
- `BO_DANH_GIA_RAG.md`: bộ 30 câu hỏi và tiêu chí đánh giá.
- `.env`: API key thật, không được commit hoặc chia sẻ.
- `.env.example`: mẫu cấu hình, không chứa key thật.

`source/app.py` là entrypoint tương thích chuyển sang `source/query.py`; nó
không còn đọc CSV hoặc tự ghi ChromaDB.

## 6. Giới hạn hiện tại

- Filter hỗ trợ loại sản phẩm, hãng, giá, RAM và bộ nhớ.
- RAM và bộ nhớ chỉ hỗ trợ giá trị chính xác; con số `GB` không có từ khóa sẽ không được tự đoán.
- Chưa có giao diện web và lịch sử hội thoại.
- Cache Gemini chỉ tồn tại trong RAM, chưa lưu qua lần khởi động sau.
- Bộ đánh giá local kiểm tra filter và retrieval; chất lượng lời tư vấn Gemini vẫn cần chấm thủ công theo từng đợt nhỏ để tiết kiệm quota.

## 7. Bước tiếp theo đề xuất

1. Thêm chế độ chỉ tìm kiếm local để có thể thử câu hỏi mà chắc chắn không gọi Gemini.
2. Chạy thử Gemini theo từng đợt nhỏ, tối đa 5 câu, rồi ghi kết quả vào `BO_DANH_GIA_RAG.md`.
3. Kiểm tra chất lượng retrieval cho các nhu cầu như sinh viên, gaming, camera và pin.
4. Chỉ mở rộng thêm toán tử cho RAM/bộ nhớ khi có câu hỏi đánh giá và nhu cầu rõ ràng.
5. Cuối cùng mới làm giao diện và lưu lịch sử hội thoại.

## 8. Lưu ý cho agent tiếp theo

- Giữ cấu trúc và code hiện tại; chỉnh từng phần nhỏ, dễ giải thích cho người mới học RAG.
- Không tự gọi Gemini hoặc chạy hàng loạt nếu chưa báo trước số request và được người dùng đồng ý.
- Không đọc, in hoặc commit giá trị `GEMINI_API_KEY`.
- Không xây lại ChromaDB nếu dữ liệu SQLite chưa thay đổi.
- Luôn chạy test local sau khi sửa filter, retrieval, prompt hoặc cache.
- Bảo đảm filter cứng chạy trước Gemini; LLM không phải nguồn quyết định giá và category.

## 9. Nâng cấp dữ liệu đang thực hiện

- Đã nâng schema lên 2.2 cho laptop, smartphone và tablet. Laptop phải có ít
  nhất thời lượng pin hoặc dung lượng pin Wh từ nguồn; không tự ước lượng số giờ.
- Đã thêm validator cho trường bắt buộc, ID, giá, URL nguồn, ngày xác minh,
  giá hết hạn và ID trùng.
- Nguồn thông số chỉ được chấp nhận từ domain chính hãng; nguồn giá phải thuộc
  hãng hoặc nhà bán lẻ trong allowlist.
- Kết quả Tuần 1 ngày 12/11/2026: 57/57 test đạt, không gọi Gemini.
- Audit legacy: 50/50 sản phẩm hiện tại còn thiếu dữ liệu của schema 2.0 và sẽ
  được làm giàu trước khi xây index mới.
- Mục tiêu dữ liệu mới: tổng 100 sản phẩm gồm 35 laptop, 35 smartphone và 30 tablet.
- Cổng Tuần 2 đã đạt: 60/60 test; 3/3 mẫu thật của laptop, smartphone và tablet
  qua strict validator; pipeline sinh `rag_document` tiếng Việt từ schema.
- Tuần 3 đang thực hiện: đã thu thập ứng viên giá từ FPT Shop, nhưng ứng viên
  chưa mặc nhiên được phép index. Hiện có **69/100 sản phẩm canonical**:
  25 laptop, 26 smartphone và 18 tablet; 69/69 qua strict validator.
- Schema 2.2 lưu đúng SKU, trạng thái tồn kho và ngày kiểm tra tồn kho. Tồn kho
  quá 7 ngày bị chặn. Build index chỉ đọc `data/products.db` và chỉ nhận
  `in_stock`.
- Audit live gần nhất ngày 13/11/2026: 64 sản phẩm còn hàng được phép index, 5 laptop
  hết hàng được giữ để truy vết nhưng bị loại khỏi RAG.
- Batch Xiaomi/Huawei/Lenovo mới thêm 5 sản phẩm còn hàng. Một ứng viên Redmi
  Pad đã bị loại vì cấu hình nhà bán lẻ mâu thuẫn với cấu hình hãng.
- Batch laptop mới thêm 5 mẫu ASUS, Dell và Lenovo đang còn hàng, giúp tập mới
  có đủ cả ba category để kiểm tra loader.
- Batch OPPO PHN032–PHN036 (A6c, Reno16 F, Find X9s, Find X9 Ultra, Find X10)
  đã qua pipeline refresh fail-closed ngày 12/11/2026, 5/5 SKU FPT còn hàng và
  5/5 đạt schema 2.2. Batch được chấp nhận toàn bộ, không có dòng nào bị loại.
- Batch laptop LAP036–LAP040 gồm Dell DC15255, Lenovo LOQ, Gigabyte Gaming A16
  và hai Acer Predator Helios Neo 16; 5/5 SKU FPT còn hàng và đạt schema 2.2.
- Batch tablet TAB009–TAB013 gồm Lenovo Idea Tab, Redmi Pad 2 9.7, POCO Pad C1
  và hai iPad Air 11 M4; 5/5 SKU FPT còn hàng và đạt schema 2.2.
- Batch smartphone PHN037–PHN041 gồm POCO C95 Pro, Redmi 17, Redmi Note 17 Pro
  5G, Redmi Note 17 và Redmi A7 Pro; 5/5 SKU còn hàng và đạt schema 2.2.
- Batch laptop LAP041–LAP045 gồm ba Lenovo theo mã PSREF và hai MacBook Air M5;
  5/5 SKU FPT còn hàng và đạt schema 2.2.
- Batch smartphone PHN042–PHN046 gồm bốn Xiaomi và HONOR 600; 5/5 SKU FPT còn
  hàng, đạt schema 2.2 và filter hãng HONOR có test hồi quy.
- Batch tablet TAB014–TAB018 gồm OPPO Pad Mini, HONOR Pad X8b, REDMAGIC Astra 2,
  Lenovo Legion Tab Gen 5 và Redmi Pad 2 4G; 5/5 SKU FPT còn hàng, đạt schema
  2.2; domain hãng và filter REDMAGIC có test hồi quy.
- Batch laptop LAP046–LAP050 gồm bốn MSI và ASUS Vivobook S16; 5/5 SKU FPT còn
  hàng, đúng mã cấu hình hãng và đạt schema 2.2.
- Batch smartphone PHN047–PHN051 gồm HONOR 600s, Galaxy S26+, Xiaomi 15T,
  Galaxy A57 và OPPO A6t; 5/5 SKU FPT còn hàng ngày 13/11/2026, đạt schema 2.2.
  Các mẫu Nothing hết hàng và TECNO thiếu trọng lượng hãng công bố không được
  dùng để thay thế dữ liệu bằng phỏng đoán.
- SQLite đã import 69/69 sản phẩm trong một transaction và có 69 snapshot;
  export khớp 69 dòng, loader tạo đúng 64 document `in_stock`.
- Toàn bộ **89/89 unit test đạt**, strict audit 69/69 đạt. Chưa gọi Gemini và
  chưa rebuild ChromaDB.
- Việc tiếp theo trong Tuần 3: còn thiếu 10 laptop, 9 smartphone và 12 tablet
  để đạt 35/35/30; tiếp tục xác minh từng batch nhỏ rồi mới đóng cổng tuần.

## 10. Điểm bàn giao hiện tại

- Tài liệu bàn giao dành cho AI tiếp theo: `AI_HANDOFF.md`.
- Prompt có thể sao chép vào cuộc trò chuyện mới: `PROMPT_AI_TIEP_TUC.md`.
- Batch gần nhất đã hoàn tất là smartphone `PHN047`–`PHN051` trong
  `data/canonical/batch_phones_verified_04.csv`: 5/5 SKU FPT còn hàng, 5/5 đạt
  schema 2.2 và đã được tính vào mốc 69/100.
- Chưa có batch sau `batch_phones_verified_04.csv`; không tự đoán dữ liệu.
- Không rebuild ChromaDB và không gọi Gemini ở bước này.
- Vì `data/` bị Git bỏ qua, file staging/canonical chỉ có trong workspace hiện
  tại; nếu chuyển sang workspace khác phải bàn giao file dữ liệu riêng, không
  được tự đoán.
