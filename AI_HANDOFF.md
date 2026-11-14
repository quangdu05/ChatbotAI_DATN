# Bàn giao dự án cho AI tiếp theo

> Cập nhật: 13/11/2026  
> Tiến độ: Tuần 1–2 đã đóng cổng; Tuần 3 đang thực hiện — 69/100 canonical  
> Thư mục dự án: `E:\DATN`

## 1. Việc cần làm trước khi sửa dự án

AI tiếp theo phải thực hiện theo thứ tự:

1. Đọc hết `AI_HANDOFF.md`.
2. Đọc `TIEN_DO_DO_AN.md`, `KE_HOACH_HOAN_THANH_DO_AN.md`,
   `DATA_SCHEMA.md`, `DATA_SOURCES.md`, `README.md` và `BO_DANH_GIA_RAG.md`.
3. Chạy `git status --short` và xem diff hiện có. Không reset, checkout hoặc xóa
   thay đổi của người dùng.
4. Xác minh các số liệu bên dưới bằng lệnh local trước khi tiếp tục.
5. Chỉ làm giai đoạn đang mở; không nhảy sang rebuild ChromaDB, Gemini hay
   Streamlit.

## 2. Mục tiêu cuối cùng

Hoàn thiện hệ thống RAG tư vấn laptop, smartphone và tablet bằng tiếng Việt:

- Có tổng cộng 100 sản phẩm canonical: 35 laptop, 35 smartphone và 30 tablet.
- Thông số lấy từ trang chính thức của hãng.
- Giá và tồn kho lấy từ đúng SKU của nhà bán lẻ uy tín.
- Filter cứng quyết định category, hãng, giá, RAM và bộ nhớ.
- Retrieval và reranking chọn sản phẩm phù hợp nhu cầu.
- Gemini chỉ diễn đạt từ context, không quyết định filter và không bịa dữ liệu.
- Có giao diện Streamlit, bộ đánh giá, tài liệu và quy trình tái tạo dữ liệu/index.

Kế hoạch và cổng kiểm thử của từng tuần nằm trong
`KE_HOACH_HOAN_THANH_DO_AN.md`.

## 3. Trạng thái cuối cùng đã được kiểm chứng

Tuần 1 và Tuần 2 đã đóng cổng. Tuần 3 đang thực hiện.

| Hạng mục | Trạng thái đã kiểm chứng |
|---|---|
| Schema | Phiên bản 2.2, 33 cột |
| Canonical | 69/100 sản phẩm |
| Phân bố canonical | 25 laptop, 26 smartphone, 18 tablet |
| Tồn kho | 64 `in_stock`, 5 `out_of_stock` |
| Được phép index | 64 sản phẩm `in_stock` |
| Strict validator | 69/69 đạt |
| SQLite | 69 sản phẩm, 69 snapshot; export khớp 69/69 |
| Unit test | 89/89 đạt |
| Gemini trong đợt dữ liệu này | 0 request |
| ChromaDB | Vẫn là index legacy 50 sản phẩm, chưa rebuild |

Mốc này là trạng thái đã kiểm chứng gần nhất. Không thay các con số trên bằng
số liệu staging chưa qua cổng kiểm thử.

### Tiến độ Tuần 3 theo category

| Category | Mục tiêu | Hiện có | Còn thiếu | `in_stock` hiện có |
|---|---:|---:|---:|---:|
| Laptop | 35 | 25 | 10 | 20 |
| Smartphone | 35 | 26 | 9 | 26 |
| Tablet | 30 | 18 | 12 | 18 |
| **Tổng** | **100** | **69** | **31** | **64** |

## 4. Batch vừa hoàn tất

Batch 5 smartphone đã qua toàn bộ cổng kiểm thử ngày 13/11/2026:

- Staging đã làm mới: `data/staging/batch_phones_verified_04.csv`
- Canonical đã tạo: `data/canonical/batch_phones_verified_04.csv`

Các ID thực tế là `PHN047` đến `PHN051`:

- PHN047 — HONOR 600s 5G 6GB 128GB — SKU 00932096 — 9.490.000 VND
- PHN048 — Samsung Galaxy S26 Plus 5G 12GB 256GB — SKU 00925431 — 24.690.000 VND
- PHN049 — Xiaomi 15T 5G 12GB 512GB — SKU 00922263 — 14.490.000 VND
- PHN050 — Samsung Galaxy A57 5G 8GB 128GB — SKU 00926836 — 11.200.000 VND
- PHN051 — OPPO A6t 4GB 64GB — SKU 00924552 — 4.990.000 VND

Kết quả đã kiểm chứng:

- Pipeline refresh fail-closed chấp nhận 5/5 dòng, 0 dòng bị loại.
- Cả 5 SKU FPT đều báo còn hàng tại ngày 13/11/2026.
- 5/5 đạt schema 2.2, `rag_document` đã được sinh lại; staging và canonical
  giống nhau hoàn toàn (cùng SHA-256).
- Strict validator toàn canonical: 69/69 đạt, 0 lỗi, không trùng ID/model/SKU.
- Loader chỉ tạo 64 document từ 64 sản phẩm `in_stock`; 5 laptop
  `out_of_stock` bị bỏ qua.
- Toàn bộ unit test 89/89 đạt, gồm test SQLite transaction, rollback, lịch sử,
  round-trip export/import, loader và metadata trọng lượng.
- Đã cập nhật `README.md`, `TIEN_DO_DO_AN.md`, `DATA_SOURCES.md`,
  `KE_HOACH_HOAN_THANH_DO_AN.md` và chính file bàn giao này.

Vẫn chưa làm và không được coi là hoàn thành:

- Chưa đóng Tuần 3: mới 69/100 canonical (còn thiếu 10 laptop, 9 smartphone,
  12 tablet để đạt 35/35/30).
- Chưa rebuild ChromaDB; index vẫn là legacy 50 sản phẩm.
- Chưa làm retrieval mới, reranking, Gemini thật hoặc Streamlit.

Đã hoàn thành thêm sau batch:

- SQLite `data/products.db` là nguồn dữ liệu chính, chứa đủ 69 sản phẩm và 69
  snapshot giá/tồn kho.
- `source/database.py` cung cấp `init`, `import-canonical`, `validate`, `export`.
- `source/build_index.py` đã chuyển sang đọc SQLite và chỉ tạo 64 document
  `in_stock`; chưa chạy thao tác rebuild ChromaDB thật.
- `source/app.py` không còn tự đọc CSV/upsert ChromaDB mà chuyển sang query.

### Cảnh báo về Git

Toàn bộ `data/` đang nằm trong `.gitignore`. Vì vậy staging, canonical,
`products.db` và CSV export có trong workspace hiện tại nhưng không xuất hiện
trong `git status` và không tự đi theo khi clone repository sang máy khác. Nếu
AI mới không thấy dữ liệu, phải dừng và yêu cầu người dùng cung cấp lại; không
tự tái tạo bằng phỏng đoán.

## 5. Nguồn đã dùng cho batch smartphone PHN047–PHN051

Thông số chính thức:

- HONOR Việt Nam, Samsung Việt Nam/Newsroom Việt Nam, Xiaomi Việt Nam và OPPO
  Việt Nam cung cấp thông số cho đúng năm model/cấu hình.
- Giá và tồn kho được làm mới từ đúng năm SKU FPT; cả năm đều còn hàng ngày
  13/11/2026.

Giá và tồn kho theo đúng SKU FPT được lưu trong từng dòng
`price_source_url`/`price_source_product_id`. Phải fetch lại vì tồn kho chỉ có
hiệu lực tối đa 7 ngày và giá tối đa 30 ngày. Lần xác minh gần nhất là
13/11/2026: 5/5 SKU còn hàng. URL chính xác của hãng và FPT nằm trong từng dòng
CSV; không thay thông số giữa các biến thể cùng dòng máy.

Ba ứng viên Nothing được kiểm tra nhưng FPT báo hết hàng. Hai ứng viên TECNO
không được chọn vì trang hãng không công bố trọng lượng, là trường bắt buộc.
OPPO A6t không có công suất sạc vào trên trang hãng nên dữ liệu chỉ ghi USB-C
và sạc ngược 5V/1A; không suy luận watt sạc vào.

## 6. Bước tiếp theo chính xác

Tuần 3 chưa đóng. Cần thêm 31 sản phẩm đã xác minh để đạt 35 laptop, 35
smartphone và 30 tablet; hiện còn thiếu 10 laptop, 9 smartphone và 12 tablet.

1. Chọn batch nhỏ kế tiếp (khoảng 5 sản phẩm) và chỉ dùng dữ liệu đọc được từ
   trang hãng cùng đúng SKU của nhà bán lẻ; không suy luận thông số còn thiếu.
2. Soạn file staging mới theo schema 2.2 với tên duy nhất, ví dụ
   `data\staging\batch_<hang>_<so>.csv`. Không sửa canonical bằng tay.
3. Kiểm tra cú pháp hiện hành (`--help`) rồi chạy pipeline fail-closed:

```powershell
$env:PYTHONUTF8='1'
.\.venv\Scripts\python.exe -m source.refresh_retail_data `
  data\staging\<ten_batch>.csv `
  data\canonical\<ten_batch>.csv `
  --update-staging
```

4. Nếu pipeline báo lỗi ở bất kỳ dòng nào: dừng, báo rõ dòng và lỗi, không chấp
   nhận phần còn lại, không sửa dữ liệu bằng phỏng đoán.
5. Nếu đạt: chạy strict validator trên toàn canonical rồi import vào SQLite,
   validate SQLite và chạy toàn bộ unit test.

```powershell
$env:PYTHONUTF8='1'
.\.venv\Scripts\python.exe -m source.validate_data --strict
.\.venv\Scripts\python.exe -m source.database import-canonical data\canonical
.\.venv\Scripts\python.exe -m source.database validate
$env:HF_HUB_OFFLINE='1'
.\.venv\Scripts\python.exe -m unittest discover -s source -p "test_*.py"
```

6. Kiểm tra loader chỉ tạo document từ sản phẩm `in_stock`.
7. Chỉ khi mọi cổng đạt mới cập nhật `README.md`, `TIEN_DO_DO_AN.md`,
   `DATA_SOURCES.md`, `KE_HOACH_HOAN_THANH_DO_AN.md` và file này bằng số thực tế.

Không rebuild ChromaDB, không gọi Gemini và không làm retrieval mới cho đến khi
Tuần 3 đủ 100/100 và đóng toàn bộ cổng chất lượng.

## 7. Quy tắc không được vi phạm

- Không tự tạo hoặc suy luận thông số còn thiếu.
- Không dùng Gemini để thu thập, sửa hoặc điền dữ liệu.
- Không gọi Gemini nếu chưa báo trước số request dự kiến và được người dùng đồng ý.
- Không đọc, in, ghi log hoặc commit `GEMINI_API_KEY`.
- Không sửa test hoặc ground truth chỉ để ép kết quả đạt.
- Không đưa staging vào canonical nếu chưa qua refresh và strict validator.
- Không rebuild ChromaDB trong khi Tuần 3 chưa đóng cổng.
- Không dùng index legacy để kết luận chất lượng của bộ canonical mới.
- Không xóa dữ liệu `out_of_stock`; giữ để truy vết nhưng không cho index.
- Không thay đổi toàn bộ kiến trúc khi chỉ cần sửa cục bộ.
- Sau mỗi batch phải chạy cổng kiểm thử rồi mới bắt đầu batch tiếp theo.

## 8. Cách báo cáo cho người dùng

Mỗi lần làm xong một batch, báo rõ:

- Bao nhiêu sản phẩm được kiểm tra và bao nhiêu được chấp nhận/từ chối.
- Nguồn hãng và nhà bán lẻ đã dùng.
- Số canonical và phân bố category mới.
- Số `in_stock` được phép index.
- Kết quả strict validator và toàn bộ unit test.
- Số request Gemini đã dùng; mặc định trong Tuần 3 phải là 0.
- Việc tiếp theo và lý do chưa chuyển tuần nếu cổng chưa đạt.

## 9. Nhật ký tiến độ đã kiểm chứng

Ngày kiểm chứng gần nhất: 13/11/2026. Mọi dòng dưới đây là file canonical đã
qua strict validator; không có số liệu dự kiến.

| File canonical | Nội dung | Số dòng | `in_stock` | `out_of_stock` |
|---|---|---:|---:|---:|
| `verified_samples.csv` | LAP026, PHN026, TAB001 | 3 | 2 | 1 |
| `batch_apple_macbook_pro.csv` | LAP027–LAP030 | 4 | 0 | 4 |
| `batch_samsung_2026.csv` | PHN027, TAB002–TAB003 | 3 | 3 | 0 |
| `batch_samsung_2026_02.csv` | PHN028–PHN029, TAB004–TAB005 | 4 | 4 | 0 |
| `batch_xiaomi_huawei_lenovo.csv` | PHN030–PHN031, TAB006–TAB008 | 5 | 5 | 0 |
| `batch_laptops_office_gaming.csv` | LAP031–LAP035 | 5 | 5 | 0 |
| `batch_oppo_2026.csv` | PHN032–PHN036 | 5 | 5 | 0 |
| `batch_laptops_verified_02.csv` | LAP036–LAP040 | 5 | 5 | 0 |
| `batch_tablets_verified_02.csv` | TAB009–TAB013 | 5 | 5 | 0 |
| `batch_xiaomi_phones_02.csv` | PHN037–PHN041 | 5 | 5 | 0 |
| `batch_laptops_verified_03.csv` | LAP041–LAP045 | 5 | 5 | 0 |
| `batch_phones_verified_03.csv` | PHN042–PHN046 | 5 | 5 | 0 |
| `batch_tablets_verified_03.csv` | TAB014–TAB018 | 5 | 5 | 0 |
| `batch_laptops_verified_04.csv` | LAP046–LAP050 | 5 | 5 | 0 |
| `batch_phones_verified_04.csv` | PHN047–PHN051 | 5 | 5 | 0 |
| **Tổng** | 25 laptop, 26 smartphone, 18 tablet | **69** | **64** | **5** |

Nguồn của từng batch nằm trong `DATA_SOURCES.md`; URL và SKU cụ thể nằm trong
từng dòng CSV.

Các mốc đã đóng:

- Tuần 1: baseline filter/retrieval, bộ 30 câu đánh giá; filter/khả dụng 30/30,
  semantic 6/6, Precision@3 77,8%.
- Tuần 2: schema 2.2, validator fail-closed, pipeline sinh `rag_document`.
- Tuần 3 (đang mở): 69/100 canonical và SQLite, 69/69 strict, 89/89 unit test,
  0 request Gemini, ChromaDB chưa rebuild.

Việc còn lại của Tuần 3: thêm 10 laptop, 9 smartphone và 12 tablet đã xác minh;
sau đó mới đóng cổng tuần và chuyển sang Tuần 4 (rebuild index).

