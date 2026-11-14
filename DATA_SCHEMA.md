# Schema dữ liệu sản phẩm

> Phiên bản: 2.2  
> Ngày chốt: 12/11/2026

## Mục tiêu

Chỉ sản phẩm đủ trường bắt buộc, có nguồn xác minh và giá còn mới mới được
đưa vào SQLite/ChromaDB. Schema hỗ trợ ba category: `laptop`, `smartphone` và
`tablet`.

## Trường chung bắt buộc

- Định danh: `id`, `category`, `brand`, `model`.
- Giá: `estimated_price_vnd`, `price_display_vnd`.
- Cấu hình chung: `processor`, `ram`, `storage`, `display`, `os`, `connectivity`.
- Tư vấn: `recommended_for`, `description`, `advantages`, `limitations`,
  `buying_advice`, `rag_document`.
- Nguồn thông số: `spec_source_name`, `spec_source_url`, `spec_verified_at`.
- Nguồn giá: `price_source_name`, `price_source_url`,
  `price_source_product_id`, `price_checked_at`.
- Tồn kho: `availability_status`, `availability_checked_at`.

## Trường riêng theo category

### Laptop

`graphics`, `weight`, `charging`, và ít nhất một trong hai trường
`estimated_battery_life` hoặc `battery_capacity`. Không được tự ước lượng số
giờ nếu hãng chỉ công bố dung lượng pin Wh.

### Smartphone và tablet

`camera`, `battery_capacity`, `charging`, `weight`.

Trường không áp dụng cho category khác được phép để trống. Ví dụ smartphone
không bắt buộc có `graphics`; ô trống này không phải lỗi dữ liệu.

## Quy tắc nguồn và độ mới

- Nguồn thông số phải là URL HTTPS thuộc domain chính thức của hãng.
- Nguồn giá phải là URL HTTPS từ hãng hoặc nhà bán lẻ nằm trong allowlist.
- Ngày dùng định dạng `YYYY-MM-DD` và không được nằm trong tương lai.
- Giá quá 30 ngày bị coi là hết hạn và phải kiểm tra lại.
- Tồn kho quá 7 ngày bị coi là hết hạn và phải kiểm tra lại.
- Trạng thái tồn kho hợp lệ: `in_stock`, `out_of_stock`, `preorder`,
  `discontinued`.
- Chỉ sản phẩm `in_stock` được đưa vào ChromaDB. Các trạng thái khác vẫn được
  giữ trong SQLite để truy vết nhưng không được tư vấn.
- Dữ liệu thiếu trường bắt buộc hoặc có nguồn không hợp lệ không được index.
- Không dùng Gemini để đoán hoặc tự điền thông số.

Allowlist được quản lý trong `source/data_schema.py`. Khi thêm hãng hoặc nhà bán
lẻ mới phải bổ sung domain và test tương ứng.

## Quy ước ID

- Laptop: `LAP001`, `LAP002`, ...
- Smartphone: `PHN001`, `PHN002`, ...
- Tablet: `TAB001`, `TAB002`, ...

ID phải duy nhất trên toàn bộ tập dữ liệu.

## Lưu trữ SQLite

- `data/products.db` là nguồn dữ liệu chính sau khi CSV đã được kiểm định.
- Bảng `products` lưu trạng thái mới nhất của đủ 33 trường schema 2.2.
- `id`, SKU nguồn và cặp hãng–model phải duy nhất.
- Bảng `price_availability_history` lưu snapshot giá/tồn kho và không tạo lại
  snapshot giống hệt.
- Bảng `schema_migrations` ghi phiên bản schema database.
- Import là transaction fail-closed: một dòng lỗi sẽ rollback toàn batch.

## Cách kiểm tra

Audit và xem danh sách lỗi:

```powershell
.\.venv\Scripts\python.exe -m source.validate_data
```

Chặn pipeline nếu còn lỗi:

```powershell
.\.venv\Scripts\python.exe -m source.validate_data --strict
```

Hai lệnh trên mặc định chỉ kiểm tra `data/canonical`. Muốn audit cả dữ liệu
legacy và staging, truyền rõ `--data-dir data`.

Làm mới giá và tồn kho từ FPT trước khi chuẩn hóa một batch:

```powershell
.\.venv\Scripts\python.exe -m source.refresh_retail_data `
  data\staging\ten_batch.csv data\canonical\ten_batch.csv --update-staging
```

Lệnh sẽ dừng cả batch nếu không ghép được đúng SKU, không lấy được giá, hoặc
có bất kỳ dòng nào không đạt schema.

Nhập canonical vào SQLite và kiểm tra nguồn dữ liệu chính:

```powershell
.\.venv\Scripts\python.exe -m source.database init
.\.venv\Scripts\python.exe -m source.database import-canonical data\canonical
.\.venv\Scripts\python.exe -m source.database validate
```

Xuất backup CSV khi cần bàn giao:

```powershell
.\.venv\Scripts\python.exe -m source.database export data\exports\products.csv
```

Test schema và toàn bộ RAG không gọi Gemini:

```powershell
$env:HF_HUB_OFFLINE='1'
.\.venv\Scripts\python.exe -m unittest source.test_data_quality source.test_filters -v
```

## Baseline trước khi nâng cấp dữ liệu

- Dữ liệu hiện tại: 50 sản phẩm, gồm 25 laptop và 25 smartphone.
- 50/50 bản ghi legacy chưa đạt schema 2.1 vì chưa có provenance, hệ điều hành,
  kết nối và một số trường riêng theo category.
- Unit test ngày 12/11/2026: 57/57 đạt.
- Filter/khả dụng: 30/30 câu đạt.
- Precision@3 semantic: 77,8%.

Kết quả audit legacy là đầu vào cho giai đoạn làm giàu dữ liệu, không được bỏ
qua hoặc đổi validator để ép dữ liệu đạt.
