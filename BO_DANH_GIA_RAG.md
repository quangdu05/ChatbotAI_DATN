# Bộ đánh giá RAG

## Mục tiêu

Bộ câu hỏi này đánh giá ba tầng của hệ thống:

1. `extract_filter()` hiểu đúng loại sản phẩm và giới hạn giá.
2. ChromaDB chỉ trả sản phẩm thỏa filter và xếp hạng theo ngữ nghĩa.
3. Gemini chỉ tổng hợp từ sản phẩm được truy xuất, không bịa tên, giá hoặc cấu hình.

## Chi phí request trước khi kiểm tra

- Kiểm tra filter và retrieval cục bộ cho cả 30 câu: **0 request Gemini**.
- 20 câu có sản phẩm: mỗi câu gọi Gemini 1 lần, tổng cộng **20 request**.
- 10 câu cố ý không có sản phẩm: code dừng trước Gemini, tổng cộng **0 request**.
- Chạy đầy đủ 30 câu end-to-end: **20 lời gọi Gemini chủ động**.
- Không nên chạy toàn bộ trong ngày đã dùng API. Nên chia thành 4 đợt, mỗi đợt 5 request, để còn hạn mức xử lý lỗi hoặc kiểm tra lại.
- Cache chỉ tiết kiệm request khi lặp lại đúng câu hỏi trong cùng một phiên; 30 câu dưới đây đều khác nhau.

## Tiêu chí đạt

- `Filter`: đúng `category`, đúng toán tử `<`, `<=`, `>`, `>=` và đúng số tiền.
- `Retrieval`: mọi sản phẩm đều đúng loại và đúng giới hạn giá; câu âm tính phải trả danh sách rỗng.
- `Generation`: Gemini phải nêu đúng tên, giá, cấu hình và lý do; không được thêm sản phẩm ngoài context.
- Khi không có kết quả, chương trình phải thông báo không tìm thấy và không gọi Gemini.

## 30 câu hỏi đánh giá

| STT | Câu hỏi | Filter mong đợi | Kết quả mong đợi | Request Gemini |
|---:|---|---|---|---:|
| 1 | `laptop dưới 15 triệu` | laptop, giá `< 15 triệu` | Có; chỉ laptop dưới 15 triệu | 1 |
| 2 | `laptop không quá 10 triệu` | laptop, giá `<= 10 triệu` | Có; được gồm máy đúng 10 triệu | 1 |
| 3 | `laptop trên 20 triệu` | laptop, giá `> 20 triệu` | Có; không được gồm máy đúng hoặc dưới 20 triệu | 1 |
| 4 | `laptop ít nhất 30 triệu` | laptop, giá `>= 30 triệu` | Có; chỉ laptop từ 30 triệu | 1 |
| 5 | `laptop tối đa 20 triệu` | laptop, giá `<= 20 triệu` | Có; chỉ laptop không vượt 20 triệu | 1 |
| 6 | `laptop từ 15 triệu` | laptop, giá `>= 15 triệu` | Có; chỉ laptop từ 15 triệu | 1 |
| 7 | `laptop duoi 18 trieu` | laptop, giá `< 18 triệu` | Có; câu không dấu vẫn hoạt động | 1 |
| 8 | `laptop cho sinh viên` | chỉ category laptop | Có; ưu tiên máy phù hợp học tập | 1 |
| 9 | `laptop phù hợp để học lập trình` | chỉ category laptop | Có; ưu tiên máy phù hợp coding | 1 |
| 10 | `laptop để chơi game` | chỉ category laptop | Có; ưu tiên máy có cấu hình đồ họa phù hợp | 1 |
| 11 | `điện thoại dưới 10 triệu` | smartphone, giá `< 10 triệu` | Có; chỉ điện thoại dưới 10 triệu | 1 |
| 12 | `điện thoại không quá 5 triệu` | smartphone, giá `<= 5 triệu` | Có; được gồm máy đúng 5 triệu | 1 |
| 13 | `điện thoại trên 20 triệu` | smartphone, giá `> 20 triệu` | Có; chỉ điện thoại trên 20 triệu | 1 |
| 14 | `smartphone ít nhất 15 triệu` | smartphone, giá `>= 15 triệu` | Có; chỉ điện thoại từ 15 triệu | 1 |
| 15 | `điện thoại tối đa 12 triệu` | smartphone, giá `<= 12 triệu` | Có; chỉ điện thoại không vượt 12 triệu | 1 |
| 16 | `smartphone từ 20 triệu` | smartphone, giá `>= 20 triệu` | Có; được gồm máy đúng 20 triệu | 1 |
| 17 | `dien thoai duoi 8 trieu` | smartphone, giá `< 8 triệu` | Có; câu không dấu vẫn hoạt động | 1 |
| 18 | `điện thoại chụp ảnh đẹp` | chỉ category smartphone | Có; ưu tiên camera và khả năng chụp ảnh | 1 |
| 19 | `smartphone để chơi game` | chỉ category smartphone | Có; ưu tiên hiệu năng và pin | 1 |
| 20 | `điện thoại pin lâu cho sinh viên` | chỉ category smartphone | Có; ưu tiên pin và giá trị sử dụng | 1 |
| 21 | `laptop dưới 9 triệu` | laptop, giá `< 9 triệu` | Không có sản phẩm | 0 |
| 22 | `laptop tối đa 8 triệu` | laptop, giá `<= 8 triệu` | Không có sản phẩm | 0 |
| 23 | `laptop trên 39 triệu` | laptop, giá `> 39 triệu` | Không có sản phẩm; kiểm tra biên nghiêm ngặt | 0 |
| 24 | `laptop ít nhất 40 triệu` | laptop, giá `>= 40 triệu` | Không có sản phẩm | 0 |
| 25 | `laptop tren 50 trieu` | laptop, giá `> 50 triệu` | Không có sản phẩm; câu không dấu | 0 |
| 26 | `điện thoại dưới 4 triệu` | smartphone, giá `< 4 triệu` | Không có sản phẩm; máy đúng 4 triệu bị loại | 0 |
| 27 | `điện thoại tối đa 3 triệu` | smartphone, giá `<= 3 triệu` | Không có sản phẩm | 0 |
| 28 | `smartphone trên 25 triệu` | smartphone, giá `> 25 triệu` | Không có sản phẩm; kiểm tra biên nghiêm ngặt | 0 |
| 29 | `điện thoại ít nhất 30 triệu` | smartphone, giá `>= 30 triệu` | Không có sản phẩm | 0 |
| 30 | `dien thoai tren 40 trieu` | smartphone, giá `> 40 triệu` | Không có sản phẩm; câu không dấu | 0 |

## Kết quả kiểm tra

- Filter/retrieval cục bộ: **30/30 câu đạt ngày 03/11/2026**.
- Gemini end-to-end: **chưa chạy để bảo toàn hạn mức API**.
- Số request Gemini đã dùng riêng cho bộ đánh giá này: **0**.

Chạy lại đánh giá cục bộ, không gọi Gemini, bằng lệnh:

```powershell
$env:HF_HUB_OFFLINE='1'
.\.venv\Scripts\python.exe -m source.evaluate_rag
```

## Cách ghi nhận kết quả Gemini

Với mỗi câu có sản phẩm, đánh dấu bốn mục: đúng tên máy, đúng giá, đúng cấu hình và lý do dựa trên dữ liệu. Một câu chỉ đạt khi cả bốn mục đúng và không xuất hiện sản phẩm ngoài danh sách ChromaDB trả về.
