# Kế hoạch hoàn thành đồ án

> Cập nhật: 13/11/2026

Mỗi tuần chỉ được đóng khi toàn bộ cổng kiểm thử của tuần đó đạt. Không dùng
Gemini để điền dữ liệu và không rebuild ChromaDB giữa chừng.

## Tuần 1 — Baseline và bộ đánh giá (đã đạt)

- Chốt luồng filter → retrieval → Gemini.
- Có bộ 30 câu đánh giá local và test hồi quy.
- Cổng: filter/khả dụng 30/30, semantic 6/6, Precision@3 77,8%.

## Tuần 2 — Schema và pipeline dữ liệu (đã đạt)

- Schema cho laptop, smartphone, tablet; provenance và ngày kiểm tra.
- Chuẩn hóa deterministic và validator chặn cả batch khi có lỗi.
- Cổng: mẫu thật đủ ba category qua strict validator.

## Tuần 3 — Xây bộ 100 sản phẩm (đang thực hiện)

- Mục tiêu: 35 laptop, 35 smartphone, 30 tablet đã xác minh.
- Mỗi sản phẩm có URL hãng, URL giá, SKU nguồn, ngày xác minh, giá và tồn kho.
- Chỉ `in_stock` được phục vụ; dữ liệu mâu thuẫn giữa hãng và nhà bán lẻ bị loại.
- Hiện tại: 69/100 canonical đã nhập SQLite; 64 còn hàng, 5 hết hàng; 89/89
  test đạt.
- Cổng đóng tuần: 100/100 qua strict, không trùng ID/model, tỷ lệ đầy đủ trường
  bắt buộc 100%, tồn kho không quá 7 ngày, giá không quá 30 ngày.

## Tuần 4 — Rebuild và đánh giá retrieval

- Backup collection cũ, build collection mới từ canonical `in_stock`.
- Mở rộng bộ câu hỏi theo tablet, hãng, giá, RAM, lưu trữ và nhu cầu sử dụng.
- Cổng: mọi kết quả đúng hard filter; không có sản phẩm hết hàng; semantic và
  Precision@3 không thấp hơn baseline; kiểm tra thủ công các ca biên.

## Tuần 5 — Đủ thông tin và xếp hạng theo nhu cầu

- Đo field coverage trong context; không cho LLM kết luận từ trường còn thiếu.
- Thêm reranking có tiêu chí giải thích được cho văn phòng, sinh viên, gaming,
  pin, camera và tính di động.
- Cổng: bộ đánh giá nhu cầu có ground truth; top 3 không vi phạm tiêu chí bắt
  buộc; câu trả lời nêu rõ dữ liệu chưa đủ khi cần.

## Tuần 6 — Gemini an toàn và đánh giá câu trả lời

- Giữ filter/retrieval là nguồn quyết định; Gemini chỉ diễn đạt context.
- Test bằng mock trước, sau đó chạy thật từng batch tối đa 5 câu khi người dùng
  đồng ý số request.
- Cổng: không bịa tên/giá/cấu hình, có lý do và cảnh báo đúng; ghi lại rubric và
  số request đã dùng.

## Tuần 7 — Giao diện Streamlit

- Form hỏi đáp, hiển thị filter, sản phẩm, nguồn, ngày giá/tồn kho và cảnh báo.
- Có chế độ local-only để tốn 0 request Gemini.
- Cổng: smoke test giao diện, xử lý lỗi key/API/database và không lộ bí mật.

## Tuần 8 — Báo cáo, demo và bàn giao

- Hoàn thiện README, sơ đồ kiến trúc, phương pháp đánh giá, kết quả, giới hạn.
- Script chạy mới từ môi trường sạch và checklist demo/bảo vệ.
- Cổng hoàn thành: toàn bộ test đạt, dữ liệu/index có thể tái tạo, demo end-to-end
  đạt và tài liệu khớp số liệu thực tế.
