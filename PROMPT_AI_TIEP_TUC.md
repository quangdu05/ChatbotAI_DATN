# Prompt bàn giao cho AI tiếp theo

Sao chép toàn bộ nội dung trong khối dưới đây vào cuộc trò chuyện mới:

```text
Bạn đang tiếp tục một đồ án RAG tại E:\DATN do một AI khác đang làm dở.

Trước khi thay đổi bất kỳ file nào, hãy đọc đầy đủ theo thứ tự:
1. AI_HANDOFF.md
2. TIEN_DO_DO_AN.md
3. KE_HOACH_HOAN_THANH_DO_AN.md
4. DATA_SCHEMA.md
5. DATA_SOURCES.md
6. README.md
7. BO_DANH_GIA_RAG.md

Sau đó:
- Chạy git status --short và kiểm tra diff hiện có.
- Không reset, checkout, xóa hoặc ghi đè thay đổi của người dùng.
- Kiểm tra file data/staging/batch_phones_verified_04.csv có tồn tại hay không.
- Xác minh trạng thái bằng lệnh local trước khi sửa. Mốc đã kiểm chứng gần nhất
  là schema 2.2, 69/100 canonical, 64 in_stock, 5 out_of_stock, strict 69/69
  và 89/89 unit test đạt. SQLite `data/products.db` có 69 sản phẩm cùng 69
  snapshot; ChromaDB vẫn là index legacy 50 sản phẩm.
- Phân biệt rõ số liệu đã kiểm chứng và số liệu dự kiến trong AI_HANDOFF.md.

Hãy tiếp tục đúng mục “Bước tiếp theo chính xác” trong AI_HANDOFF.md: chuẩn bị
batch nhỏ kế tiếp để tiến tới 35 laptop, 35 smartphone, 30 tablet, rồi kiểm định
bằng pipeline refresh fail-closed, strict validator và toàn bộ unit test. Chỉ khi
tất cả đạt mới đưa batch vào canonical và cập nhật tài liệu bằng số liệu thực tế.
Nếu bất kỳ dòng nào lỗi, không chấp nhận một phần và không sửa dữ liệu bằng
phỏng đoán.

Không rebuild ChromaDB trước khi Tuần 3 đủ 100 sản phẩm và đóng toàn bộ cổng chất
lượng. Không chuyển sang Gemini, retrieval mới hoặc Streamlit khi Tuần 3 chưa
hoàn thành. Không gọi Gemini nếu chưa thông báo chính xác số request dự kiến và
được tôi đồng ý; trong giai đoạn dữ liệu phải dùng 0 request. Không đọc hoặc hiển
thị API key.

Sau mỗi batch, hãy báo ngắn gọn: số chấp nhận/từ chối, nguồn đã xác minh, tổng và
phân bố canonical, số in_stock, kết quả validator, kết quả toàn bộ test, số request
Gemini và bước tiếp theo. Giải thích bằng tiếng Việt dễ hiểu vì tôi mới học RAG.

Trước tiên, chỉ hãy đọc và kiểm tra trạng thái dự án rồi báo lại bạn hiểu dự án
đang ở đâu và dự định kiểm tra batch kế tiếp như thế nào. Chưa thay đổi dữ liệu
cho đến khi đã xác nhận trạng thái hiện tại không mâu thuẫn với AI_HANDOFF.md.
```

