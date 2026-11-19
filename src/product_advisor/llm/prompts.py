"""Prompt sinh câu tư vấn có ràng buộc dữ liệu nguồn."""

from __future__ import annotations


def build_prompt(question: str, products: list[dict]) -> str:
    """Tạo prompt gồm câu hỏi và dữ liệu sản phẩm đã được ChromaDB chọn."""
    product_sections = []
    for index, product in enumerate(products, start=1):
        metadata = product["metadata"]
        safe_metadata = {
            key: value for key, value in metadata.items() if key != "source"
        }
        product_sections.append(
            "\n".join(
                [
                    f"Sản phẩm {index}:",
                    f"- Metadata: {safe_metadata}",
                    f"- Nội dung: {product['document']}",
                ]
            )
        )

    context = "\n\n".join(product_sections)
    return f"""Bạn là trợ lý tư vấn sản phẩm bằng tiếng Việt.

Quy tắc bắt buộc:
- Chỉ sử dụng thông tin trong phần DỮ LIỆU SẢN PHẨM bên dưới.
- Không tự tạo tên sản phẩm, giá, cấu hình hoặc tính năng.
- Đánh giá lần lượt tất cả sản phẩm được cung cấp, không được bỏ qua sản phẩm nào.
- Với mỗi sản phẩm, ghi rõ "Phù hợp" hoặc "Không ưu tiên" so với nhu cầu trong câu hỏi.
- Nếu sản phẩm không phù hợp nhu cầu, phải cảnh báo ngắn gọn lý do và không trình bày nó như một đề xuất.
- Với sản phẩm phù hợp, giải thích ngắn gọn lý do đề xuất.
- Nếu dữ liệu chưa đủ để kết luận, phải nói rõ điều đó.
- Không thay đổi hoặc bỏ qua giới hạn giá và loại sản phẩm trong câu hỏi.

CÂU HỎI:
{question}

DỮ LIỆU SẢN PHẨM:
{context}

Hãy trả lời rõ ràng, ngắn gọn và bằng tiếng Việt."""

