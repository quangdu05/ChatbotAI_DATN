"""Entrypoint tương thích cho chương trình hỏi đáp.

File thử nghiệm cũ từng đọc mọi CSV và tự ghi ChromaDB. Luồng đó đã được loại
bỏ: SQLite là nguồn dữ liệu chính và chỉ ``source/build_index.py`` được phép
rebuild vector index.
"""

if __package__:
    from source.query import main
else:
    from query import main


if __name__ == "__main__":
    main()
