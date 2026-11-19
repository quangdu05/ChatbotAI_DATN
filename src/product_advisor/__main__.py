"""Cho phép chạy ứng dụng bằng ``python -m product_advisor``."""

from product_advisor.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
