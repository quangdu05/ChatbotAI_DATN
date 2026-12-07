"""Xác thực cookie phiên đăng nhập và kiểm tra phân quyền RBAC cho trang quản trị."""

from __future__ import annotations

from typing import Callable

from fastapi import Depends, HTTPException, Request, Response, status

from product_advisor.config import admin_session_ttl_hours
from product_advisor.db.admin_repository import get_admin_session_user


SESSION_COOKIE_NAME = "pa_admin_session"


def set_session_cookie(response: Response, token: str) -> None:
    """Gắn HttpOnly session cookie vào phản hồi đăng nhập."""
    max_age = admin_session_ttl_hours() * 3600
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=max_age,
        path="/",
    )


def clear_session_cookie(response: Response) -> None:
    """Xóa cookie phiên đăng nhập."""
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")


def get_database_url(request: Request) -> str | None:
    return getattr(request.app.state, "database_url", None)


def get_current_user(request: Request) -> dict:
    """Lấy người dùng đang đăng nhập từ cookie hoặc trả về 401."""
    token = request.cookies.get(SESSION_COOKIE_NAME, "").strip()
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Vui lòng đăng nhập để sử dụng trang quản trị.",
        )
    database_url = get_database_url(request)
    user = get_admin_session_user(token, database_url=database_url)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Phiên đăng nhập đã hết hạn hoặc không hợp lệ.",
        )
    return user


def require_roles(*allowed_roles: str) -> Callable[[dict], dict]:
    """Tạo dependency FastAPI kiểm tra vai trò RBAC."""
    allowed = frozenset(allowed_roles)

    def _dependency(user: dict = Depends(get_current_user)) -> dict:
        if user.get("role") not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Tài khoản vai trò '{user.get('role')}' không có quyền "
                    f"thực hiện thao tác này."
                ),
            )
        return user

    return _dependency
