"""Repository quản trị tài khoản RBAC, nhật ký thao tác, tài liệu tư vấn và cấu hình đồng bộ."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import unicodedata
from contextlib import closing
from datetime import datetime, timedelta, timezone
from typing import Sequence

import psycopg

from product_advisor.config import (
    admin_bootstrap_password,
    admin_bootstrap_username,
    admin_session_ttl_hours,
)
from product_advisor.db.connection import connect_database
from product_advisor.db.schema import initialize_database


ADMIN_ROLES = ("admin", "editor", "viewer")
ARTICLE_STATUSES = ("draft", "published", "archived")
_PBKDF2_ITERATIONS = 200_000
_SYNC_KEY = "default"


DEFAULT_KNOWLEDGE_ARTICLES: tuple[dict[str, object], ...] = (
    {
        "slug": "laptop-sinh-vien-marketing-kinh-te",
        "title": "Tiêu chí chọn laptop cho sinh viên Marketing và Kinh tế",
        "topic": "laptop",
        "tags": ["sinh viên", "marketing", "kinh tế", "văn phòng", "pin lâu"],
        "status": "published",
        "content": (
            "Sinh viên ngành Marketing, Truyền thông và Kinh tế thường làm việc nhiều với "
            "trình duyệt mở nhiều tab, bộ Office (Word, Excel, PowerPoint), thuyết trình nhóm, "
            "chỉnh sửa ảnh/Canva cơ bản và dựng video ngắn mức nhẹ.\n\n"
            "1. RAM tối thiểu 16GB (hoặc 8GB nhưng ưu tiên nâng cấp được): đủ chạy mượt "
            "trình duyệt nhiều tab cùng lúc với PowerPoint, Figma/Canva.\n\n"
            "2. Ổ cứng SSD từ 512GB trở lên: đủ lưu tài liệu học tập, slide, file thiết kế và ảnh.\n\n"
            "3. CPU từ Intel Core i5 / Core Ultra 5 / Core 5 hoặc AMD Ryzen 5 (hay Apple M1/M2 trở lên): "
            "đáp ứng tốt đa nhiệm văn phòng và chỉnh sửa media nhẹ mà không bị giật lag.\n\n"
            "4. Màn hình 14 đến 15.6 inch Full HD (tấm nền IPS), độ phủ màu tốt và chống chói: "
            "giúp màu sắc ấn phẩm truyền thông trung thực và đỡ mỏi mắt khi học lâu.\n\n"
            "5. Trọng lượng nhẹ khoảng 1.1 đến 1.6 kg và pin từ 7-8 giờ trở lên: tiện mang đi học, "
            "họp nhóm và thực tập cả ngày không cần mang sạc nặng."
        ),
    },
    {
        "slug": "laptop-sinh-vien-cntt-lap-trinh",
        "title": "Tiêu chí chọn laptop cho sinh viên CNTT, Lập trình và Kỹ thuật",
        "topic": "laptop",
        "tags": ["sinh viên", "CNTT", "lập trình", "kỹ thuật", "Docker"],
        "status": "published",
        "content": (
            "Sinh viên Công nghệ Thông tin, Lập trình và Kỹ thuật cần máy ổn định khi biên dịch code, "
            "chạy IDE (VS Code, IntelliJ), cơ sở dữ liệu cục bộ hoặc máy ảo/Docker.\n\n"
            "1. RAM tối thiểu 16GB là bắt buộc để chạy đồng thời IDE, Docker, PostgreSQL và trình duyệt; "
            "nếu học AI, dữ liệu hoặc chạy nhiều máy ảo nên ưu tiên 24GB-32GB hoặc máy có khe nâng cấp RAM.\n\n"
            "2. CPU đa nhân hiệu năng tốt như Intel Core i5/i7 dòng H hoặc Core Ultra, AMD Ryzen 5/7 dòng HS, "
            "hoặc Apple Silicon M-series.\n\n"
            "3. Ổ cứng SSD NVMe tối thiểu 512GB (khuyên dùng 1TB nếu cài nhiều SDK, Android Studio, Docker image).\n\n"
            "4. Bàn phím gõ êm, hành trình phím tốt, màn hình sắc nét từ Full HD trở lên và tản nhiệt ổn định "
            "giúp làm việc nhiều giờ liên tục không bị quá nhiệt hay giảm xung."
        ),
    },
    {
        "slug": "thiet-bi-cho-nguoi-lon-tuoi",
        "title": "Tiêu chí chọn điện thoại và máy tính bảng cho người lớn tuổi",
        "topic": "smartphone",
        "tags": ["người lớn tuổi", "ông bà", "bố mẹ", "dễ dùng", "pin lâu"],
        "status": "published",
        "content": (
            "Khi chọn điện thoại hoặc máy tính bảng cho người lớn tuổi (bố mẹ, ông bà), "
            "ưu tiên hàng đầu là sự dễ nhìn, dễ thao tác, âm lượng rõ ràng và pin bền bỉ, "
            "không cần chạy đua cấu hình gaming.\n\n"
            "1. Màn hình lớn, sáng rõ và hỗ trợ tăng cỡ chữ: điện thoại nên từ 6.5 inch trở lên, "
            "máy tính bảng từ 10-11 inch để đọc báo, xem YouTube và gọi video cho con cháu thoải mái.\n\n"
            "2. Pin dung lượng cao (từ 5000mAh trở lên với điện thoại, từ 7000mAh trở lên với tablet) "
            "để dùng 1.5-2 ngày mới phải sạc một lần, tránh bất tiện quên sạc.\n\n"
            "3. Loa ngoài to, rõ ràng (ưu tiên loa kép stereo) giúp nghe cuộc gọi video và tin tức dễ dàng.\n\n"
            "4. Giao diện đơn giản, ổn định, ít quảng cáo rác; bộ nhớ từ 128GB và RAM 4-8GB là đủ mượt "
            "cho Zalo, gọi video, đọc báo và chụp ảnh kỷ niệm gia đình."
        ),
    },
    {
        "slug": "huong-dan-chon-ram-va-ssd",
        "title": "Hướng dẫn chọn dung lượng RAM và ổ cứng SSD phù hợp nhu cầu",
        "topic": "general",
        "tags": ["RAM", "SSD", "lưu trữ", "cấu hình", "nâng cấp"],
        "status": "published",
        "content": (
            "Lựa chọn đúng dung lượng RAM và bộ nhớ giúp tiết kiệm chi phí mà máy vẫn mượt trong 3-5 năm.\n\n"
            "- RAM 8GB: phù hợp nhu cầu cơ bản như lướt web, Word/Excel nhẹ, học online hoặc điện thoại tầm trung.\n"
            "- RAM 16GB: mức tiêu chuẩn tối ưu hiện nay cho laptop văn phòng, sinh viên các ngành kinh tế, marketing, "
            "lập trình và đa nhiệm nhiều ứng dụng cùng lúc.\n"
            "- RAM 24GB-32GB trở lên: dành cho dựng video nặng, đồ họa 3D, lập trình AI/dữ liệu hoặc chạy nhiều máy ảo.\n\n"
            "- Bộ nhớ 128GB (điện thoại/tablet): đủ cho người dùng phổ thông ít quay video 4K.\n"
            "- Bộ nhớ 256GB: phù hợp điện thoại chụp ảnh nhiều hoặc laptop chỉ dùng tài liệu văn phòng/lưu đám mây.\n"
            "- SSD 512GB trở lên: khuyến nghị cho mọi laptop học tập và làm việc lâu dài."
        ),
    },
    {
        "slug": "laptop-van-phong-mong-nhe-pin-lau",
        "title": "Tiêu chí chọn laptop văn phòng mỏng nhẹ, pin lâu và bảo vệ mắt",
        "topic": "laptop",
        "tags": ["văn phòng", "mỏng nhẹ", "di động", "pin lâu", "màn hình"],
        "status": "published",
        "content": (
            "Người làm văn phòng hay di chuyển giữa công ty, quán cà phê và gặp khách hàng cần một chiếc laptop "
            "gọn nhẹ nhưng vẫn bền bỉ suốt ngày làm việc.\n\n"
            "1. Trọng lượng lý tưởng từ 1.0 kg đến 1.5 kg, thiết kế gọn gàng dễ bỏ vừa balo hoặc túi xách.\n\n"
            "2. Thời lượng pin thực tế từ 8 giờ trở lên và hỗ trợ sạc nhanh Type-C (PD) để dùng chung sạc gọn nhẹ.\n\n"
            "3. Màn hình tỉ lệ 16:10 hoặc Full HD IPS chống chói (Anti-Glare), chứng nhận giảm ánh sáng xanh "
            "giúp đọc văn bản, bảng tính dễ chịu hơn.\n\n"
            "4. Cổng kết nối đầy đủ (USB-C, USB-A, HDMI) và webcam rõ nét để họp trực tuyến thuận tiện."
        ),
    },
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _format_ts(value: object) -> str:
    if value is None:
        return ""
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def hash_password(password: str) -> str:
    """Hash password with PBKDF2-HMAC-SHA256 and random 16-byte salt."""
    if not password or len(password) < 4:
        raise ValueError("Mật khẩu phải có ít nhất 4 ký tự.")
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        _PBKDF2_ITERATIONS,
    )
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify password against stored PBKDF2-HMAC-SHA256 hash safely."""
    try:
        scheme, iter_raw, salt_hex, digest_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_raw)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except (ValueError, TypeError):
        return False
    actual = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iterations,
    )
    return hmac.compare_digest(actual, expected)


def slugify_title(title: str) -> str:
    """Chuyển tiêu đề tiếng Việt sang slug ASCII an toàn cho URL/Chroma."""
    normalized = unicodedata.normalize("NFKD", title.strip())
    ascii_text = (
        normalized.replace("đ", "d")
        .replace("Đ", "D")
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
    )
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text).strip("-")
    return slug or f"bai-viet-{secrets.token_hex(3)}"


def _user_from_row(row: dict) -> dict:
    return {
        "user_id": int(row["user_id"]),
        "username": row["username"],
        "full_name": row["full_name"],
        "role": row["role"],
        "is_active": bool(row["is_active"]),
        "created_at": _format_ts(row["created_at"]),
        "updated_at": _format_ts(row["updated_at"]),
        "last_login_at": _format_ts(row.get("last_login_at")),
    }


def _article_from_row(row: dict) -> dict:
    raw_tags = row.get("tags_json") or "[]"
    try:
        parsed_tags = json.loads(raw_tags)
        tags = [str(t) for t in parsed_tags] if isinstance(parsed_tags, list) else []
    except json.JSONDecodeError:
        tags = []
    return {
        "article_id": int(row["article_id"]),
        "slug": row["slug"],
        "title": row["title"],
        "topic": row["topic"],
        "tags": tags,
        "content": row["content"],
        "source_filename": row.get("source_filename") or "",
        "status": row["status"],
        "created_by": row.get("created_by") or "",
        "updated_by": row.get("updated_by") or "",
        "created_at": _format_ts(row["created_at"]),
        "updated_at": _format_ts(row["updated_at"]),
    }


def _audit_from_row(row: dict) -> dict:
    raw_details = row.get("details_json") or "{}"
    try:
        details = json.loads(raw_details)
        if not isinstance(details, dict):
            details = {}
    except json.JSONDecodeError:
        details = {}
    return {
        "log_id": int(row["log_id"]),
        "user_id": int(row["user_id"]) if row.get("user_id") is not None else None,
        "username": row["username"],
        "action": row["action"],
        "entity_type": row["entity_type"],
        "entity_id": row["entity_id"],
        "summary": row["summary"],
        "details": details,
        "created_at": _format_ts(row["created_at"]),
    }


def _sync_settings_from_row(row: dict) -> dict:
    try:
        retailers = json.loads(row.get("retailers_json") or '["all"]')
        if not isinstance(retailers, list) or not retailers:
            retailers = ["all"]
    except json.JSONDecodeError:
        retailers = ["all"]
    return {
        "setting_key": row["setting_key"],
        "enabled": bool(row["enabled"]),
        "interval_hours": int(row["interval_hours"]),
        "retailers": [str(item) for item in retailers],
        "rebuild_index_on_change": bool(row["rebuild_index_on_change"]),
        "last_run_at": _format_ts(row.get("last_run_at")),
        "next_run_at": _format_ts(row.get("next_run_at")),
        "updated_at": _format_ts(row["updated_at"]),
        "updated_by": row.get("updated_by") or "",
    }


def ensure_bootstrap_admin(database_url: str | None = None) -> dict:
    """Create initial admin account if admin_users table has no records."""
    initialize_database(database_url)
    username = admin_bootstrap_username()
    password = admin_bootstrap_password()
    now = _now_iso()
    with closing(connect_database(database_url)) as connection:
        with connection.transaction():
            existing_count = connection.execute(
                "SELECT COUNT(*) AS count FROM admin_users"
            ).fetchone()["count"]
            if existing_count == 0:
                row = connection.execute(
                    """
                    INSERT INTO admin_users (
                        username, full_name, role, password_hash,
                        is_active, created_at, updated_at
                    ) VALUES (%s, %s, 'admin', %s, TRUE, %s, %s)
                    RETURNING user_id, username, full_name, role, is_active,
                              created_at, updated_at, last_login_at
                    """,
                    (username, "Quản trị viên hệ thống", hash_password(password), now, now),
                ).fetchone()
                return _user_from_row(row)
            row = connection.execute(
                """
                SELECT user_id, username, full_name, role, is_active,
                       created_at, updated_at, last_login_at
                FROM admin_users
                ORDER BY user_id ASC
                LIMIT 1
                """
            ).fetchone()
            return _user_from_row(row)


def create_admin_user(
    *,
    username: str,
    password: str,
    full_name: str = "",
    role: str = "editor",
    is_active: bool = True,
    database_url: str | None = None,
) -> dict:
    clean_username = username.strip()
    if not re.fullmatch(r"[a-zA-Z0-9_.-]{3,32}", clean_username):
        raise ValueError("Tên đăng nhập phải dài 3-32 ký tự (chữ, số, '.', '_', '-').")
    if role not in ADMIN_ROLES:
        raise ValueError(f"Vai trò không hợp lệ: {role!r}. Phải thuộc {ADMIN_ROLES}.")
    initialize_database(database_url)
    now = _now_iso()
    password_hash = hash_password(password)
    with closing(connect_database(database_url)) as connection:
        try:
            row = connection.execute(
                """
                INSERT INTO admin_users (
                    username, full_name, role, password_hash,
                    is_active, created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING user_id, username, full_name, role, is_active,
                          created_at, updated_at, last_login_at
                """,
                (clean_username, full_name.strip(), role, password_hash, is_active, now, now),
            ).fetchone()
        except psycopg.errors.UniqueViolation as exc:
            raise ValueError(f"Tài khoản '{clean_username}' đã tồn tại.") from exc
    return _user_from_row(row)


def authenticate_admin_user(
    username: str,
    password: str,
    database_url: str | None = None,
) -> dict | None:
    clean_username = username.strip()
    if not clean_username or not password:
        return None
    initialize_database(database_url)
    with closing(connect_database(database_url)) as connection:
        row = connection.execute(
            """
            SELECT user_id, username, full_name, role, password_hash, is_active,
                   created_at, updated_at, last_login_at
            FROM admin_users
            WHERE lower(username) = lower(%s)
            """,
            (clean_username,),
        ).fetchone()
        if row is None or not row["is_active"]:
            return None
        if not verify_password(password, row["password_hash"]):
            return None
        now = _now_iso()
        updated = connection.execute(
            """
            UPDATE admin_users SET last_login_at = %s
            WHERE user_id = %s
            RETURNING user_id, username, full_name, role, is_active,
                      created_at, updated_at, last_login_at
            """,
            (now, row["user_id"]),
        ).fetchone()
    return _user_from_row(updated)


def get_admin_user(user_id: int, database_url: str | None = None) -> dict | None:
    initialize_database(database_url)
    with closing(connect_database(database_url)) as connection:
        row = connection.execute(
            """
            SELECT user_id, username, full_name, role, is_active,
                   created_at, updated_at, last_login_at
            FROM admin_users
            WHERE user_id = %s
            """,
            (user_id,),
        ).fetchone()
    return _user_from_row(row) if row is not None else None


def list_admin_users(database_url: str | None = None) -> list[dict]:
    initialize_database(database_url)
    with closing(connect_database(database_url)) as connection:
        rows = connection.execute(
            """
            SELECT user_id, username, full_name, role, is_active,
                   created_at, updated_at, last_login_at
            FROM admin_users
            ORDER BY user_id ASC
            """
        ).fetchall()
    return [_user_from_row(row) for row in rows]


def update_admin_user(
    user_id: int,
    *,
    full_name: str | None = None,
    role: str | None = None,
    is_active: bool | None = None,
    password: str | None = None,
    database_url: str | None = None,
) -> dict | None:
    if role is not None and role not in ADMIN_ROLES:
        raise ValueError(f"Vai trò không hợp lệ: {role!r}.")
    initialize_database(database_url)
    with closing(connect_database(database_url)) as connection:
        with connection.transaction():
            current = connection.execute(
                """
                SELECT user_id, username, full_name, role, is_active
                FROM admin_users
                WHERE user_id = %s FOR UPDATE
                """,
                (user_id,),
            ).fetchone()
            if current is None:
                return None

            target_role = role if role is not None else current["role"]
            target_active = is_active if is_active is not None else bool(current["is_active"])
            if current["role"] == "admin" and current["is_active"]:
                if target_role != "admin" or not target_active:
                    other_admins = connection.execute(
                        """
                        SELECT COUNT(*) AS count
                        FROM admin_users
                        WHERE role = 'admin' AND is_active = TRUE AND user_id <> %s
                        """,
                        (user_id,),
                    ).fetchone()["count"]
                    if other_admins == 0:
                        raise ValueError("Không thể hạ quyền hoặc khóa quản trị viên cuối cùng.")

            updates = ["updated_at = %s"]
            params: list[object] = [_now_iso()]
            if full_name is not None:
                updates.append("full_name = %s")
                params.append(full_name.strip())
            if role is not None:
                updates.append("role = %s")
                params.append(role)
            if is_active is not None:
                updates.append("is_active = %s")
                params.append(bool(is_active))
            if password:
                updates.append("password_hash = %s")
                params.append(hash_password(password))
            params.append(user_id)

            updated = connection.execute(
                f"""
                UPDATE admin_users SET {', '.join(updates)}
                WHERE user_id = %s
                RETURNING user_id, username, full_name, role, is_active,
                          created_at, updated_at, last_login_at
                """,
                params,
            ).fetchone()
    return _user_from_row(updated)


def change_user_password(
    user_id: int,
    *,
    current_password: str,
    new_password: str,
    database_url: str | None = None,
) -> bool:
    initialize_database(database_url)
    with closing(connect_database(database_url)) as connection:
        row = connection.execute(
            "SELECT password_hash FROM admin_users WHERE user_id = %s",
            (user_id,),
        ).fetchone()
        if row is None or not verify_password(current_password, row["password_hash"]):
            return False
        connection.execute(
            "UPDATE admin_users SET password_hash = %s, updated_at = %s WHERE user_id = %s",
            (hash_password(new_password), _now_iso(), user_id),
        )
    return True


def create_admin_session(
    user_id: int,
    *,
    ttl_hours: int | None = None,
    database_url: str | None = None,
) -> dict:
    initialize_database(database_url)
    token = secrets.token_urlsafe(32)
    hours = ttl_hours if ttl_hours is not None else admin_session_ttl_hours()
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(hours=max(1, hours))
    with closing(connect_database(database_url)) as connection:
        connection.execute(
            """
            INSERT INTO admin_sessions (session_token, user_id, created_at, expires_at)
            VALUES (%s, %s, %s, %s)
            """,
            (token, user_id, now.isoformat(), expires_at.isoformat()),
        )
    return {"session_token": token, "expires_at": expires_at.isoformat()}


def get_admin_session_user(
    session_token: str,
    database_url: str | None = None,
) -> dict | None:
    if not session_token:
        return None
    initialize_database(database_url)
    now_iso = _now_iso()
    with closing(connect_database(database_url)) as connection:
        row = connection.execute(
            """
            SELECT u.user_id, u.username, u.full_name, u.role, u.is_active,
                   u.created_at, u.updated_at, u.last_login_at
            FROM admin_sessions s
            JOIN admin_users u ON u.user_id = s.user_id
            WHERE s.session_token = %s
              AND s.expires_at > %s
              AND u.is_active = TRUE
            """,
            (session_token, now_iso),
        ).fetchone()
    return _user_from_row(row) if row is not None else None


def delete_admin_session(
    session_token: str,
    database_url: str | None = None,
) -> None:
    if not session_token:
        return
    initialize_database(database_url)
    with closing(connect_database(database_url)) as connection:
        connection.execute(
            "DELETE FROM admin_sessions WHERE session_token = %s",
            (session_token,),
        )


def prune_expired_admin_sessions(database_url: str | None = None) -> int:
    initialize_database(database_url)
    with closing(connect_database(database_url)) as connection:
        cursor = connection.execute(
            "DELETE FROM admin_sessions WHERE expires_at <= %s",
            (_now_iso(),),
        )
        return int(cursor.rowcount or 0)


def record_audit_log(
    *,
    user_id: int | None,
    username: str,
    action: str,
    entity_type: str,
    entity_id: str = "",
    summary: str = "",
    details: dict | None = None,
    database_url: str | None = None,
) -> dict:
    initialize_database(database_url)
    now = _now_iso()
    details_json = json.dumps(details or {}, ensure_ascii=False)
    with closing(connect_database(database_url)) as connection:
        row = connection.execute(
            """
            INSERT INTO audit_logs (
                user_id, username, action, entity_type, entity_id,
                summary, details_json, created_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING log_id, user_id, username, action, entity_type, entity_id,
                      summary, details_json, created_at
            """,
            (
                user_id,
                username.strip() or "system",
                action.strip(),
                entity_type.strip(),
                str(entity_id),
                summary.strip(),
                details_json,
                now,
            ),
        ).fetchone()
    return _audit_from_row(row)


def list_audit_logs(
    *,
    limit: int = 100,
    entity_type: str | None = None,
    username: str | None = None,
    database_url: str | None = None,
) -> list[dict]:
    if limit <= 0:
        return []
    initialize_database(database_url)
    clauses: list[str] = []
    params: list[object] = []
    if entity_type:
        clauses.append("entity_type = %s")
        params.append(entity_type)
    if username:
        clauses.append("lower(username) = lower(%s)")
        params.append(username)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    with closing(connect_database(database_url)) as connection:
        rows = connection.execute(
            f"""
            SELECT log_id, user_id, username, action, entity_type, entity_id,
                   summary, details_json, created_at
            FROM audit_logs
            {where_sql}
            ORDER BY log_id DESC
            LIMIT %s
            """,
            params,
        ).fetchall()
    return [_audit_from_row(row) for row in rows]


def create_knowledge_article(
    *,
    title: str,
    content: str,
    topic: str = "general",
    tags: Sequence[str] | None = None,
    status: str = "draft",
    slug: str | None = None,
    source_filename: str = "",
    actor_username: str = "",
    database_url: str | None = None,
) -> dict:
    clean_title = title.strip()
    clean_content = content.strip()
    if not clean_title:
        raise ValueError("Tiêu đề bài viết không được để trống.")
    if not clean_content:
        raise ValueError("Nội dung bài viết không được để trống.")
    if status not in ARTICLE_STATUSES:
        raise ValueError(f"Trạng thái bài viết không hợp lệ: {status!r}.")

    clean_tags = [str(tag).strip() for tag in (tags or []) if str(tag).strip()]
    base_slug = slugify_title(slug.strip() if slug and slug.strip() else clean_title)
    initialize_database(database_url)
    now = _now_iso()

    with closing(connect_database(database_url)) as connection:
        candidate_slug = base_slug
        suffix = 2
        while connection.execute(
            "SELECT 1 FROM knowledge_articles WHERE slug = %s",
            (candidate_slug,),
        ).fetchone():
            candidate_slug = f"{base_slug}-{suffix}"
            suffix += 1

        row = connection.execute(
            """
            INSERT INTO knowledge_articles (
                slug, title, topic, tags_json, content, source_filename,
                status, created_by, updated_by, created_at, updated_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING article_id, slug, title, topic, tags_json, content,
                      source_filename, status, created_by, updated_by,
                      created_at, updated_at
            """,
            (
                candidate_slug,
                clean_title,
                topic.strip() or "general",
                json.dumps(clean_tags, ensure_ascii=False),
                clean_content,
                source_filename.strip(),
                status,
                actor_username.strip(),
                actor_username.strip(),
                now,
                now,
            ),
        ).fetchone()
    return _article_from_row(row)


def update_knowledge_article(
    article_id: int,
    *,
    title: str | None = None,
    topic: str | None = None,
    tags: Sequence[str] | None = None,
    content: str | None = None,
    status: str | None = None,
    source_filename: str | None = None,
    actor_username: str = "",
    database_url: str | None = None,
) -> dict | None:
    if status is not None and status not in ARTICLE_STATUSES:
        raise ValueError(f"Trạng thái bài viết không hợp lệ: {status!r}.")
    if title is not None and not title.strip():
        raise ValueError("Tiêu đề bài viết không được để trống.")
    if content is not None and not content.strip():
        raise ValueError("Nội dung bài viết không được để trống.")

    initialize_database(database_url)
    updates = ["updated_at = %s", "updated_by = %s"]
    params: list[object] = [_now_iso(), actor_username.strip()]
    if title is not None:
        updates.append("title = %s")
        params.append(title.strip())
    if topic is not None:
        updates.append("topic = %s")
        params.append(topic.strip() or "general")
    if tags is not None:
        clean_tags = [str(tag).strip() for tag in tags if str(tag).strip()]
        updates.append("tags_json = %s")
        params.append(json.dumps(clean_tags, ensure_ascii=False))
    if content is not None:
        updates.append("content = %s")
        params.append(content.strip())
    if status is not None:
        updates.append("status = %s")
        params.append(status)
    if source_filename is not None:
        updates.append("source_filename = %s")
        params.append(source_filename.strip())
    params.append(article_id)

    with closing(connect_database(database_url)) as connection:
        row = connection.execute(
            f"""
            UPDATE knowledge_articles SET {', '.join(updates)}
            WHERE article_id = %s
            RETURNING article_id, slug, title, topic, tags_json, content,
                      source_filename, status, created_by, updated_by,
                      created_at, updated_at
            """,
            params,
        ).fetchone()
    return _article_from_row(row) if row is not None else None


def get_knowledge_article(
    article_id: int,
    database_url: str | None = None,
) -> dict | None:
    initialize_database(database_url)
    with closing(connect_database(database_url)) as connection:
        row = connection.execute(
            """
            SELECT article_id, slug, title, topic, tags_json, content,
                   source_filename, status, created_by, updated_by,
                   created_at, updated_at
            FROM knowledge_articles
            WHERE article_id = %s
            """,
            (article_id,),
        ).fetchone()
    return _article_from_row(row) if row is not None else None


def list_knowledge_articles(
    *,
    status: str | None = None,
    topic: str | None = None,
    search: str | None = None,
    database_url: str | None = None,
) -> list[dict]:
    initialize_database(database_url)
    clauses: list[str] = []
    params: list[object] = []
    if status:
        clauses.append("status = %s")
        params.append(status)
    if topic:
        clauses.append("topic = %s")
        params.append(topic)
    if search and search.strip():
        pattern = f"%{search.strip()}%"
        clauses.append("(title ILIKE %s OR content ILIKE %s OR tags_json ILIKE %s)")
        params.extend([pattern, pattern, pattern])
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with closing(connect_database(database_url)) as connection:
        rows = connection.execute(
            f"""
            SELECT article_id, slug, title, topic, tags_json, content,
                   source_filename, status, created_by, updated_by,
                   created_at, updated_at
            FROM knowledge_articles
            {where_sql}
            ORDER BY updated_at DESC, article_id DESC
            """,
            params,
        ).fetchall()
    return [_article_from_row(row) for row in rows]


def delete_knowledge_article(
    article_id: int,
    database_url: str | None = None,
) -> bool:
    initialize_database(database_url)
    with closing(connect_database(database_url)) as connection:
        cursor = connection.execute(
            "DELETE FROM knowledge_articles WHERE article_id = %s",
            (article_id,),
        )
        return bool(cursor.rowcount and cursor.rowcount > 0)


def seed_default_knowledge_articles(database_url: str | None = None) -> int:
    """Insert built-in advisory guides only when knowledge_articles is empty."""
    initialize_database(database_url)
    with closing(connect_database(database_url)) as connection:
        existing_count = connection.execute(
            "SELECT COUNT(*) AS count FROM knowledge_articles"
        ).fetchone()["count"]
        if existing_count > 0:
            return 0
    inserted = 0
    for item in DEFAULT_KNOWLEDGE_ARTICLES:
        create_knowledge_article(
            slug=str(item["slug"]),
            title=str(item["title"]),
            topic=str(item["topic"]),
            tags=list(item["tags"]),  # type: ignore[arg-type]
            content=str(item["content"]),
            status=str(item["status"]),
            actor_username="system",
            database_url=database_url,
        )
        inserted += 1
    return inserted


def get_sync_settings(database_url: str | None = None) -> dict:
    """Return persistent auto-sync schedule configuration (creating default row if missing)."""
    initialize_database(database_url)
    now = _now_iso()
    with closing(connect_database(database_url)) as connection:
        with connection.transaction():
            connection.execute(
                """
                INSERT INTO sync_settings (
                    setting_key, enabled, interval_hours, retailers_json,
                    rebuild_index_on_change, updated_at, updated_by
                ) VALUES (%s, FALSE, 12, '["all"]', TRUE, %s, 'system')
                ON CONFLICT (setting_key) DO NOTHING
                """,
                (_SYNC_KEY, now),
            )
            row = connection.execute(
                "SELECT * FROM sync_settings WHERE setting_key = %s",
                (_SYNC_KEY,),
            ).fetchone()
    assert row is not None
    return _sync_settings_from_row(row)


def update_sync_settings(
    *,
    enabled: bool | None = None,
    interval_hours: int | None = None,
    retailers: Sequence[str] | None = None,
    rebuild_index_on_change: bool | None = None,
    last_run_at: str | None = None,
    next_run_at: str | None = None,
    actor_username: str = "",
    database_url: str | None = None,
) -> dict:
    current = get_sync_settings(database_url)
    new_enabled = current["enabled"] if enabled is None else bool(enabled)
    new_interval = (
        current["interval_hours"]
        if interval_hours is None
        else max(1, min(168, int(interval_hours)))
    )
    new_retailers = (
        list(retailers) if retailers is not None and list(retailers) else current["retailers"]
    )
    new_rebuild = (
        current["rebuild_index_on_change"]
        if rebuild_index_on_change is None
        else bool(rebuild_index_on_change)
    )
    new_last_run = current["last_run_at"] or None if last_run_at is None else (last_run_at or None)
    if next_run_at is not None:
        new_next_run: str | None = next_run_at or None
    elif enabled is not None or interval_hours is not None:
        if new_enabled:
            new_next_run = (datetime.now(timezone.utc) + timedelta(hours=new_interval)).isoformat()
        else:
            new_next_run = None
    else:
        new_next_run = current["next_run_at"] or None

    with closing(connect_database(database_url)) as connection:
        row = connection.execute(
            """
            UPDATE sync_settings SET
                enabled = %s,
                interval_hours = %s,
                retailers_json = %s,
                rebuild_index_on_change = %s,
                last_run_at = %s,
                next_run_at = %s,
                updated_at = %s,
                updated_by = %s
            WHERE setting_key = %s
            RETURNING *
            """,
            (
                new_enabled,
                new_interval,
                json.dumps(new_retailers, ensure_ascii=False),
                new_rebuild,
                new_last_run,
                new_next_run,
                _now_iso(),
                actor_username.strip() or "system",
                _SYNC_KEY,
            ),
        ).fetchone()
    assert row is not None
    return _sync_settings_from_row(row)
