"""Ứng dụng FastAPI cung cấp REST API + giao diện Web Quản trị tri thức."""

from __future__ import annotations

import csv
import io
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from product_advisor.admin.auth import (
    SESSION_COOKIE_NAME,
    clear_session_cookie,
    get_current_user,
    get_database_url,
    require_roles,
    set_session_cookie,
)
from product_advisor.admin.staging import build_candidate_draft, list_staging_candidates
from product_advisor.admin.sync_manager import KnowledgeSyncManager
from product_advisor.catalog.preparation import normalize_product_row
from product_advisor.catalog.schema import CANONICAL_COLUMNS, SUPPORTED_CATEGORIES
from product_advisor.config import CHROMA_DIR, STAGING_RETAIL_DIR
from product_advisor.db.admin_repository import (
    ADMIN_ROLES,
    ARTICLE_STATUSES,
    authenticate_admin_user,
    change_user_password,
    create_admin_session,
    create_admin_user,
    create_knowledge_article,
    delete_admin_session,
    delete_knowledge_article,
    ensure_bootstrap_admin,
    get_knowledge_article,
    get_sync_settings,
    list_admin_users,
    list_audit_logs,
    list_knowledge_articles,
    prune_expired_admin_sessions,
    record_audit_log,
    seed_default_knowledge_articles,
    update_admin_user,
    update_knowledge_article,
    update_sync_settings,
)
from product_advisor.db.repository import (
    delete_product,
    get_catalog_stats,
    get_product_by_id,
    get_product_price_history,
    import_product_rows,
    list_crawl_errors,
    list_crawl_runs,
    load_product_rows,
    next_product_id,
    update_product_status,
    validate_database_rows,
)
from product_advisor.db.schema import initialize_database
from product_advisor.ingestion.retailers import retailer_keys
from product_advisor.rag.knowledge import extract_text_from_uploaded_file


STATIC_DIR = Path(__file__).resolve().parent / "static"


class LoginRequest(BaseModel):
    username: str
    password: str


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str = Field(min_length=4)


class ProductStatusRequest(BaseModel):
    availability_status: str


class ArticleCreateRequest(BaseModel):
    title: str
    topic: str = "general"
    tags: list[str] = Field(default_factory=list)
    content: str
    status: str = "draft"
    source_filename: str = ""


class ArticleUpdateRequest(BaseModel):
    title: str | None = None
    topic: str | None = None
    tags: list[str] | None = None
    content: str | None = None
    status: str | None = None
    source_filename: str | None = None


class ArticleStatusRequest(BaseModel):
    status: str


class SyncSettingsRequest(BaseModel):
    enabled: bool
    interval_hours: int = Field(ge=1, le=168)
    retailers: list[str] = Field(default_factory=lambda: ["all"])
    rebuild_index_on_change: bool = True


class SyncTriggerRequest(BaseModel):
    retailer: str = "all"
    rebuild_index: bool = True
    target: str = "all"


class AdminUserCreateRequest(BaseModel):
    username: str
    password: str = Field(min_length=4)
    full_name: str = ""
    role: str = "editor"
    is_active: bool = True


class AdminUserUpdateRequest(BaseModel):
    full_name: str | None = None
    role: str | None = None
    is_active: bool | None = None
    password: str | None = None


def _sync_manager(app: FastAPI) -> KnowledgeSyncManager:
    return app.state.sync_manager


def _safe_sync_product(manager: KnowledgeSyncManager, row: dict) -> str:
    try:
        return manager.sync_product(row)
    except Exception as exc:
        return f"error: {exc}"


def _safe_sync_article(manager: KnowledgeSyncManager, article: dict) -> int:
    try:
        return manager.sync_article(article)
    except Exception:
        return 0


def create_admin_app(
    *,
    database_url: str | None = None,
    chroma_dir: Path = CHROMA_DIR,
    staging_dir: Path = STAGING_RETAIL_DIR,
    enable_scheduler: bool = True,
    bootstrap_db: bool = True,
    sync_manager: Any | None = None,
) -> FastAPI:
    """Khởi tạo ứng dụng FastAPI quản trị tri thức."""
    manager = sync_manager or KnowledgeSyncManager(
        database_url=database_url,
        chroma_dir=chroma_dir,
    )

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        if bootstrap_db:
            initialize_database(database_url)
            ensure_bootstrap_admin(database_url)
            seed_default_knowledge_articles(database_url)
            prune_expired_admin_sessions(database_url)
        if enable_scheduler:
            manager.start_scheduler()
        try:
            yield
        finally:
            if enable_scheduler:
                manager.stop_scheduler()

    app = FastAPI(
        title="Product Advisor Knowledge Admin API",
        version="1.0.0",
        description=(
            "API quản trị Catalog sản phẩm (33 cột), Kho tài liệu tư vấn chung, "
            "phân quyền RBAC, nhật ký thao tác và đồng bộ tự động ChromaDB."
        ),
        lifespan=lifespan,
    )
    app.state.database_url = database_url
    app.state.chroma_dir = chroma_dir
    app.state.staging_dir = staging_dir
    app.state.sync_manager = manager

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index():
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Không tìm thấy giao diện quản trị.")
        return FileResponse(str(index_path))

    # ==================== AUTH ====================

    @app.post("/api/auth/login")
    def api_login(payload: LoginRequest, response: Response):
        user = authenticate_admin_user(
            payload.username,
            payload.password,
            database_url=database_url,
        )
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Sai tên đăng nhập hoặc mật khẩu (hoặc tài khoản đã bị khóa).",
            )
        session = create_admin_session(user["user_id"], database_url=database_url)
        set_session_cookie(response, session["session_token"])
        record_audit_log(
            user_id=user["user_id"],
            username=user["username"],
            action="login",
            entity_type="auth",
            entity_id=str(user["user_id"]),
            summary=f"{user['username']} ({user['role']}) đăng nhập trang quản trị",
            database_url=database_url,
        )
        return {"user": user, "expires_at": session["expires_at"]}

    @app.post("/api/auth/logout")
    def api_logout(
        request: Request,
        response: Response,
        user: dict = Depends(get_current_user),
    ):
        token = request.cookies.get(SESSION_COOKIE_NAME, "").strip()
        if token:
            delete_admin_session(token, database_url=database_url)
        clear_session_cookie(response)
        record_audit_log(
            user_id=user["user_id"],
            username=user["username"],
            action="logout",
            entity_type="auth",
            entity_id=str(user["user_id"]),
            summary=f"{user['username']} đăng xuất",
            database_url=database_url,
        )
        return {"ok": True}

    @app.get("/api/auth/me")
    def api_me(user: dict = Depends(get_current_user)):
        return {"user": user}

    @app.post("/api/auth/change-password")
    def api_change_password(
        payload: ChangePasswordRequest,
        user: dict = Depends(get_current_user),
    ):
        try:
            ok = change_user_password(
                user["user_id"],
                current_password=payload.current_password,
                new_password=payload.new_password,
                database_url=database_url,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not ok:
            raise HTTPException(status_code=400, detail="Mật khẩu hiện tại không đúng.")
        record_audit_log(
            user_id=user["user_id"],
            username=user["username"],
            action="change_password",
            entity_type="user",
            entity_id=str(user["user_id"]),
            summary=f"{user['username']} tự đổi mật khẩu",
            database_url=database_url,
        )
        return {"ok": True}

    # ==================== DASHBOARD ====================

    @app.get("/api/dashboard")
    def api_dashboard(_user: dict = Depends(get_current_user)):
        catalog = get_catalog_stats(database_url)
        articles = list_knowledge_articles(database_url=database_url)
        article_counts = {
            "total": len(articles),
            "published": sum(1 for item in articles if item["status"] == "published"),
            "draft": sum(1 for item in articles if item["status"] == "draft"),
            "archived": sum(1 for item in articles if item["status"] == "archived"),
        }
        sync_status = _sync_manager(app).get_status()
        sync_settings = get_sync_settings(database_url)
        crawl_runs = list_crawl_runs(limit=10, database_url=database_url)
        crawl_errors = list_crawl_errors(limit=20, database_url=database_url)
        return {
            "catalog": catalog,
            "articles": article_counts,
            "sync_status": sync_status,
            "sync_settings": sync_settings,
            "crawl_runs": crawl_runs,
            "crawl_errors": crawl_errors,
            "retailers": list(retailer_keys()),
        }

    # ==================== PRODUCTS (CATALOG 33 COLUMNS) ====================

    @app.get("/api/products")
    def api_list_products(
        category: str | None = None,
        brand: str | None = None,
        status_filter: str | None = Query(default=None, alias="status"),
        q: str | None = None,
        _user: dict = Depends(get_current_user),
    ):
        rows = load_product_rows(database_url)
        clean_q = (q or "").strip().casefold()
        clean_cat = (category or "").strip().casefold()
        clean_brand = (brand or "").strip().casefold()
        clean_status = (status_filter or "").strip().casefold()

        filtered: list[dict] = []
        for row in rows:
            if clean_cat and row["category"].casefold() != clean_cat:
                continue
            if clean_brand and row["brand"].casefold() != clean_brand:
                continue
            if clean_status and row["availability_status"].casefold() != clean_status:
                continue
            if clean_q:
                haystack = (
                    f"{row['id']} {row['brand']} {row['model']} "
                    f"{row['processor']} {row['recommended_for']}"
                ).casefold()
                if clean_q not in haystack:
                    continue
            filtered.append(row)

        brands = sorted({row["brand"] for row in rows if row.get("brand")})
        return {
            "items": filtered,
            "total": len(filtered),
            "brands": brands,
            "columns": list(CANONICAL_COLUMNS),
        }

    @app.get("/api/products/next-id")
    def api_next_product_id(
        category: str = Query(default="laptop"),
        _user: dict = Depends(require_roles("admin", "editor")),
    ):
        try:
            suggested = next_product_id(category, database_url=database_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"category": category.casefold(), "next_id": suggested}

    @app.get("/api/products/export/csv")
    def api_export_products_csv(user: dict = Depends(get_current_user)):
        rows = load_product_rows(database_url)
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=CANONICAL_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
        payload = buf.getvalue().encode("utf-8-sig")
        record_audit_log(
            user_id=user["user_id"],
            username=user["username"],
            action="export_csv",
            entity_type="product",
            entity_id="all",
            summary=f"Xuất CSV catalog ({len(rows)} sản phẩm)",
            database_url=database_url,
        )
        return Response(
            content=payload,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="products_export.csv"'},
        )

    @app.post("/api/products/import/csv")
    async def api_import_products_csv(
        file: UploadFile = File(...),
        dry_run: bool = Query(default=False),
        user: dict = Depends(require_roles("admin", "editor")),
    ):
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="File CSV đang rỗng.")
        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw_bytes.decode("utf-8", errors="replace")

        parsed_rows = list(csv.DictReader(io.StringIO(text)))
        if not parsed_rows:
            raise HTTPException(status_code=400, detail="File CSV không có dòng dữ liệu nào.")

        normalized_batch = [normalize_product_row(row) for row in parsed_rows]
        existing_rows = load_product_rows(database_url)
        merged = {row["id"]: row for row in existing_rows}
        merged.update({row["id"]: row for row in normalized_batch})
        issues = validate_database_rows(list(merged.values()))
        issue_dicts = [
            {"product_id": i.product_id, "field": i.field, "message": i.message}
            for i in issues
        ]

        if dry_run or issues:
            return {
                "dry_run": True,
                "valid": len(issues) == 0,
                "total_rows": len(normalized_batch),
                "issue_count": len(issue_dicts),
                "issues": issue_dicts[:100],
            }

        try:
            imported_count = import_product_rows(parsed_rows, database_url=database_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        sync_summary = _sync_manager(app).sync_products_batch(normalized_batch)
        record_audit_log(
            user_id=user["user_id"],
            username=user["username"],
            action="import_csv",
            entity_type="product",
            entity_id=file.filename or "upload.csv",
            summary=f"Import CSV {imported_count} sản phẩm từ '{file.filename}'",
            details={"count": imported_count, "chroma": sync_summary},
            database_url=database_url,
        )
        return {
            "dry_run": False,
            "valid": True,
            "imported_count": imported_count,
            "chroma_sync": sync_summary,
        }

    @app.get("/api/products/{product_id}")
    def api_get_product(product_id: str, _user: dict = Depends(get_current_user)):
        product = get_product_by_id(product_id, database_url=database_url)
        if product is None:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy sản phẩm {product_id}.")
        history = get_product_price_history(product_id, limit=25, database_url=database_url)
        return {"product": product, "history": history}

    @app.post("/api/products", status_code=status.HTTP_201_CREATED)
    def api_create_product(
        payload: dict[str, Any],
        user: dict = Depends(require_roles("admin", "editor")),
    ):
        row = {col: str(payload.get(col) or "").strip() for col in CANONICAL_COLUMNS}
        if not row["id"]:
            cat = row["category"].casefold()
            if cat not in SUPPORTED_CATEGORIES:
                raise HTTPException(status_code=400, detail="Thiếu hoặc sai category.")
            row["id"] = next_product_id(cat, database_url=database_url)
        if get_product_by_id(row["id"], database_url=database_url) is not None:
            raise HTTPException(
                status_code=409,
                detail=f"Mã sản phẩm '{row['id']}' đã tồn tại.",
            )
        normalized = normalize_product_row(row)
        try:
            import_product_rows([normalized], database_url=database_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        saved = get_product_by_id(normalized["id"], database_url=database_url) or normalized
        sync_action = _safe_sync_product(_sync_manager(app), saved)
        record_audit_log(
            user_id=user["user_id"],
            username=user["username"],
            action="create",
            entity_type="product",
            entity_id=saved["id"],
            summary=f"Thêm sản phẩm {saved['id']} ({saved['brand']} {saved['model']})",
            details={"chroma_sync": sync_action},
            database_url=database_url,
        )
        return {"product": saved, "chroma_sync": sync_action}

    @app.put("/api/products/{product_id}")
    def api_update_product(
        product_id: str,
        payload: dict[str, Any],
        user: dict = Depends(require_roles("admin", "editor")),
    ):
        existing = get_product_by_id(product_id, database_url=database_url)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy sản phẩm {product_id}.")
        merged = dict(existing)
        for col in CANONICAL_COLUMNS:
            if col == "id":
                continue
            if col in payload:
                merged[col] = str(payload.get(col) or "").strip()
        merged["id"] = product_id
        normalized = normalize_product_row(merged)
        try:
            import_product_rows([normalized], database_url=database_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        saved = get_product_by_id(product_id, database_url=database_url) or normalized
        sync_action = _safe_sync_product(_sync_manager(app), saved)
        record_audit_log(
            user_id=user["user_id"],
            username=user["username"],
            action="update",
            entity_type="product",
            entity_id=product_id,
            summary=f"Cập nhật sản phẩm {product_id} ({saved['brand']} {saved['model']})",
            details={"chroma_sync": sync_action},
            database_url=database_url,
        )
        return {"product": saved, "chroma_sync": sync_action}

    @app.patch("/api/products/{product_id}/status")
    def api_update_product_status(
        product_id: str,
        payload: ProductStatusRequest,
        user: dict = Depends(require_roles("admin", "editor")),
    ):
        try:
            updated = update_product_status(
                product_id,
                payload.availability_status,
                database_url=database_url,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy sản phẩm {product_id}.")

        sync_action = _safe_sync_product(_sync_manager(app), updated)
        record_audit_log(
            user_id=user["user_id"],
            username=user["username"],
            action="change_status",
            entity_type="product",
            entity_id=product_id,
            summary=f"Đổi trạng thái {product_id} -> {updated['availability_status']}",
            details={"availability_status": updated["availability_status"], "chroma_sync": sync_action},
            database_url=database_url,
        )
        return {"product": updated, "chroma_sync": sync_action}

    @app.delete("/api/products/{product_id}")
    def api_delete_product(
        product_id: str,
        user: dict = Depends(require_roles("admin")),
    ):
        existing = get_product_by_id(product_id, database_url=database_url)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy sản phẩm {product_id}.")
        deleted = delete_product(product_id, database_url=database_url)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Không thể xóa sản phẩm {product_id}.")
        _sync_manager(app).delete_product(product_id)
        record_audit_log(
            user_id=user["user_id"],
            username=user["username"],
            action="hard_delete",
            entity_type="product",
            entity_id=product_id,
            summary=f"Xóa vĩnh viễn sản phẩm {product_id} ({existing['brand']} {existing['model']})",
            database_url=database_url,
        )
        return {"ok": True, "deleted_id": product_id}

    # ==================== STAGING CANDIDATES ====================

    @app.get("/api/staging/candidates")
    def api_list_staging_candidates(
        retailer: str | None = None,
        category: str | None = None,
        only_new: bool = False,
        q: str | None = None,
        _user: dict = Depends(get_current_user),
    ):
        items = list_staging_candidates(
            staging_dir=app.state.staging_dir,
            database_url=database_url,
            retailer=retailer,
            category=category,
            only_new=only_new,
            query=q,
        )
        return {"items": items, "total": len(items)}

    @app.get("/api/staging/candidates/{retailer}/{sku}/draft")
    def api_staging_candidate_draft(
        retailer: str,
        sku: str,
        _user: dict = Depends(require_roles("admin", "editor")),
    ):
        draft = build_candidate_draft(
            retailer,
            sku,
            staging_dir=app.state.staging_dir,
            database_url=database_url,
        )
        if draft is None:
            raise HTTPException(
                status_code=404,
                detail=f"Không tìm thấy ứng viên staging {retailer}/{sku}.",
            )
        return {"draft": draft}

    # ==================== KNOWLEDGE ARTICLES ====================

    @app.get("/api/articles")
    def api_list_articles(
        status_filter: str | None = Query(default=None, alias="status"),
        topic: str | None = None,
        q: str | None = None,
        _user: dict = Depends(get_current_user),
    ):
        items = list_knowledge_articles(
            status=status_filter or None,
            topic=topic or None,
            search=q,
            database_url=database_url,
        )
        return {
            "items": items,
            "total": len(items),
            "statuses": list(ARTICLE_STATUSES),
        }

    @app.post("/api/articles/extract-file")
    async def api_extract_article_file(
        file: UploadFile = File(...),
        _user: dict = Depends(require_roles("admin", "editor")),
    ):
        raw_bytes = await file.read()
        try:
            suggested_title, extracted_text = extract_text_from_uploaded_file(
                file.filename or "tai-lieu.txt",
                raw_bytes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "filename": file.filename or "",
            "suggested_title": suggested_title,
            "content": extracted_text,
        }

    @app.get("/api/articles/{article_id}")
    def api_get_article(article_id: int, _user: dict = Depends(get_current_user)):
        article = get_knowledge_article(article_id, database_url=database_url)
        if article is None:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy bài viết #{article_id}.")
        return {"article": article}

    @app.post("/api/articles", status_code=status.HTTP_201_CREATED)
    def api_create_article(
        payload: ArticleCreateRequest,
        user: dict = Depends(require_roles("admin", "editor")),
    ):
        try:
            article = create_knowledge_article(
                title=payload.title,
                topic=payload.topic,
                tags=payload.tags,
                content=payload.content,
                status=payload.status,
                source_filename=payload.source_filename,
                actor_username=user["username"],
                database_url=database_url,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        chunks_indexed = _safe_sync_article(_sync_manager(app), article)
        record_audit_log(
            user_id=user["user_id"],
            username=user["username"],
            action="create",
            entity_type="article",
            entity_id=str(article["article_id"]),
            summary=f"Tạo cẩm nang #{article['article_id']}: {article['title']} ({article['status']})",
            details={"chunks_indexed": chunks_indexed},
            database_url=database_url,
        )
        return {"article": article, "chunks_indexed": chunks_indexed}

    @app.put("/api/articles/{article_id}")
    def api_update_article(
        article_id: int,
        payload: ArticleUpdateRequest,
        user: dict = Depends(require_roles("admin", "editor")),
    ):
        try:
            article = update_knowledge_article(
                article_id,
                title=payload.title,
                topic=payload.topic,
                tags=payload.tags,
                content=payload.content,
                status=payload.status,
                source_filename=payload.source_filename,
                actor_username=user["username"],
                database_url=database_url,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if article is None:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy bài viết #{article_id}.")

        chunks_indexed = _safe_sync_article(_sync_manager(app), article)
        record_audit_log(
            user_id=user["user_id"],
            username=user["username"],
            action="update",
            entity_type="article",
            entity_id=str(article_id),
            summary=f"Cập nhật cẩm nang #{article_id}: {article['title']} ({article['status']})",
            details={"chunks_indexed": chunks_indexed},
            database_url=database_url,
        )
        return {"article": article, "chunks_indexed": chunks_indexed}

    @app.patch("/api/articles/{article_id}/status")
    def api_update_article_status(
        article_id: int,
        payload: ArticleStatusRequest,
        user: dict = Depends(require_roles("admin", "editor")),
    ):
        try:
            article = update_knowledge_article(
                article_id,
                status=payload.status,
                actor_username=user["username"],
                database_url=database_url,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if article is None:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy bài viết #{article_id}.")

        chunks_indexed = _safe_sync_article(_sync_manager(app), article)
        record_audit_log(
            user_id=user["user_id"],
            username=user["username"],
            action="change_status",
            entity_type="article",
            entity_id=str(article_id),
            summary=f"Đổi trạng thái cẩm nang #{article_id} -> {article['status']}",
            details={"chunks_indexed": chunks_indexed},
            database_url=database_url,
        )
        return {"article": article, "chunks_indexed": chunks_indexed}

    @app.delete("/api/articles/{article_id}")
    def api_delete_article(
        article_id: int,
        user: dict = Depends(require_roles("admin")),
    ):
        existing = get_knowledge_article(article_id, database_url=database_url)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy bài viết #{article_id}.")
        delete_knowledge_article(article_id, database_url=database_url)
        _sync_manager(app).delete_article(article_id)
        record_audit_log(
            user_id=user["user_id"],
            username=user["username"],
            action="hard_delete",
            entity_type="article",
            entity_id=str(article_id),
            summary=f"Xóa vĩnh viễn cẩm nang #{article_id}: {existing['title']}",
            database_url=database_url,
        )
        return {"ok": True, "deleted_id": article_id}

    # ==================== SYNC & SCHEDULER ====================

    @app.get("/api/sync/status")
    def api_sync_status(_user: dict = Depends(get_current_user)):
        return {
            "status": _sync_manager(app).get_status(),
            "settings": get_sync_settings(database_url),
            "crawl_runs": list_crawl_runs(limit=10, database_url=database_url),
            "crawl_errors": list_crawl_errors(limit=20, database_url=database_url),
        }

    @app.put("/api/sync/settings")
    def api_update_sync_settings(
        payload: SyncSettingsRequest,
        user: dict = Depends(require_roles("admin")),
    ):
        updated = update_sync_settings(
            enabled=payload.enabled,
            interval_hours=payload.interval_hours,
            retailers=payload.retailers,
            rebuild_index_on_change=payload.rebuild_index_on_change,
            actor_username=user["username"],
            database_url=database_url,
        )
        record_audit_log(
            user_id=user["user_id"],
            username=user["username"],
            action="update_sync_settings",
            entity_type="sync",
            entity_id="default",
            summary=(
                f"Cấu hình lịch đồng bộ: enabled={updated['enabled']}, "
                f"interval={updated['interval_hours']}h"
            ),
            details=updated,
            database_url=database_url,
        )
        return {"settings": updated}

    @app.post("/api/sync/refresh")
    def api_trigger_refresh(
        payload: SyncTriggerRequest,
        user: dict = Depends(require_roles("admin")),
    ):
        started = _sync_manager(app).start_refresh_job(
            retailer=payload.retailer,
            rebuild_index=payload.rebuild_index,
            actor_username=user["username"],
            actor_user_id=user["user_id"],
            scheduled=False,
        )
        if not started:
            raise HTTPException(
                status_code=409,
                detail="Đang có tiến trình đồng bộ khác đang chạy. Vui lòng đợi hoàn tất.",
            )
        return {"started": True, "job": f"refresh:{payload.retailer}"}

    @app.post("/api/sync/reindex")
    def api_trigger_reindex(
        payload: SyncTriggerRequest,
        user: dict = Depends(require_roles("admin")),
    ):
        target = payload.target if payload.target in {"all", "products", "articles"} else "all"
        started = _sync_manager(app).start_reindex_job(
            target=target,
            actor_username=user["username"],
            actor_user_id=user["user_id"],
        )
        if not started:
            raise HTTPException(
                status_code=409,
                detail="Đang có tiến trình đồng bộ khác đang chạy. Vui lòng đợi hoàn tất.",
            )
        return {"started": True, "job": f"reindex:{target}"}

    # ==================== USERS & AUDIT LOGS ====================

    @app.get("/api/users")
    def api_list_users(_user: dict = Depends(require_roles("admin"))):
        return {
            "items": list_admin_users(database_url=database_url),
            "roles": list(ADMIN_ROLES),
        }

    @app.post("/api/users", status_code=status.HTTP_201_CREATED)
    def api_create_user(
        payload: AdminUserCreateRequest,
        user: dict = Depends(require_roles("admin")),
    ):
        try:
            created = create_admin_user(
                username=payload.username,
                password=payload.password,
                full_name=payload.full_name,
                role=payload.role,
                is_active=payload.is_active,
                database_url=database_url,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        record_audit_log(
            user_id=user["user_id"],
            username=user["username"],
            action="create_user",
            entity_type="user",
            entity_id=str(created["user_id"]),
            summary=f"Tạo tài khoản '{created['username']}' ({created['role']})",
            database_url=database_url,
        )
        return {"user": created}

    @app.patch("/api/users/{user_id}")
    def api_update_user(
        user_id: int,
        payload: AdminUserUpdateRequest,
        user: dict = Depends(require_roles("admin")),
    ):
        try:
            updated = update_admin_user(
                user_id,
                full_name=payload.full_name,
                role=payload.role,
                is_active=payload.is_active,
                password=payload.password,
                database_url=database_url,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy tài khoản #{user_id}.")
        record_audit_log(
            user_id=user["user_id"],
            username=user["username"],
            action="update_user",
            entity_type="user",
            entity_id=str(user_id),
            summary=f"Cập nhật tài khoản '{updated['username']}' (role={updated['role']}, active={updated['is_active']})",
            database_url=database_url,
        )
        return {"user": updated}

    @app.get("/api/audit-logs")
    def api_list_audit_logs(
        limit: int = Query(default=100, ge=1, le=500),
        entity_type: str | None = None,
        username: str | None = None,
        _user: dict = Depends(get_current_user),
    ):
        items = list_audit_logs(
            limit=limit,
            entity_type=entity_type or None,
            username=username or None,
            database_url=database_url,
        )
        return {"items": items, "total": len(items)}

    return app
