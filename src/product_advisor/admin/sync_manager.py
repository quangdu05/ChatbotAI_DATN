"""Điều phối đồng bộ ChromaDB tăng dần, full reindex và lập lịch cập nhật tự động."""

from __future__ import annotations

import logging
import threading
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Sequence

from sentence_transformers import SentenceTransformer

from product_advisor.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    KNOWLEDGE_COLLECTION_NAME,
    LOGS_DIR,
)
from product_advisor.db.admin_repository import (
    get_sync_settings,
    list_knowledge_articles,
    record_audit_log,
    update_sync_settings,
)
from product_advisor.db.repository import load_product_rows
from product_advisor.ingestion.retailers import retailer_keys
from product_advisor.ingestion.service import refresh_retailer
from product_advisor.rag.index import (
    build_index,
    delete_product_from_index,
    get_chroma_stats,
    rows_to_documents,
    sync_single_product,
)
from product_advisor.rag.knowledge import (
    delete_article_from_chroma,
    rebuild_knowledge_index,
    sync_article_to_chroma,
)


def _setup_sync_logger() -> logging.Logger:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("product_advisor.admin.sync")
    if not logger.handlers:
        handler = logging.FileHandler(LOGS_DIR / "admin_sync.log", encoding="utf-8")
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


class KnowledgeSyncManager:
    """Quản lý embedding model, đồng bộ vector ChromaDB và tác vụ lập lịch nền."""

    def __init__(
        self,
        *,
        database_url: str | None = None,
        chroma_dir: Path = CHROMA_DIR,
    ) -> None:
        self.database_url = database_url
        self.chroma_dir = chroma_dir
        self._model_lock = threading.Lock()
        self._embedding_model: SentenceTransformer | None = None
        self._job_lock = threading.Lock()
        self._running = False
        self._current_job: str = ""
        self._started_at: str = ""
        self._finished_at: str = ""
        self._last_result: dict | None = None
        self._logs: deque[str] = deque(maxlen=200)
        self._stop_event = threading.Event()
        self._scheduler_thread: threading.Thread | None = None
        self._logger = _setup_sync_logger()

    def _get_embedding_model(self) -> SentenceTransformer:
        if self._embedding_model is None:
            with self._model_lock:
                if self._embedding_model is None:
                    self._embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        return self._embedding_model

    def _append_log(self, line: str) -> None:
        stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
        entry = f"[{stamp}] {line}"
        self._logs.append(entry)
        self._logger.info(line)

    def sync_product(self, row: dict) -> str:
        """Đồng bộ tức thì một sản phẩm vừa thêm/sửa lên ChromaDB."""
        model = self._get_embedding_model()
        action = sync_single_product(
            row,
            model,
            chroma_dir=self.chroma_dir,
            collection_name=COLLECTION_NAME,
        )
        self._append_log(f"Đồng bộ sản phẩm {row.get('id')}: {action}")
        return action

    def sync_products_batch(self, rows: Sequence[dict]) -> dict[str, int]:
        """Đồng bộ nhanh một lô sản phẩm sau khi import CSV."""
        model = self._get_embedding_model()
        upserted = 0
        deleted = 0
        for row in rows:
            action = sync_single_product(
                row,
                model,
                chroma_dir=self.chroma_dir,
                collection_name=COLLECTION_NAME,
            )
            if action == "upserted":
                upserted += 1
            else:
                deleted += 1
        self._append_log(f"Đồng bộ batch CSV: {upserted} upsert, {deleted} delete")
        return {"upserted": upserted, "deleted": deleted}

    def delete_product(self, product_id: str) -> None:
        delete_product_from_index(
            product_id,
            chroma_dir=self.chroma_dir,
            collection_name=COLLECTION_NAME,
        )
        self._append_log(f"Đã gỡ vector sản phẩm {product_id}")

    def sync_article(self, article: dict) -> int:
        """Đồng bộ tức thì một bài viết tư vấn lên collection advisory_knowledge."""
        model = self._get_embedding_model()
        count = sync_article_to_chroma(
            article,
            model,
            chroma_dir=self.chroma_dir,
            collection_name=KNOWLEDGE_COLLECTION_NAME,
        )
        self._append_log(
            f"Đồng bộ cẩm nang #{article.get('article_id')} ({article.get('status')}): {count} đoạn"
        )
        return count

    def delete_article(self, article_id: int) -> None:
        delete_article_from_chroma(
            article_id,
            chroma_dir=self.chroma_dir,
            collection_name=KNOWLEDGE_COLLECTION_NAME,
        )
        self._append_log(f"Đã gỡ vector cẩm nang #{article_id}")

    def rebuild_all_sync(self, *, target: str = "all") -> dict:
        """Đồng bộ toàn bộ vector catalog sản phẩm và/hoặc kho cẩm nang tại chỗ."""
        model = self._get_embedding_model()
        result: dict[str, int] = {}
        if target in {"all", "products"}:
            rows = load_product_rows(self.database_url)
            docs = rows_to_documents(rows, "postgresql#products")
            collection = build_index(
                docs,
                model,
                chroma_dir=self.chroma_dir,
                collection_name=COLLECTION_NAME,
            )
            result["products_indexed"] = int(collection.count())
            self._append_log(
                f"Đồng bộ toàn bộ catalog sản phẩm: {result['products_indexed']} vector"
            )
        if target in {"all", "articles"}:
            articles = list_knowledge_articles(database_url=self.database_url)
            chunks = rebuild_knowledge_index(
                articles,
                model,
                chroma_dir=self.chroma_dir,
                collection_name=KNOWLEDGE_COLLECTION_NAME,
            )
            result["knowledge_chunks"] = chunks
            self._append_log(f"Đồng bộ toàn bộ kho cẩm nang: {chunks} đoạn")
        return result

    def _run_refresh_worker(
        self,
        *,
        retailer: str,
        rebuild_index: bool,
        actor_username: str,
        actor_user_id: int | None,
        scheduled: bool,
    ) -> None:
        try:
            selected = retailer_keys() if retailer == "all" else (retailer,)
            total_succeeded = 0
            total_changed = 0
            total_failures = 0
            for key in selected:
                self._append_log(f"Bắt đầu quét giá & tồn kho cho nhà bán lẻ '{key}'...")
                succeeded, changed, failures = refresh_retailer(
                    key,
                    event_callback=self._append_log,
                )
                total_succeeded += succeeded
                total_changed += changed
                total_failures += len(failures)
                self._append_log(
                    f"Hoàn tất '{key}': {succeeded} ok, {changed} thay đổi, {len(failures)} lỗi"
                )

            reindexed = 0
            if rebuild_index and total_changed > 0:
                rebuild_info = self.rebuild_all_sync(target="products")
                reindexed = int(rebuild_info.get("products_indexed", 0))

            now_dt = datetime.now(timezone.utc)
            settings = get_sync_settings(self.database_url)
            next_run = (
                (now_dt + timedelta(hours=settings["interval_hours"])).isoformat()
                if settings["enabled"]
                else ""
            )
            update_sync_settings(
                last_run_at=now_dt.isoformat(),
                next_run_at=next_run,
                actor_username=actor_username,
                database_url=self.database_url,
            )

            summary = {
                "job": "refresh",
                "retailer": retailer,
                "succeeded": total_succeeded,
                "changed": total_changed,
                "failures": total_failures,
                "reindexed": reindexed,
                "scheduled": scheduled,
            }
            self._last_result = summary
            record_audit_log(
                user_id=actor_user_id,
                username=actor_username,
                action="scheduled_refresh" if scheduled else "manual_refresh",
                entity_type="sync",
                entity_id=retailer,
                summary=(
                    f"Cập nhật giá {retailer}: {total_succeeded} ok, "
                    f"{total_changed} đổi, {total_failures} lỗi, rebuild={reindexed}"
                ),
                details=summary,
                database_url=self.database_url,
            )
        except Exception as exc:
            self._append_log(f"Lỗi chạy đồng bộ giá: {type(exc).__name__}: {exc}")
            self._last_result = {"job": "refresh", "error": str(exc)}
        finally:
            self._finished_at = datetime.now(timezone.utc).isoformat()
            with self._job_lock:
                self._running = False

    def _run_reindex_worker(
        self,
        *,
        target: str,
        actor_username: str,
        actor_user_id: int | None,
    ) -> None:
        try:
            self._append_log(f"Bắt đầu đồng bộ ChromaDB ({target})...")
            summary = self.rebuild_all_sync(target=target)
            summary["job"] = "reindex"
            summary["target"] = target
            self._last_result = summary
            record_audit_log(
                user_id=actor_user_id,
                username=actor_username,
                action="reindex_chroma",
                entity_type="sync",
                entity_id=target,
                summary=f"Đồng bộ ChromaDB ({target}): {summary}",
                details=summary,
                database_url=self.database_url,
            )
        except Exception as exc:
            self._append_log(f"Lỗi đồng bộ ChromaDB: {type(exc).__name__}: {exc}")
            self._last_result = {"job": "reindex", "error": str(exc)}
        finally:
            self._finished_at = datetime.now(timezone.utc).isoformat()
            with self._job_lock:
                self._running = False

    def start_refresh_job(
        self,
        *,
        retailer: str = "all",
        rebuild_index: bool = True,
        actor_username: str = "admin",
        actor_user_id: int | None = None,
        scheduled: bool = False,
    ) -> bool:
        with self._job_lock:
            if self._running:
                return False
            self._running = True
            self._current_job = f"refresh:{retailer}"
            self._started_at = datetime.now(timezone.utc).isoformat()
            self._finished_at = ""
        thread = threading.Thread(
            target=self._run_refresh_worker,
            kwargs={
                "retailer": retailer,
                "rebuild_index": rebuild_index,
                "actor_username": actor_username,
                "actor_user_id": actor_user_id,
                "scheduled": scheduled,
            },
            daemon=True,
        )
        thread.start()
        return True

    def start_reindex_job(
        self,
        *,
        target: str = "all",
        actor_username: str = "admin",
        actor_user_id: int | None = None,
    ) -> bool:
        with self._job_lock:
            if self._running:
                return False
            self._running = True
            self._current_job = f"reindex:{target}"
            self._started_at = datetime.now(timezone.utc).isoformat()
            self._finished_at = ""
        thread = threading.Thread(
            target=self._run_reindex_worker,
            kwargs={
                "target": target,
                "actor_username": actor_username,
                "actor_user_id": actor_user_id,
            },
            daemon=True,
        )
        thread.start()
        return True

    def get_status(self) -> dict:
        return {
            "running": self._running,
            "current_job": self._current_job,
            "started_at": self._started_at,
            "finished_at": self._finished_at,
            "last_result": self._last_result,
            "logs": list(self._logs)[-80:],
            "chroma": get_chroma_stats(self.chroma_dir),
        }

    def _scheduler_loop(self) -> None:
        while not self._stop_event.wait(60):
            try:
                settings = get_sync_settings(self.database_url)
                if not settings.get("enabled"):
                    continue
                next_raw = settings.get("next_run_at") or ""
                now_dt = datetime.now(timezone.utc)
                due = not next_raw
                if next_raw:
                    try:
                        due = datetime.fromisoformat(next_raw) <= now_dt
                    except ValueError:
                        due = True
                if due:
                    retailers = settings.get("retailers") or ["all"]
                    retailer = str(retailers[0] if retailers else "all")
                    self.start_refresh_job(
                        retailer=retailer,
                        rebuild_index=bool(settings.get("rebuild_index_on_change", True)),
                        actor_username="scheduler",
                        actor_user_id=None,
                        scheduled=True,
                    )
            except Exception as exc:
                self._logger.warning("Lỗi kiểm tra lịch đồng bộ tự động: %s", exc)

    def start_scheduler(self) -> None:
        if self._scheduler_thread is not None and self._scheduler_thread.is_alive():
            return
        self._stop_event.clear()
        self._scheduler_thread = threading.Thread(
            target=self._scheduler_loop,
            name="ProductAdvisorAdminScheduler",
            daemon=True,
        )
        self._scheduler_thread.start()

    def stop_scheduler(self) -> None:
        self._stop_event.set()
        if self._scheduler_thread is not None and self._scheduler_thread.is_alive():
            self._scheduler_thread.join(timeout=2.0)
