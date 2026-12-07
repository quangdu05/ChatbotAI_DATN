"""Unit tests cho FastAPI Knowledge Admin API và RBAC."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from product_advisor.admin.app import create_admin_app
from tests.unit.test_catalog import complete_product


class _FakeSyncManager:
    def __init__(self) -> None:
        self.synced_products: list[str] = []
        self.deleted_products: list[str] = []
        self.synced_articles: list[int] = []
        self.deleted_articles: list[int] = []
        self.batch_calls: int = 0
        self.refresh_calls: list[dict] = []
        self.reindex_calls: list[dict] = []

    def sync_product(self, row: dict) -> str:
        self.synced_products.append(row["id"])
        return "upserted"

    def sync_products_batch(self, rows) -> dict:
        self.batch_calls += 1
        return {"upserted": len(list(rows)), "deleted": 0}

    def delete_product(self, product_id: str) -> None:
        self.deleted_products.append(product_id)

    def sync_article(self, article: dict) -> int:
        self.synced_articles.append(int(article["article_id"]))
        return 2

    def delete_article(self, article_id: int) -> None:
        self.deleted_articles.append(int(article_id))

    def start_refresh_job(self, **kwargs) -> bool:
        self.refresh_calls.append(kwargs)
        return True

    def start_reindex_job(self, **kwargs) -> bool:
        self.reindex_calls.append(kwargs)
        return True

    def get_status(self) -> dict:
        return {
            "running": False,
            "current_job": "",
            "started_at": "",
            "finished_at": "",
            "last_result": None,
            "logs": [],
            "chroma": {"product_count": 98, "knowledge_chunk_count": 10},
        }


def _sample_row(product_id: str = "LAP001") -> dict:
    row = complete_product("laptop", product_id)
    today = date.today().isoformat()
    row.update(
        {
            "spec_verified_at": today,
            "price_checked_at": today,
            "availability_checked_at": today,
        }
    )
    return row


class AdminApiUnitTests(unittest.TestCase):
    def _build_client(self, staging_dir: Path | None = None) -> tuple[TestClient, _FakeSyncManager]:
        fake_sync = _FakeSyncManager()
        app = create_admin_app(
            enable_scheduler=False,
            bootstrap_db=False,
            sync_manager=fake_sync,
            staging_dir=staging_dir or Path(tempfile.gettempdir()),
        )
        return TestClient(app), fake_sync

    def test_auth_required_login_and_logout(self):
        client, _ = self._build_client()
        self.assertEqual(client.get("/api/dashboard").status_code, 401)
        self.assertEqual(client.get("/").status_code, 200)

        fake_user = {
            "user_id": 1,
            "username": "admin",
            "full_name": "Admin",
            "role": "admin",
            "is_active": True,
        }
        with (
            patch("product_advisor.admin.app.authenticate_admin_user", return_value=fake_user),
            patch(
                "product_advisor.admin.app.create_admin_session",
                return_value={"session_token": "tok-123", "expires_at": "2026-12-01T00:00:00Z"},
            ),
            patch("product_advisor.admin.app.record_audit_log"),
            patch("product_advisor.admin.auth.get_admin_session_user", return_value=fake_user),
            patch("product_advisor.admin.app.delete_admin_session") as mock_del,
        ):
            login_resp = client.post(
                "/api/auth/login",
                json={"username": "admin", "password": "secret"},
            )
            self.assertEqual(login_resp.status_code, 200)
            self.assertEqual(login_resp.json()["user"]["username"], "admin")
            self.assertEqual(client.get("/api/auth/me").status_code, 200)

            logout_resp = client.post("/api/auth/logout")
            self.assertEqual(logout_resp.status_code, 200)
            mock_del.assert_called_once()

    def test_rbac_permissions_matrix_and_product_article_crud(self):
        client, fake_sync = self._build_client()
        sample = _sample_row("LAP001")
        article = {
            "article_id": 1,
            "slug": "cam-nang",
            "title": "Cẩm nang",
            "topic": "laptop",
            "tags": ["sinh viên"],
            "content": "Nội dung hướng dẫn.",
            "source_filename": "",
            "status": "published",
            "created_by": "editor01",
            "updated_by": "editor01",
            "created_at": "",
            "updated_at": "",
        }

        viewer_user = {"user_id": 3, "username": "viewer01", "full_name": "Viewer", "role": "viewer", "is_active": True}
        editor_user = {"user_id": 2, "username": "editor01", "full_name": "Editor", "role": "editor", "is_active": True}
        admin_user = {"user_id": 1, "username": "admin", "full_name": "Admin", "role": "admin", "is_active": True}

        with (
            patch("product_advisor.admin.app.load_product_rows", return_value=[sample]),
            patch("product_advisor.admin.app.get_product_by_id", side_effect=[sample, sample, sample]),
            patch("product_advisor.admin.app.update_product_status", return_value={**sample, "availability_status": "out_of_stock"}),
            patch("product_advisor.admin.app.delete_product", return_value=True),
            patch("product_advisor.admin.app.create_knowledge_article", return_value=article),
            patch("product_advisor.admin.app.get_knowledge_article", return_value=article),
            patch("product_advisor.admin.app.delete_knowledge_article", return_value=True),
            patch("product_advisor.admin.app.list_audit_logs", return_value=[]),
            patch("product_advisor.admin.app.list_admin_users", return_value=[admin_user]),
            patch("product_advisor.admin.app.update_sync_settings", return_value={"enabled": True, "interval_hours": 12, "retailers": ["all"], "rebuild_index_on_change": True}),
            patch("product_advisor.admin.app.record_audit_log"),
        ):
            client.cookies.set("pa_admin_session", "tok")

            # VIEWER: read allowed, write forbidden
            with patch("product_advisor.admin.auth.get_admin_session_user", return_value=viewer_user):
                self.assertEqual(client.get("/api/products").status_code, 200)
                self.assertEqual(client.get("/api/audit-logs").status_code, 200)
                self.assertEqual(client.post("/api/products", json=sample).status_code, 403)
                self.assertEqual(
                    client.post(
                        "/api/articles",
                        json={"title": "T", "content": "C", "status": "published"},
                    ).status_code,
                    403,
                )
                self.assertEqual(client.get("/api/users").status_code, 403)

            # EDITOR: create/status allowed, hard delete & admin settings forbidden
            with patch("product_advisor.admin.auth.get_admin_session_user", return_value=editor_user):
                res_status = client.patch(
                    "/api/products/LAP001/status",
                    json={"availability_status": "out_of_stock"},
                )
                self.assertEqual(res_status.status_code, 200)
                self.assertEqual(fake_sync.synced_products, ["LAP001"])

                res_art = client.post(
                    "/api/articles",
                    json={"title": "Cẩm nang", "content": "Nội dung hướng dẫn.", "status": "published"},
                )
                self.assertEqual(res_art.status_code, 201)
                self.assertEqual(fake_sync.synced_articles, [1])

                self.assertEqual(client.delete("/api/products/LAP001").status_code, 403)
                self.assertEqual(client.delete("/api/articles/1").status_code, 403)
                self.assertEqual(client.post("/api/sync/refresh", json={}).status_code, 403)
                self.assertEqual(client.get("/api/users").status_code, 403)

            # ADMIN: hard delete, sync trigger, users allowed
            with patch("product_advisor.admin.auth.get_admin_session_user", return_value=admin_user):
                self.assertEqual(client.delete("/api/products/LAP001").status_code, 200)
                self.assertEqual(fake_sync.deleted_products, ["LAP001"])
                self.assertEqual(client.delete("/api/articles/1").status_code, 200)
                self.assertEqual(fake_sync.deleted_articles, [1])
                self.assertEqual(
                    client.put(
                        "/api/sync/settings",
                        json={"enabled": True, "interval_hours": 12, "retailers": ["all"], "rebuild_index_on_change": True},
                    ).status_code,
                    200,
                )
                self.assertEqual(client.post("/api/sync/refresh", json={"retailer": "all"}).status_code, 200)
                self.assertEqual(len(fake_sync.refresh_calls), 1)
                self.assertEqual(client.get("/api/users").status_code, 200)

    def test_csv_dry_run_article_file_extract_and_staging_draft(self):
        with tempfile.TemporaryDirectory() as tmp:
            staging_dir = Path(tmp)
            (staging_dir / "fpt_candidates.json").write_text(
                json.dumps(
                    {
                        "collected_at": "2026-11-28",
                        "retailer": "fpt",
                        "candidates": [
                            {
                                "name": "Asus Vivobook 15 16GB 512GB",
                                "brand": "Asus",
                                "category": "laptop",
                                "sku": "SKU-900",
                                "sale_price_vnd": 15990000,
                                "canonical_url": "https://fptshop.com.vn/laptop/asus-vivobook-15",
                                "variants": [{"sku": "SKU-900", "name": "16GB 512GB", "in_stock": True}],
                                "retailer_key": "fpt",
                                "retailer_name": "FPT Shop",
                            }
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            client, _ = self._build_client(staging_dir=staging_dir)
            editor_user = {"user_id": 2, "username": "editor01", "full_name": "Editor", "role": "editor", "is_active": True}
            client.cookies.set("pa_admin_session", "tok")

            with (
                patch("product_advisor.admin.auth.get_admin_session_user", return_value=editor_user),
                patch("product_advisor.admin.staging.load_retailer_offers", return_value=[]),
                patch("product_advisor.admin.staging.next_product_id", return_value="LAP050"),
                patch("product_advisor.admin.app.load_product_rows", return_value=[]),
            ):
                stg = client.get("/api/staging/candidates?only_new=true")
                self.assertEqual(stg.status_code, 200)
                self.assertEqual(stg.json()["total"], 1)

                draft = client.get("/api/staging/candidates/fpt/SKU-900/draft")
                self.assertEqual(draft.status_code, 200)
                self.assertEqual(draft.json()["draft"]["id"], "LAP050")
                self.assertEqual(draft.json()["draft"]["ram"], "16GB")

                extract = client.post(
                    "/api/articles/extract-file",
                    files={
                        "file": (
                            "huong-dan.md",
                            "# Tiêu đề test\n\nNội dung test.".encode("utf-8"),
                            "text/markdown",
                        )
                    },
                )
                self.assertEqual(extract.status_code, 200)
                self.assertEqual(extract.json()["suggested_title"], "Tiêu đề test")

                bad_csv = "id,category,brand,model\nBAD1,laptop,Asus,Test\n".encode("utf-8")
                dry = client.post(
                    "/api/products/import/csv?dry_run=true",
                    files={"file": ("bad.csv", bad_csv, "text/csv")},
                )
                self.assertEqual(dry.status_code, 200)
                self.assertFalse(dry.json()["valid"])
                self.assertGreater(dry.json()["issue_count"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
