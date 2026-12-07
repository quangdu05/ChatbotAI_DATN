"""Khởi tạo và migration schema PostgreSQL theo phiên bản."""

from __future__ import annotations

from contextlib import closing

import psycopg
from psycopg import sql

from product_advisor.catalog.schema import AVAILABILITY_STATUSES, CANONICAL_COLUMNS, SUPPORTED_CATEGORIES
from product_advisor.db.connection import connect_database, utc_timestamp
from product_advisor.db.constants import (
    CONTENT_COLUMNS,
    OFFER_COLUMNS,
    SPEC_SOURCE_COLUMNS,
    SPEC_TABLES,
    TECHNICAL_COLUMNS,
)


def _create_v1_schema(connection: psycopg.Connection) -> None:
    """Create the former flat schema so fresh databases follow real migrations."""
    categories = ", ".join(f"'{value}'" for value in SUPPORTED_CATEGORIES)
    statuses = ", ".join(f"'{value}'" for value in sorted(AVAILABILITY_STATUSES))
    connection.execute(
        f"""
        CREATE TABLE products (
            id TEXT PRIMARY KEY,
            category TEXT NOT NULL CHECK (category IN ({categories})),
            brand TEXT NOT NULL,
            model TEXT NOT NULL,
            estimated_price_vnd INTEGER NOT NULL CHECK (estimated_price_vnd > 0),
            price_display_vnd TEXT NOT NULL,
            processor TEXT NOT NULL,
            ram TEXT NOT NULL,
            storage TEXT NOT NULL,
            display TEXT NOT NULL,
            graphics TEXT NOT NULL DEFAULT '',
            estimated_battery_life TEXT NOT NULL DEFAULT '',
            weight TEXT NOT NULL DEFAULT '',
            camera TEXT NOT NULL DEFAULT '',
            battery_capacity TEXT NOT NULL DEFAULT '',
            charging TEXT NOT NULL DEFAULT '',
            os TEXT NOT NULL,
            connectivity TEXT NOT NULL,
            recommended_for TEXT NOT NULL,
            description TEXT NOT NULL,
            advantages TEXT NOT NULL,
            limitations TEXT NOT NULL,
            buying_advice TEXT NOT NULL,
            rag_document TEXT NOT NULL,
            spec_source_name TEXT NOT NULL,
            spec_source_url TEXT NOT NULL,
            spec_verified_at TEXT NOT NULL,
            price_source_name TEXT NOT NULL,
            price_source_url TEXT NOT NULL,
            price_source_product_id TEXT NOT NULL UNIQUE,
            price_checked_at TEXT NOT NULL,
            availability_status TEXT NOT NULL
                CHECK (availability_status IN ({statuses})),
            availability_checked_at TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL
        );

        CREATE UNIQUE INDEX uq_products_brand_model
        ON products(lower(brand), lower(model));

        CREATE TABLE price_availability_history (
            history_id BIGSERIAL PRIMARY KEY,
            product_id TEXT NOT NULL REFERENCES products(id) ON DELETE CASCADE,
            estimated_price_vnd INTEGER NOT NULL CHECK (estimated_price_vnd > 0),
            price_display_vnd TEXT NOT NULL,
            price_source_name TEXT NOT NULL,
            price_source_url TEXT NOT NULL,
            price_source_product_id TEXT NOT NULL,
            price_checked_at TEXT NOT NULL,
            availability_status TEXT NOT NULL
                CHECK (availability_status IN ({statuses})),
            availability_checked_at TEXT NOT NULL,
            recorded_at TIMESTAMPTZ NOT NULL,
            UNIQUE (
                product_id, estimated_price_vnd, price_display_vnd,
                price_source_name, price_source_url, price_source_product_id,
                price_checked_at, availability_status, availability_checked_at
            )
        );
        """
    )


def _create_v2_schema(connection: psycopg.Connection) -> None:
    categories = ", ".join(f"'{value}'" for value in SUPPORTED_CATEGORIES)
    statuses = ", ".join(f"'{value}'" for value in sorted(AVAILABILITY_STATUSES))
    technical_definitions = """
        processor TEXT NOT NULL,
        ram TEXT NOT NULL,
        storage TEXT NOT NULL,
        display TEXT NOT NULL,
        graphics TEXT NOT NULL DEFAULT '',
        estimated_battery_life TEXT NOT NULL DEFAULT '',
        weight TEXT NOT NULL DEFAULT '',
        camera TEXT NOT NULL DEFAULT '',
        battery_capacity TEXT NOT NULL DEFAULT '',
        charging TEXT NOT NULL DEFAULT '',
        os TEXT NOT NULL,
        connectivity TEXT NOT NULL,
        spec_source_name TEXT NOT NULL,
        spec_source_url TEXT NOT NULL,
        spec_verified_at DATE NOT NULL
    """
    connection.execute(
        f"""
        CREATE TABLE products (
            id TEXT PRIMARY KEY,
            category TEXT NOT NULL CHECK (category IN ({categories})),
            brand TEXT NOT NULL,
            model TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL
        );

        CREATE UNIQUE INDEX uq_products_brand_model_v2
        ON products(lower(brand), lower(model));

        CREATE TABLE laptop_specifications (
            product_id TEXT PRIMARY KEY REFERENCES products(id) ON DELETE CASCADE,
            {technical_definitions}
        );

        CREATE TABLE smartphone_specifications (
            product_id TEXT PRIMARY KEY REFERENCES products(id) ON DELETE CASCADE,
            {technical_definitions}
        );

        CREATE TABLE tablet_specifications (
            product_id TEXT PRIMARY KEY REFERENCES products(id) ON DELETE CASCADE,
            {technical_definitions}
        );

        CREATE TABLE product_contents (
            product_id TEXT PRIMARY KEY REFERENCES products(id) ON DELETE CASCADE,
            recommended_for TEXT NOT NULL,
            description TEXT NOT NULL,
            advantages TEXT NOT NULL,
            limitations TEXT NOT NULL,
            buying_advice TEXT NOT NULL,
            rag_document TEXT NOT NULL
        );

        CREATE TABLE product_offers (
            product_id TEXT PRIMARY KEY REFERENCES products(id) ON DELETE CASCADE,
            estimated_price_vnd INTEGER NOT NULL CHECK (estimated_price_vnd > 0),
            price_display_vnd TEXT NOT NULL,
            price_source_name TEXT NOT NULL,
            price_source_url TEXT NOT NULL,
            price_source_product_id TEXT NOT NULL UNIQUE,
            price_checked_at DATE NOT NULL,
            availability_status TEXT NOT NULL
                CHECK (availability_status IN ({statuses})),
            availability_checked_at DATE NOT NULL
        );

        CREATE TABLE price_availability_history (
            history_id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
            product_id TEXT NOT NULL REFERENCES products(id) ON DELETE CASCADE,
            estimated_price_vnd INTEGER NOT NULL CHECK (estimated_price_vnd > 0),
            price_display_vnd TEXT NOT NULL,
            price_source_name TEXT NOT NULL,
            price_source_url TEXT NOT NULL,
            price_source_product_id TEXT NOT NULL,
            price_checked_at DATE NOT NULL,
            availability_status TEXT NOT NULL
                CHECK (availability_status IN ({statuses})),
            availability_checked_at DATE NOT NULL,
            recorded_at TIMESTAMPTZ NOT NULL,
            UNIQUE (
                product_id, estimated_price_vnd, price_display_vnd,
                price_source_name, price_source_url, price_source_product_id,
                price_checked_at, availability_status, availability_checked_at
            )
        );

        CREATE OR REPLACE FUNCTION enforce_product_spec_category()
        RETURNS trigger AS $$
        DECLARE actual_category TEXT;
        BEGIN
            SELECT category INTO actual_category FROM products WHERE id = NEW.product_id;
            IF actual_category IS DISTINCT FROM TG_ARGV[0] THEN
                RAISE EXCEPTION 'Product % must have category %, found %',
                    NEW.product_id, TG_ARGV[0], actual_category;
            END IF;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;

        CREATE TRIGGER laptop_spec_category
        BEFORE INSERT OR UPDATE ON laptop_specifications
        FOR EACH ROW EXECUTE FUNCTION enforce_product_spec_category('laptop');

        CREATE TRIGGER smartphone_spec_category
        BEFORE INSERT OR UPDATE ON smartphone_specifications
        FOR EACH ROW EXECUTE FUNCTION enforce_product_spec_category('smartphone');

        CREATE TRIGGER tablet_spec_category
        BEFORE INSERT OR UPDATE ON tablet_specifications
        FOR EACH ROW EXECUTE FUNCTION enforce_product_spec_category('tablet');
        """
    )
    _create_flat_view(connection)


def _create_flat_view(connection: psycopg.Connection) -> None:
    connection.execute(
        """
        CREATE OR REPLACE VIEW product_catalog_flat AS
        SELECT
            p.id,
            p.category,
            p.brand,
            p.model,
            o.estimated_price_vnd,
            o.price_display_vnd,
            COALESCE(ls.processor, ss.processor, ts.processor) AS processor,
            COALESCE(ls.ram, ss.ram, ts.ram) AS ram,
            COALESCE(ls.storage, ss.storage, ts.storage) AS storage,
            COALESCE(ls.display, ss.display, ts.display) AS display,
            COALESCE(ls.graphics, ss.graphics, ts.graphics) AS graphics,
            COALESCE(
                ls.estimated_battery_life,
                ss.estimated_battery_life,
                ts.estimated_battery_life
            ) AS estimated_battery_life,
            COALESCE(ls.weight, ss.weight, ts.weight) AS weight,
            COALESCE(ls.camera, ss.camera, ts.camera) AS camera,
            COALESCE(
                ls.battery_capacity,
                ss.battery_capacity,
                ts.battery_capacity
            ) AS battery_capacity,
            COALESCE(ls.charging, ss.charging, ts.charging) AS charging,
            COALESCE(ls.os, ss.os, ts.os) AS os,
            COALESCE(ls.connectivity, ss.connectivity, ts.connectivity) AS connectivity,
            c.recommended_for,
            c.description,
            c.advantages,
            c.limitations,
            c.buying_advice,
            c.rag_document,
            COALESCE(
                ls.spec_source_name,
                ss.spec_source_name,
                ts.spec_source_name
            ) AS spec_source_name,
            COALESCE(
                ls.spec_source_url,
                ss.spec_source_url,
                ts.spec_source_url
            ) AS spec_source_url,
            to_char(
                COALESCE(
                    ls.spec_verified_at,
                    ss.spec_verified_at,
                    ts.spec_verified_at
                ),
                'YYYY-MM-DD'
            ) AS spec_verified_at,
            o.price_source_name,
            o.price_source_url,
            o.price_source_product_id,
            to_char(o.price_checked_at, 'YYYY-MM-DD') AS price_checked_at,
            o.availability_status,
            to_char(o.availability_checked_at, 'YYYY-MM-DD')
                AS availability_checked_at
        FROM products p
        LEFT JOIN laptop_specifications ls ON ls.product_id = p.id
        LEFT JOIN smartphone_specifications ss ON ss.product_id = p.id
        LEFT JOIN tablet_specifications ts ON ts.product_id = p.id
        JOIN product_contents c ON c.product_id = p.id
        JOIN LATERAL (
            SELECT offer.*
            FROM product_offers offer
            WHERE offer.product_id = p.id
            ORDER BY
                CASE WHEN offer.availability_status = 'in_stock' THEN 0 ELSE 1 END,
                offer.estimated_price_vnd ASC,
                offer.availability_checked_at DESC,
                offer.price_source_name ASC
            LIMIT 1
        ) o ON TRUE;
        """
    )


def _qualified_name(schema_name: str, table_name: str) -> sql.Composed:
    return sql.SQL("{}.{}").format(sql.Identifier(schema_name), sql.Identifier(table_name))


def _migrate_v1_to_v2(connection: psycopg.Connection) -> None:
    """Normalize the flat catalog in one transaction and verify every row."""
    current_schema = connection.execute("SELECT current_schema() AS name").fetchone()["name"]
    if current_schema == "public":
        connection.execute("CREATE SCHEMA IF NOT EXISTS legacy_v1")
        if connection.execute("SELECT to_regclass('legacy_v1.products') AS name").fetchone()["name"]:
            raise ValueError("Schema legacy_v1 đã có bảng products; không thể ghi đè backup.")
        connection.execute("ALTER TABLE price_availability_history SET SCHEMA legacy_v1")
        connection.execute("ALTER TABLE products SET SCHEMA legacy_v1")
        old_products = _qualified_name("legacy_v1", "products")
        old_history = _qualified_name("legacy_v1", "price_availability_history")
    else:
        connection.execute(
            "ALTER TABLE price_availability_history "
            "RENAME TO price_availability_history_v1_backup"
        )
        connection.execute("ALTER TABLE products RENAME TO products_v1_backup")
        old_products = sql.Identifier("products_v1_backup")
        old_history = sql.Identifier("price_availability_history_v1_backup")
    _finish_migrate_v1_to_v2(connection, old_products, old_history)


def _retailer_key_sql() -> str:
    return """
        CASE
            WHEN lower(price_source_url) LIKE '%%fptshop.com.vn%%' THEN 'fpt'
            WHEN lower(price_source_url) LIKE '%%thegioididong.com%%' THEN 'tgdd'
            WHEN lower(price_source_url) LIKE '%%cellphones.com.vn%%' THEN 'cellphones'
            ELSE regexp_replace(lower(price_source_name), '[^a-z0-9]+', '-', 'g')
        END
    """


def _migrate_v2_to_v3(connection: psycopg.Connection) -> None:
    """Allow multiple retailer offers while preserving the stable flat view."""
    connection.execute("DROP VIEW product_catalog_flat")
    connection.execute("ALTER TABLE product_offers RENAME TO product_offers_v2_backup")
    connection.execute(
        "ALTER TABLE price_availability_history "
        "RENAME TO price_availability_history_v2_backup"
    )
    statuses = ", ".join(f"'{value}'" for value in sorted(AVAILABILITY_STATUSES))
    connection.execute(
        f"""
        CREATE TABLE product_offers (
            offer_id BIGINT GENERATED BY DEFAULT AS IDENTITY,
            product_id TEXT NOT NULL REFERENCES products(id) ON DELETE CASCADE,
            retailer_key TEXT NOT NULL,
            retailer_name TEXT NOT NULL,
            estimated_price_vnd INTEGER NOT NULL CHECK (estimated_price_vnd > 0),
            price_display_vnd TEXT NOT NULL,
            price_source_name TEXT NOT NULL,
            price_source_url TEXT NOT NULL,
            price_source_product_id TEXT NOT NULL,
            price_checked_at DATE NOT NULL,
            availability_status TEXT NOT NULL CHECK (availability_status IN ({statuses})),
            availability_checked_at DATE NOT NULL,
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL,
            CONSTRAINT product_offers_v3_pkey PRIMARY KEY (offer_id),
            CONSTRAINT product_offers_v3_retailer_sku_key
                UNIQUE (retailer_key, price_source_product_id)
        );
        CREATE INDEX ix_product_offers_best
            ON product_offers(product_id, availability_status, estimated_price_vnd);

        CREATE TABLE price_availability_history (
            history_id BIGINT GENERATED BY DEFAULT AS IDENTITY,
            offer_id BIGINT NOT NULL REFERENCES product_offers(offer_id) ON DELETE CASCADE,
            product_id TEXT NOT NULL REFERENCES products(id) ON DELETE CASCADE,
            estimated_price_vnd INTEGER NOT NULL CHECK (estimated_price_vnd > 0),
            price_display_vnd TEXT NOT NULL,
            price_source_name TEXT NOT NULL,
            price_source_url TEXT NOT NULL,
            price_source_product_id TEXT NOT NULL,
            price_checked_at DATE NOT NULL,
            availability_status TEXT NOT NULL CHECK (availability_status IN ({statuses})),
            availability_checked_at DATE NOT NULL,
            recorded_at TIMESTAMPTZ NOT NULL,
            CONSTRAINT price_history_v3_pkey PRIMARY KEY (history_id),
            CONSTRAINT price_history_v3_snapshot_key UNIQUE (
                offer_id, estimated_price_vnd, availability_status,
                price_checked_at, availability_checked_at
            )
        );

        CREATE TABLE crawl_runs (
            run_id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
            run_type TEXT NOT NULL CHECK (run_type IN ('discovery', 'refresh')),
            retailer_key TEXT NOT NULL,
            started_at TIMESTAMPTZ NOT NULL,
            finished_at TIMESTAMPTZ,
            status TEXT NOT NULL CHECK (status IN ('running', 'succeeded', 'partial', 'failed')),
            attempted_count INTEGER NOT NULL DEFAULT 0,
            success_count INTEGER NOT NULL DEFAULT 0,
            failure_count INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE crawl_errors (
            error_id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
            run_id BIGINT NOT NULL REFERENCES crawl_runs(run_id) ON DELETE CASCADE,
            source_url TEXT NOT NULL,
            error_type TEXT NOT NULL,
            message TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL
        );
        """
    )
    timestamp = utc_timestamp()
    connection.execute(
        f"""
        INSERT INTO product_offers (
            product_id, retailer_key, retailer_name,
            estimated_price_vnd, price_display_vnd, price_source_name,
            price_source_url, price_source_product_id, price_checked_at,
            availability_status, availability_checked_at, created_at, updated_at
        )
        SELECT product_id, {_retailer_key_sql()}, price_source_name,
            estimated_price_vnd, price_display_vnd, price_source_name,
            price_source_url, price_source_product_id, price_checked_at,
            availability_status, availability_checked_at, %s, %s
        FROM product_offers_v2_backup
        """,
        (timestamp, timestamp),
    )
    connection.execute(
        """
        INSERT INTO price_availability_history (
            history_id, offer_id, product_id, estimated_price_vnd,
            price_display_vnd, price_source_name, price_source_url,
            price_source_product_id, price_checked_at, availability_status,
            availability_checked_at, recorded_at
        )
        SELECT h.history_id, o.offer_id, h.product_id, h.estimated_price_vnd,
            h.price_display_vnd, h.price_source_name, h.price_source_url,
            h.price_source_product_id, h.price_checked_at, h.availability_status,
            h.availability_checked_at, h.recorded_at
        FROM price_availability_history_v2_backup h
        JOIN product_offers o
          ON o.product_id = h.product_id
         AND o.price_source_product_id = h.price_source_product_id
        """
    )
    connection.execute(
        """
        SELECT setval(
            pg_get_serial_sequence('price_availability_history', 'history_id'),
            COALESCE((SELECT MAX(history_id) FROM price_availability_history), 1),
            EXISTS(SELECT 1 FROM price_availability_history)
        )
        """
    )
    _create_flat_view(connection)
    old_count = connection.execute(
        "SELECT COUNT(*) AS count FROM product_offers_v2_backup"
    ).fetchone()["count"]
    new_count = connection.execute(
        "SELECT COUNT(*) AS count FROM product_offers"
    ).fetchone()["count"]
    flat_count = connection.execute(
        "SELECT COUNT(*) AS count FROM product_catalog_flat"
    ).fetchone()["count"]
    product_count = connection.execute(
        "SELECT COUNT(*) AS count FROM products"
    ).fetchone()["count"]
    if old_count != new_count or flat_count != product_count:
        raise ValueError("Migration schema v3 không bảo toàn offer hoặc catalog view.")


def _migrate_v3_to_v4(connection: psycopg.Connection) -> None:
    """Create isolated chat session and message history tables."""
    connection.execute(
        """
        CREATE TABLE chat_sessions (
            session_id TEXT PRIMARY KEY,
            title TEXT NOT NULL DEFAULT 'Cuộc trò chuyện mới',
            summary_text TEXT NOT NULL DEFAULT '',
            summarized_message_count INTEGER NOT NULL DEFAULT 0
                CHECK (summarized_message_count >= 0),
            last_filter_json TEXT NOT NULL DEFAULT '',
            last_products_json TEXT NOT NULL DEFAULT '[]',
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL
        );
        CREATE INDEX ix_chat_sessions_updated_at
            ON chat_sessions(updated_at DESC);

        CREATE TABLE chat_messages (
            message_id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
            session_id TEXT NOT NULL REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
            role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            mode TEXT NOT NULL DEFAULT '',
            standalone_query TEXT NOT NULL DEFAULT '',
            filter_json TEXT NOT NULL DEFAULT '',
            retrieved_ids_json TEXT NOT NULL DEFAULT '[]',
            products_json TEXT NOT NULL DEFAULT '[]',
            latency_ms INTEGER NOT NULL DEFAULT 0 CHECK (latency_ms >= 0),
            created_at TIMESTAMPTZ NOT NULL
        );
        CREATE INDEX ix_chat_messages_session_id
            ON chat_messages(session_id, message_id ASC);
        """
    )


def _migrate_v4_to_v5(connection: psycopg.Connection) -> None:
    """Create RBAC admin users, sessions, audit logs, knowledge articles, and sync settings."""
    connection.execute(
        """
        CREATE TABLE admin_users (
            user_id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
            username TEXT NOT NULL UNIQUE,
            full_name TEXT NOT NULL DEFAULT '',
            role TEXT NOT NULL CHECK (role IN ('admin', 'editor', 'viewer')),
            password_hash TEXT NOT NULL,
            is_active BOOLEAN NOT NULL DEFAULT TRUE,
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL,
            last_login_at TIMESTAMPTZ
        );

        CREATE TABLE admin_sessions (
            session_token TEXT PRIMARY KEY,
            user_id BIGINT NOT NULL REFERENCES admin_users(user_id) ON DELETE CASCADE,
            created_at TIMESTAMPTZ NOT NULL,
            expires_at TIMESTAMPTZ NOT NULL
        );
        CREATE INDEX ix_admin_sessions_user_id
            ON admin_sessions(user_id);

        CREATE TABLE audit_logs (
            log_id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
            user_id BIGINT REFERENCES admin_users(user_id) ON DELETE SET NULL,
            username TEXT NOT NULL,
            action TEXT NOT NULL,
            entity_type TEXT NOT NULL,
            entity_id TEXT NOT NULL DEFAULT '',
            summary TEXT NOT NULL DEFAULT '',
            details_json TEXT NOT NULL DEFAULT '{}',
            created_at TIMESTAMPTZ NOT NULL
        );
        CREATE INDEX ix_audit_logs_created_at
            ON audit_logs(created_at DESC);

        CREATE TABLE knowledge_articles (
            article_id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
            slug TEXT NOT NULL UNIQUE,
            title TEXT NOT NULL,
            topic TEXT NOT NULL DEFAULT 'general',
            tags_json TEXT NOT NULL DEFAULT '[]',
            content TEXT NOT NULL,
            source_filename TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'draft'
                CHECK (status IN ('draft', 'published', 'archived')),
            created_by TEXT NOT NULL DEFAULT '',
            updated_by TEXT NOT NULL DEFAULT '',
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL
        );
        CREATE INDEX ix_knowledge_articles_status_updated
            ON knowledge_articles(status, updated_at DESC);

        CREATE TABLE sync_settings (
            setting_key TEXT PRIMARY KEY,
            enabled BOOLEAN NOT NULL DEFAULT FALSE,
            interval_hours INTEGER NOT NULL DEFAULT 12
                CHECK (interval_hours >= 1 AND interval_hours <= 168),
            retailers_json TEXT NOT NULL DEFAULT '["all"]',
            rebuild_index_on_change BOOLEAN NOT NULL DEFAULT TRUE,
            last_run_at TIMESTAMPTZ,
            next_run_at TIMESTAMPTZ,
            updated_at TIMESTAMPTZ NOT NULL,
            updated_by TEXT NOT NULL DEFAULT ''
        );
        """
    )


def _finish_migrate_v1_to_v2(
    connection: psycopg.Connection,
    old_products,
    old_history,
) -> None:
    _create_v2_schema(connection)

    connection.execute(
        sql.SQL(
            """
            INSERT INTO products(id, category, brand, model, created_at, updated_at)
            SELECT id, category, brand, model, created_at, updated_at FROM {}
            """
        ).format(old_products)
    )
    spec_columns = ", ".join(TECHNICAL_COLUMNS + SPEC_SOURCE_COLUMNS)
    spec_source_select = ", ".join(
        TECHNICAL_COLUMNS
        + ("spec_source_name", "spec_source_url", "spec_verified_at::date")
    )
    for category, table_name in SPEC_TABLES.items():
        connection.execute(
            sql.SQL(
                "INSERT INTO {} (product_id, {}) "
                "SELECT id, {} FROM {} WHERE category = %s"
            ).format(
                sql.Identifier(table_name),
                sql.SQL(spec_columns),
                sql.SQL(spec_source_select),
                old_products,
            ),
            (category,),
        )

    content_columns = ", ".join(CONTENT_COLUMNS)
    connection.execute(
        sql.SQL(
            "INSERT INTO product_contents (product_id, {}) "
            "SELECT id, {} FROM {}"
        ).format(
            sql.SQL(content_columns), sql.SQL(content_columns), old_products
        )
    )

    offer_columns = ", ".join(OFFER_COLUMNS)
    connection.execute(
        sql.SQL(
            "INSERT INTO product_offers (product_id, {}) "
            "SELECT id, estimated_price_vnd, price_display_vnd, "
            "price_source_name, price_source_url, price_source_product_id, "
            "price_checked_at::date, availability_status, "
            "availability_checked_at::date FROM {}"
        ).format(sql.SQL(offer_columns), old_products)
    )

    connection.execute(
        sql.SQL(
            """
            INSERT INTO price_availability_history (
                history_id, product_id, estimated_price_vnd, price_display_vnd,
                price_source_name, price_source_url, price_source_product_id,
                price_checked_at, availability_status,
                availability_checked_at, recorded_at
            )
            SELECT history_id, product_id, estimated_price_vnd, price_display_vnd,
                price_source_name, price_source_url, price_source_product_id,
                price_checked_at::date, availability_status,
                availability_checked_at::date, recorded_at
            FROM {}
            """
        ).format(old_history)
    )
    connection.execute(
        """
        SELECT setval(
            pg_get_serial_sequence('price_availability_history', 'history_id'),
            COALESCE((SELECT MAX(history_id) FROM price_availability_history), 1),
            EXISTS(SELECT 1 FROM price_availability_history)
        )
        """
    )

    canonical_columns = ", ".join(CANONICAL_COLUMNS)
    difference_count = connection.execute(
        sql.SQL(
            """
            SELECT COUNT(*) AS count FROM (
                (SELECT {} FROM product_catalog_flat
                 EXCEPT SELECT {} FROM {})
                UNION ALL
                (SELECT {} FROM {}
                 EXCEPT SELECT {} FROM product_catalog_flat)
            ) differences
            """
        ).format(
            sql.SQL(canonical_columns),
            sql.SQL(canonical_columns),
            old_products,
            sql.SQL(canonical_columns),
            old_products,
            sql.SQL(canonical_columns),
        )
    ).fetchone()["count"]
    old_count = connection.execute(
        sql.SQL("SELECT COUNT(*) AS count FROM {}").format(old_products)
    ).fetchone()["count"]
    new_count = connection.execute(
        "SELECT COUNT(*) AS count FROM product_catalog_flat"
    ).fetchone()["count"]
    old_history_count = connection.execute(
        sql.SQL("SELECT COUNT(*) AS count FROM {}").format(old_history)
    ).fetchone()["count"]
    new_history_count = connection.execute(
        "SELECT COUNT(*) AS count FROM price_availability_history"
    ).fetchone()["count"]
    if difference_count or old_count != new_count or old_history_count != new_history_count:
        raise ValueError(
            "Migration schema v2 không bảo toàn dữ liệu: "
            f"products {new_count}/{old_count}, history "
            f"{new_history_count}/{old_history_count}, differences {difference_count}."
        )


def initialize_database(database_url: str | None = None) -> None:
    """Apply all PostgreSQL migrations atomically and idempotently."""
    with closing(connect_database(database_url)) as connection:
        with connection.transaction():
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TIMESTAMPTZ NOT NULL
                )
                """
            )
            versions = {
                row["version"]
                for row in connection.execute(
                    "SELECT version FROM schema_migrations"
                ).fetchall()
            }
            if 1 not in versions:
                _create_v1_schema(connection)
                connection.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES (1, %s)",
                    (utc_timestamp(),),
                )
            if 2 not in versions:
                _migrate_v1_to_v2(connection)
                connection.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES (2, %s)",
                    (utc_timestamp(),),
                )
            if 3 not in versions:
                _migrate_v2_to_v3(connection)
                connection.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES (3, %s)",
                    (utc_timestamp(),),
                )
            if 4 not in versions:
                _migrate_v3_to_v4(connection)
                connection.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES (4, %s)",
                    (utc_timestamp(),),
                )
            if 5 not in versions:
                _migrate_v4_to_v5(connection)
                connection.execute(
                    "INSERT INTO schema_migrations(version, applied_at) VALUES (5, %s)",
                    (utc_timestamp(),),
                )

