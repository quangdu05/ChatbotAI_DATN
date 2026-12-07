(() => {
  const state = {
    user: null,
    activeTab: "dashboard",
    syncTimer: null,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showToast(message, isError = false) {
    const box = $("toast-container");
    const div = document.createElement("div");
    div.className = `toast${isError ? " error" : ""}`;
    div.textContent = message;
    box.appendChild(div);
    setTimeout(() => div.remove(), 3800);
  }

  async function apiFetch(url, options = {}) {
    const opts = { credentials: "same-origin", ...options };
    if (opts.body && !(opts.body instanceof FormData) && typeof opts.body !== "string") {
      opts.body = JSON.stringify(opts.body);
      opts.headers = { "Content-Type": "application/json", ...(opts.headers || {}) };
    }
    const resp = await fetch(url, opts);
    if (resp.status === 401 && url !== "/api/auth/login") {
      setLoggedOut();
      throw new Error("Phiên đăng nhập đã hết hạn.");
    }
    const contentType = resp.headers.get("content-type") || "";
    const data = contentType.includes("application/json")
      ? await resp.json()
      : await resp.text();
    if (!resp.ok) {
      const msg = (data && data.detail) || (typeof data === "string" ? data : "Lỗi máy chủ");
      throw new Error(msg);
    }
    return data;
  }

  function isAdmin() {
    return state.user && state.user.role === "admin";
  }

  function isEditor() {
    return state.user && (state.user.role === "admin" || state.user.role === "editor");
  }

  function applyRoleVisibility() {
    document.querySelectorAll(".admin-only, .admin-only-block").forEach((el) => {
      el.classList.toggle("hidden", !isAdmin());
    });
    document.querySelectorAll(".editor-only").forEach((el) => {
      el.classList.toggle("hidden", !isEditor());
    });
  }

  function setLoggedOut() {
    state.user = null;
    if (state.syncTimer) {
      clearInterval(state.syncTimer);
      state.syncTimer = null;
    }
    $("app-shell").classList.add("hidden");
    $("login-view").classList.remove("hidden");
  }

  function setLoggedIn(user) {
    state.user = user;
    $("current-user-name").textContent = user.full_name
      ? `${user.full_name} (${user.username})`
      : user.username;
    $("current-user-role").textContent = user.role.toUpperCase();
    $("login-view").classList.add("hidden");
    $("app-shell").classList.remove("hidden");
    applyRoleVisibility();
    switchTab(state.activeTab || "dashboard");
  }

  function switchTab(tab) {
    state.activeTab = tab;
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tab);
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("hidden", panel.id !== `tab-${tab}`);
    });
    if (tab === "dashboard") loadDashboard();
    if (tab === "products") loadProducts();
    if (tab === "articles") loadArticles();
    if (tab === "csv-staging") loadStaging();
    if (tab === "users-audit") loadUsersAndAudit();
  }

  function openModal(id) {
    $(id).classList.remove("hidden");
  }

  function closeModal(id) {
    $(id).classList.add("hidden");
  }

  function formatDate(ts) {
    if (!ts) return "-";
    return String(ts).slice(0, 19).replace("T", " ");
  }

  // ==================== DASHBOARD & SYNC ====================
  async function loadDashboard() {
    try {
      const data = await apiFetch("/api/dashboard");
      const chroma = (data.sync_status && data.sync_status.chroma) || {};
      const cat = data.catalog || {};
      const art = data.articles || {};

      $("dashboard-kpis").innerHTML = `
        <div class="kpi-card">
          <div class="kpi-label">PostgreSQL Sản phẩm</div>
          <div class="kpi-value">${cat.total_products || 0}</div>
          <div class="small-text muted">${cat.in_stock_products || 0} còn hàng</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">ChromaDB Sản phẩm</div>
          <div class="kpi-value">${chroma.product_count || 0}</div>
          <div class="small-text muted">collection: product_catalog</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Cẩm nang Tư vấn</div>
          <div class="kpi-value">${art.published || 0} / ${art.total || 0}</div>
          <div class="small-text muted">đã xuất bản / tổng bài</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">ChromaDB Cẩm nang</div>
          <div class="kpi-value">${chroma.knowledge_chunk_count || 0}</div>
          <div class="small-text muted">collection: advisory_knowledge</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Lịch sử Biến động giá</div>
          <div class="kpi-value">${cat.total_history || 0}</div>
          <div class="small-text muted">${cat.total_offers || 0} offer nhà bán lẻ</div>
        </div>
      `;

      const settings = data.sync_settings || {};
      $("sync-enabled").checked = Boolean(settings.enabled);
      $("sync-interval").value = settings.interval_hours || 12;
      $("sync-retailer").value = (settings.retailers && settings.retailers[0]) || "all";
      $("sync-rebuild-on-change").checked = Boolean(settings.rebuild_index_on_change);
      $("sync-schedule-meta").textContent =
        `Lần chạy gần nhất: ${formatDate(settings.last_run_at)} · Kế tiếp: ${formatDate(settings.next_run_at)}`;

      renderSyncStatus(data.sync_status);

      $("crawl-runs-body").innerHTML = (data.crawl_runs || [])
        .map(
          (r) => `
          <tr>
            <td>#${r.run_id}</td>
            <td>${escapeHtml(r.run_type)}</td>
            <td>${escapeHtml(r.retailer_key)}</td>
            <td><span class="status-pill ${r.status === "succeeded" ? "pill-ok" : r.status === "running" ? "pill-warn" : "pill-danger"}">${escapeHtml(r.status)}</span></td>
            <td>${r.success_count}/${r.attempted_count} (${r.failure_count} lỗi)</td>
            <td class="small-text">${formatDate(r.started_at)}</td>
          </tr>
        `
        )
        .join("") || '<tr><td colspan="6" class="muted">Chưa có lịch sử chạy crawl.</td></tr>';

      $("crawl-errors-body").innerHTML = (data.crawl_errors || [])
        .map(
          (e) => `
          <tr>
            <td>#${e.run_id}</td>
            <td>${escapeHtml(e.error_type)}</td>
            <td class="small-text">${escapeHtml(e.message)}</td>
          </tr>
        `
        )
        .join("") || '<tr><td colspan="3" class="muted">Không có lỗi gần đây.</td></tr>';
    } catch (err) {
      showToast(err.message, true);
    }
  }

  function renderSyncStatus(syncStatus) {
    if (!syncStatus) return;
    const badge = $("sync-running-badge");
    badge.textContent = syncStatus.running ? `Đang chạy: ${syncStatus.current_job}` : "Đang rảnh";
    badge.className = `status-pill ${syncStatus.running ? "pill-warn" : "pill-ok"}`;

    $("sync-job-meta").textContent = syncStatus.started_at
      ? `Bắt đầu: ${formatDate(syncStatus.started_at)} · Kết thúc: ${formatDate(syncStatus.finished_at)}`
      : "Chưa có tác vụ đồng bộ nền trong phiên máy chủ hiện tại.";

    const logs = syncStatus.logs || [];
    $("sync-log-box").textContent = logs.length ? logs.join("\n") : "Chưa có log đồng bộ.";
    $("sync-log-box").scrollTop = $("sync-log-box").scrollHeight;

    if (syncStatus.running && !state.syncTimer) {
      state.syncTimer = setInterval(pollSyncStatus, 2500);
    } else if (!syncStatus.running && state.syncTimer) {
      clearInterval(state.syncTimer);
      state.syncTimer = null;
    }
  }

  async function pollSyncStatus() {
    try {
      const data = await apiFetch("/api/sync/status");
      renderSyncStatus(data.status);
      if (!data.status.running && state.activeTab === "dashboard") {
        loadDashboard();
      }
    } catch {
      if (state.syncTimer) {
        clearInterval(state.syncTimer);
        state.syncTimer = null;
      }
    }
  }

  // ==================== PRODUCTS ====================
  async function loadProducts() {
    const params = new URLSearchParams();
    const cat = $("prod-filter-category").value;
    const brand = $("prod-filter-brand").value;
    const st = $("prod-filter-status").value;
    const q = $("prod-search").value.trim();
    if (cat) params.set("category", cat);
    if (brand) params.set("brand", brand);
    if (st) params.set("status", st);
    if (q) params.set("q", q);

    try {
      const data = await apiFetch(`/api/products?${params.toString()}`);
      const brandSel = $("prod-filter-brand");
      const currentBrand = brandSel.value;
      brandSel.innerHTML =
        '<option value="">Tất cả hãng</option>' +
        (data.brands || []).map((b) => `<option value="${escapeHtml(b)}">${escapeHtml(b)}</option>`).join("");
      brandSel.value = currentBrand;

      $("products-summary").textContent = `Hiển thị ${data.total} sản phẩm.`;
      $("products-table-body").innerHTML = (data.items || [])
        .map((p) => {
          const pillCls =
            p.availability_status === "in_stock"
              ? "pill-ok"
              : p.availability_status === "preorder"
              ? "pill-warn"
              : "pill-danger";
          const nextToggle = p.availability_status === "in_stock" ? "out_of_stock" : "in_stock";
          const toggleLabel = p.availability_status === "in_stock" ? "Ẩn / Hết" : "Bật còn hàng";
          return `
            <tr>
              <td><code>${escapeHtml(p.id)}</code></td>
              <td>${escapeHtml(p.category)}</td>
              <td><strong>${escapeHtml(p.brand)} ${escapeHtml(p.model)}</strong></td>
              <td class="small-text">${escapeHtml(p.processor)} · ${escapeHtml(p.ram)} · ${escapeHtml(p.storage)}</td>
              <td><strong>${escapeHtml(p.price_display_vnd)}</strong></td>
              <td><span class="status-pill ${pillCls}">${escapeHtml(p.availability_status)}</span></td>
              <td class="small-text"><a href="${escapeHtml(p.price_source_url)}" target="_blank" rel="noopener">${escapeHtml(p.price_source_name)}</a></td>
              <td>
                <div class="btn-row">
                  <button class="btn btn-secondary btn-sm" data-edit-prod="${escapeHtml(p.id)}">${isEditor() ? "Sửa" : "Xem"}</button>
                  ${
                    isEditor()
                      ? `<button class="btn btn-secondary btn-sm" data-toggle-prod="${escapeHtml(p.id)}" data-next-status="${nextToggle}">${toggleLabel}</button>`
                      : ""
                  }
                  ${
                    isAdmin()
                      ? `<button class="btn btn-danger btn-sm" data-del-prod="${escapeHtml(p.id)}">Xóa</button>`
                      : ""
                  }
                </div>
              </td>
            </tr>
          `;
        })
        .join("") || '<tr><td colspan="8" class="muted">Không có sản phẩm phù hợp.</td></tr>';
    } catch (err) {
      showToast(err.message, true);
    }
  }

  function fillProductForm(row, mode = "create", history = []) {
    $("pm-mode").value = mode;
    $("product-modal-title").textContent =
      mode === "edit" ? `Chi tiết & Sửa sản phẩm ${row.id}` : "Thêm sản phẩm mới";
    $("pf-id").readOnly = mode === "edit";
    $("btn-suggest-id").classList.toggle("hidden", mode === "edit");

    const form = $("product-form");
    const today = new Date().toISOString().slice(0, 10);
    form.querySelectorAll("input[name], select[name], textarea[name]").forEach((el) => {
      const val = row[el.name] ?? "";
      el.value = val;
      el.disabled = !isEditor();
    });
    if (!$("pf-spec_verified_at").value) $("pf-spec_verified_at").value = today;
    if (!$("pf-price_checked_at").value) $("pf-price_checked_at").value = today;
    if (!$("pf-availability_checked_at").value) $("pf-availability_checked_at").value = today;

    const histBox = $("product-history-box");
    if (mode === "edit" && history.length) {
      histBox.classList.remove("hidden");
      $("product-history-list").innerHTML = history
        .map(
          (h) =>
            `• ${formatDate(h.recorded_at)}: <strong>${escapeHtml(h.price_display_vnd)} VND</strong> (${escapeHtml(h.availability_status)}) — ${escapeHtml(h.price_source_name)}`
        )
        .join("<br/>");
    } else {
      histBox.classList.add("hidden");
    }

    $("product-form-error").classList.add("hidden");
    form.querySelector('button[type="submit"]').classList.toggle("hidden", !isEditor());
    openModal("product-modal");
  }

  // ==================== ARTICLES ====================
  async function loadArticles() {
    const params = new URLSearchParams();
    const topic = $("art-filter-topic").value;
    const st = $("art-filter-status").value;
    const q = $("art-search").value.trim();
    if (topic) params.set("topic", topic);
    if (st) params.set("status", st);
    if (q) params.set("q", q);

    try {
      const data = await apiFetch(`/api/articles?${params.toString()}`);
      $("articles-table-body").innerHTML = (data.items || [])
        .map((a) => {
          const pillCls =
            a.status === "published" ? "pill-ok" : a.status === "draft" ? "pill-warn" : "pill-danger";
          const nextStatus = a.status === "published" ? "draft" : "published";
          const toggleLabel = a.status === "published" ? "Gỡ về nháp" : "Xuất bản RAG";
          const tags = (a.tags || []).map((t) => `<code>${escapeHtml(t)}</code>`).join(" ");
          return `
            <tr>
              <td>#${a.article_id}</td>
              <td>
                <strong>${escapeHtml(a.title)}</strong>
                <div style="margin-top:4px;">${tags}</div>
              </td>
              <td>${escapeHtml(a.topic)}</td>
              <td><span class="status-pill ${pillCls}">${escapeHtml(a.status)}</span></td>
              <td class="small-text">${formatDate(a.updated_at)}<br/><span class="muted">${escapeHtml(a.updated_by)}</span></td>
              <td>
                <div class="btn-row">
                  <button class="btn btn-secondary btn-sm" data-edit-art="${a.article_id}">${isEditor() ? "Sửa" : "Xem"}</button>
                  ${
                    isEditor()
                      ? `<button class="btn btn-secondary btn-sm" data-toggle-art="${a.article_id}" data-next-status="${nextStatus}">${toggleLabel}</button>`
                      : ""
                  }
                  ${
                    isAdmin()
                      ? `<button class="btn btn-danger btn-sm" data-del-art="${a.article_id}">Xóa</button>`
                      : ""
                  }
                </div>
              </td>
            </tr>
          `;
        })
        .join("") || '<tr><td colspan="6" class="muted">Chưa có bài viết nào.</td></tr>';
    } catch (err) {
      showToast(err.message, true);
    }
  }

  function fillArticleForm(article = null) {
    $("af-id").value = article ? article.article_id : "";
    $("af-title").value = article ? article.title : "";
    $("af-topic").value = article ? article.topic : "general";
    $("af-status").value = article ? article.status : "published";
    $("af-tags").value = article && article.tags ? article.tags.join(", ") : "";
    $("af-content").value = article ? article.content : "";
    $("af-source-filename").value = article ? article.source_filename || "" : "";
    $("article-modal-title").textContent = article
      ? `Chỉnh sửa cẩm nang #${article.article_id}`
      : "Soạn / Upload cẩm nang tư vấn";
    $("article-form-error").classList.add("hidden");
    const editable = isEditor();
    ["af-title", "af-topic", "af-status", "af-tags", "af-content"].forEach((id) => {
      $(id).disabled = !editable;
    });
    $("article-form").querySelector('button[type="submit"]').classList.toggle("hidden", !editable);
    openModal("article-modal");
  }

  // ==================== CSV & STAGING ====================
  async function loadStaging() {
    const params = new URLSearchParams();
    const r = $("stg-retailer").value;
    const c = $("stg-category").value;
    const q = $("stg-search").value.trim();
    if (r) params.set("retailer", r);
    if (c) params.set("category", c);
    if (q) params.set("q", q);
    if ($("stg-only-new").checked) params.set("only_new", "true");

    try {
      const data = await apiFetch(`/api/staging/candidates?${params.toString()}`);
      $("staging-summary").textContent = `Tìm thấy ${data.total} ứng viên staging.`;
      $("staging-table-body").innerHTML = (data.items || [])
        .map(
          (item) => `
          <tr>
            <td>${escapeHtml(item.retailer_name)}</td>
            <td>${escapeHtml(item.category)}</td>
            <td><strong>${escapeHtml(item.name)}</strong><div class="small-text muted">SKU: ${escapeHtml(item.sku)}</div></td>
            <td>${escapeHtml(item.price_display_vnd)} VND</td>
            <td><span class="status-pill ${item.in_stock ? "pill-ok" : "pill-danger"}">${item.in_stock ? "Còn hàng" : "Hết"}</span></td>
            <td>${
              item.already_in_catalog
                ? `<span class="status-pill pill-ok">Đã có (${escapeHtml(item.existing_product_id)})</span>`
                : '<span class="status-pill pill-warn">Chưa nhập</span>'
            }</td>
            <td>
              ${
                isEditor()
                  ? `<button class="btn btn-primary btn-sm" data-promote-retailer="${escapeHtml(item.retailer_key)}" data-promote-sku="${escapeHtml(item.sku)}">Đưa vào form duyệt</button>`
                  : `<a href="${escapeHtml(item.canonical_url)}" target="_blank" rel="noopener">Mở link</a>`
              }
            </td>
          </tr>
        `
        )
        .join("") || '<tr><td colspan="7" class="muted">Không có ứng viên nào.</td></tr>';
    } catch (err) {
      showToast(err.message, true);
    }
  }

  // ==================== USERS & AUDIT ====================
  async function loadUsersAndAudit() {
    if (isAdmin()) {
      try {
        const uData = await apiFetch("/api/users");
        $("users-table-body").innerHTML = (uData.items || [])
          .map(
            (u) => `
            <tr>
              <td>#${u.user_id}</td>
              <td><code>${escapeHtml(u.username)}</code></td>
              <td>${escapeHtml(u.full_name)}</td>
              <td><span class="role-badge">${escapeHtml(u.role)}</span></td>
              <td><span class="status-pill ${u.is_active ? "pill-ok" : "pill-danger"}">${u.is_active ? "Hoạt động" : "Đã khóa"}</span></td>
              <td class="small-text">${formatDate(u.last_login_at)}</td>
              <td>
                <button class="btn btn-secondary btn-sm" data-edit-user='${escapeHtml(JSON.stringify(u))}'>Sửa</button>
              </td>
            </tr>
          `
          )
          .join("");
      } catch (err) {
        showToast(err.message, true);
      }
    }

    try {
      const entity = $("audit-entity-filter").value;
      const params = new URLSearchParams({ limit: "100" });
      if (entity) params.set("entity_type", entity);
      const aData = await apiFetch(`/api/audit-logs?${params.toString()}`);
      $("audit-table-body").innerHTML = (aData.items || [])
        .map(
          (l) => `
          <tr>
            <td class="small-text">${formatDate(l.created_at)}</td>
            <td><code>${escapeHtml(l.username)}</code></td>
            <td><span class="status-pill">${escapeHtml(l.action)}</span></td>
            <td>${escapeHtml(l.entity_type)}:${escapeHtml(l.entity_id)}</td>
            <td>${escapeHtml(l.summary)}</td>
          </tr>
        `
        )
        .join("") || '<tr><td colspan="5" class="muted">Chưa có nhật ký thao tác.</td></tr>';
    } catch (err) {
      showToast(err.message, true);
    }
  }

  // ==================== EVENT LISTENERS ====================
  $("login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    $("login-error").classList.add("hidden");
    try {
      const data = await apiFetch("/api/auth/login", {
        method: "POST",
        body: {
          username: $("login-username").value.trim(),
          password: $("login-password").value,
        },
      });
      setLoggedIn(data.user);
      showToast("Đăng nhập thành công!");
    } catch (err) {
      $("login-error").textContent = err.message;
      $("login-error").classList.remove("hidden");
    }
  });

  $("btn-logout").addEventListener("click", async () => {
    try {
      await apiFetch("/api/auth/logout", { method: "POST" });
    } catch {
      /* ignore */
    }
    setLoggedOut();
  });

  $("btn-change-password").addEventListener("click", () => {
    $("pw-current").value = "";
    $("pw-new").value = "";
    $("pw-error").classList.add("hidden");
    openModal("password-modal");
  });

  $("password-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      await apiFetch("/api/auth/change-password", {
        method: "POST",
        body: {
          current_password: $("pw-current").value,
          new_password: $("pw-new").value,
        },
      });
      closeModal("password-modal");
      showToast("Đã cập nhật mật khẩu.");
    } catch (err) {
      $("pw-error").textContent = err.message;
      $("pw-error").classList.remove("hidden");
    }
  });

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.querySelectorAll("[data-close-modal]").forEach((btn) => {
    btn.addEventListener("click", () => closeModal(btn.dataset.closeModal));
  });

  $("btn-refresh-dashboard").addEventListener("click", loadDashboard);
  $("sync-settings-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      await apiFetch("/api/sync/settings", {
        method: "PUT",
        body: {
          enabled: $("sync-enabled").checked,
          interval_hours: Number($("sync-interval").value || 12),
          retailers: [$("sync-retailer").value],
          rebuild_index_on_change: $("sync-rebuild-on-change").checked,
        },
      });
      showToast("Đã lưu cấu hình lịch đồng bộ tự động.");
      loadDashboard();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("btn-trigger-refresh").addEventListener("click", async () => {
    try {
      await apiFetch("/api/sync/refresh", {
        method: "POST",
        body: {
          retailer: $("sync-retailer").value,
          rebuild_index: $("sync-rebuild-on-change").checked,
        },
      });
      showToast("Đã khởi chạy đồng bộ giá & tồn kho nền.");
      pollSyncStatus();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("btn-trigger-reindex").addEventListener("click", async () => {
    try {
      await apiFetch("/api/sync/reindex", {
        method: "POST",
        body: { target: "all" },
      });
      showToast("Đã khởi chạy đồng bộ toàn bộ ChromaDB.");
      pollSyncStatus();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("btn-filter-products").addEventListener("click", loadProducts);
  $("btn-new-product").addEventListener("click", async () => {
    const emptyRow = { category: "laptop", availability_status: "in_stock" };
    try {
      const next = await apiFetch("/api/products/next-id?category=laptop");
      emptyRow.id = next.next_id;
    } catch {
      /* ignore */
    }
    fillProductForm(emptyRow, "create");
  });

  $("btn-suggest-id").addEventListener("click", async () => {
    try {
      const data = await apiFetch(`/api/products/next-id?category=${encodeURIComponent($("pf-category").value)}`);
      $("pf-id").value = data.next_id;
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("pf-estimated_price_vnd").addEventListener("input", (e) => {
    const num = Number(e.target.value || 0);
    $("pf-price_display_vnd").value = num > 0 ? num.toLocaleString("en-US") : "";
  });

  $("products-table-body").addEventListener("click", async (e) => {
    const editBtn = e.target.closest("[data-edit-prod]");
    const toggleBtn = e.target.closest("[data-toggle-prod]");
    const delBtn = e.target.closest("[data-del-prod]");
    if (editBtn) {
      try {
        const data = await apiFetch(`/api/products/${encodeURIComponent(editBtn.dataset.editProd)}`);
        fillProductForm(data.product, "edit", data.history || []);
      } catch (err) {
        showToast(err.message, true);
      }
    } else if (toggleBtn) {
      const pid = toggleBtn.dataset.toggleProd;
      const nextStatus = toggleBtn.dataset.nextStatus;
      try {
        await apiFetch(`/api/products/${encodeURIComponent(pid)}/status`, {
          method: "PATCH",
          body: { availability_status: nextStatus },
        });
        showToast(`Đã đổi ${pid} -> ${nextStatus} & đồng bộ ChromaDB.`);
        loadProducts();
      } catch (err) {
        showToast(err.message, true);
      }
    } else if (delBtn) {
      const pid = delBtn.dataset.delProd;
      if (!confirm(`Xác nhận XÓA VĨNH VIỄN sản phẩm ${pid} khỏi PostgreSQL và ChromaDB?`)) return;
      try {
        await apiFetch(`/api/products/${encodeURIComponent(pid)}`, { method: "DELETE" });
        showToast(`Đã xóa vĩnh viễn ${pid}.`);
        loadProducts();
      } catch (err) {
        showToast(err.message, true);
      }
    }
  });

  $("product-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    $("product-form-error").classList.add("hidden");
    const mode = $("pm-mode").value;
    const payload = {};
    $("product-form")
      .querySelectorAll("input[name], select[name], textarea[name]")
      .forEach((el) => {
        payload[el.name] = el.value;
      });
    try {
      if (mode === "edit") {
        await apiFetch(`/api/products/${encodeURIComponent(payload.id)}`, {
          method: "PUT",
          body: payload,
        });
        showToast(`Đã cập nhật ${payload.id} & đồng bộ ChromaDB.`);
      } else {
        await apiFetch("/api/products", {
          method: "POST",
          body: payload,
        });
        showToast(`Đã thêm ${payload.id} & đồng bộ ChromaDB.`);
      }
      closeModal("product-modal");
      loadProducts();
    } catch (err) {
      $("product-form-error").textContent = err.message;
      $("product-form-error").classList.remove("hidden");
    }
  });

  $("btn-filter-articles").addEventListener("click", loadArticles);
  $("btn-new-article").addEventListener("click", () => fillArticleForm(null));

  $("btn-extract-file").addEventListener("click", async () => {
    const fileInput = $("af-upload-file");
    if (!fileInput.files || !fileInput.files.length) {
      showToast("Vui lòng chọn file .md, .txt hoặc .pdf trước.", true);
      return;
    }
    const fd = new FormData();
    fd.append("file", fileInput.files[0]);
    try {
      const data = await apiFetch("/api/articles/extract-file", {
        method: "POST",
        body: fd,
      });
      if (!$("af-title").value.trim()) $("af-title").value = data.suggested_title || "";
      $("af-content").value = data.content || "";
      $("af-source-filename").value = data.filename || "";
      showToast(`Đã trích xuất nội dung từ '${data.filename}'.`);
    } catch (err) {
      $("article-form-error").textContent = err.message;
      $("article-form-error").classList.remove("hidden");
    }
  });

  $("articles-table-body").addEventListener("click", async (e) => {
    const editBtn = e.target.closest("[data-edit-art]");
    const toggleBtn = e.target.closest("[data-toggle-art]");
    const delBtn = e.target.closest("[data-del-art]");
    if (editBtn) {
      try {
        const data = await apiFetch(`/api/articles/${editBtn.dataset.editArt}`);
        fillArticleForm(data.article);
      } catch (err) {
        showToast(err.message, true);
      }
    } else if (toggleBtn) {
      try {
        const id = toggleBtn.dataset.toggleArt;
        const st = toggleBtn.dataset.nextStatus;
        const data = await apiFetch(`/api/articles/${id}/status`, {
          method: "PATCH",
          body: { status: st },
        });
        showToast(`Cẩm nang #${id} -> ${st} (${data.chunks_indexed} đoạn RAG).`);
        loadArticles();
      } catch (err) {
        showToast(err.message, true);
      }
    } else if (delBtn) {
      const id = delBtn.dataset.delArt;
      if (!confirm(`Xóa vĩnh viễn cẩm nang #${id}?`)) return;
      try {
        await apiFetch(`/api/articles/${id}`, { method: "DELETE" });
        showToast(`Đã xóa cẩm nang #${id}.`);
        loadArticles();
      } catch (err) {
        showToast(err.message, true);
      }
    }
  });

  $("article-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    $("article-form-error").classList.add("hidden");
    const id = $("af-id").value;
    const tags = $("af-tags")
      .value.split(",")
      .map((t) => t.trim())
      .filter(Boolean);
    const payload = {
      title: $("af-title").value.trim(),
      topic: $("af-topic").value,
      status: $("af-status").value,
      tags,
      content: $("af-content").value,
      source_filename: $("af-source-filename").value,
    };
    try {
      let data;
      if (id) {
        data = await apiFetch(`/api/articles/${id}`, { method: "PUT", body: payload });
      } else {
        data = await apiFetch("/api/articles", { method: "POST", body: payload });
      }
      closeModal("article-modal");
      showToast(`Đã lưu cẩm nang (${data.chunks_indexed} đoạn đã đồng bộ ChromaDB).`);
      loadArticles();
    } catch (err) {
      $("article-form-error").textContent = err.message;
      $("article-form-error").classList.remove("hidden");
    }
  });

  // CSV & Staging listeners
  async function handleCsvUpload(dryRun) {
    const fileInput = $("csv-upload-file");
    if (!fileInput.files || !fileInput.files.length) {
      showToast("Vui lòng chọn file CSV trước.", true);
      return;
    }
    const fd = new FormData();
    fd.append("file", fileInput.files[0]);
    try {
      const data = await apiFetch(`/api/products/import/csv?dry_run=${dryRun}`, {
        method: "POST",
        body: fd,
      });
      const box = $("csv-result-box");
      box.classList.remove("hidden");
      if (data.valid && !dryRun) {
        box.innerHTML = `<strong>Thành công!</strong> Đã import ${data.imported_count} sản phẩm (ChromaDB: ${data.chroma_sync.upserted} upsert, ${data.chroma_sync.deleted} delete).`;
        showToast(`Import thành công ${data.imported_count} sản phẩm!`);
      } else if (data.valid) {
        box.innerHTML = `<strong>Kiểm định đạt!</strong> Toàn bộ ${data.total_rows} dòng đều hợp lệ schema PostgreSQL.`;
      } else {
        const list = (data.issues || [])
          .map((i) => `<li><code>${escapeHtml(i.product_id)}</code> | <strong>${escapeHtml(i.field)}</strong>: ${escapeHtml(i.message)}</li>`)
          .join("");
        box.innerHTML = `<strong>Phát hiện ${data.issue_count} lỗi schema:</strong><ul>${list}</ul>`;
      }
    } catch (err) {
      showToast(err.message, true);
    }
  }

  $("btn-csv-dryrun").addEventListener("click", () => handleCsvUpload(true));
  $("btn-csv-import").addEventListener("click", () => handleCsvUpload(false));
  $("btn-filter-staging").addEventListener("click", loadStaging);

  $("staging-table-body").addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-promote-sku]");
    if (!btn) return;
    try {
      const r = btn.dataset.promoteRetailer;
      const sku = btn.dataset.promoteSku;
      const data = await apiFetch(`/api/staging/candidates/${encodeURIComponent(r)}/${encodeURIComponent(sku)}/draft`);
      fillProductForm(data.draft, "create");
    } catch (err) {
      showToast(err.message, true);
    }
  });

  // Users & Audit listeners
  $("btn-refresh-audit").addEventListener("click", loadUsersAndAudit);
  $("audit-entity-filter").addEventListener("change", loadUsersAndAudit);
  $("btn-new-user").addEventListener("click", () => {
    $("uf-id").value = "";
    $("uf-username").value = "";
    $("uf-username").readOnly = false;
    $("uf-full_name").value = "";
    $("uf-role").value = "editor";
    $("uf-password").value = "";
    $("uf-password").required = true;
    $("uf-password-hint").textContent = "(Bắt buộc, >= 4 ký tự)";
    $("uf-is_active").checked = true;
    $("user-modal-title").textContent = "Tạo tài khoản quản trị mới";
    $("user-form-error").classList.add("hidden");
    openModal("user-modal");
  });

  $("users-table-body").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-edit-user]");
    if (!btn) return;
    const u = JSON.parse(btn.dataset.editUser);
    $("uf-id").value = u.user_id;
    $("uf-username").value = u.username;
    $("uf-username").readOnly = true;
    $("uf-full_name").value = u.full_name || "";
    $("uf-role").value = u.role;
    $("uf-password").value = "";
    $("uf-password").required = false;
    $("uf-password-hint").textContent = "(Để trống nếu giữ nguyên mật khẩu)";
    $("uf-is_active").checked = Boolean(u.is_active);
    $("user-modal-title").textContent = `Sửa tài khoản '${u.username}'`;
    $("user-form-error").classList.add("hidden");
    openModal("user-modal");
  });

  $("user-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    $("user-form-error").classList.add("hidden");
    const uid = $("uf-id").value;
    try {
      if (!uid) {
        await apiFetch("/api/users", {
          method: "POST",
          body: {
            username: $("uf-username").value.trim(),
            full_name: $("uf-full_name").value.trim(),
            role: $("uf-role").value,
            password: $("uf-password").value,
            is_active: $("uf-is_active").checked,
          },
        });
        showToast("Đã tạo tài khoản mới.");
      } else {
        const body = {
          full_name: $("uf-full_name").value.trim(),
          role: $("uf-role").value,
          is_active: $("uf-is_active").checked,
        };
        if ($("uf-password").value) body.password = $("uf-password").value;
        await apiFetch(`/api/users/${uid}`, { method: "PATCH", body });
        showToast("Đã cập nhật tài khoản.");
      }
      closeModal("user-modal");
      loadUsersAndAudit();
    } catch (err) {
      $("user-form-error").textContent = err.message;
      $("user-form-error").classList.remove("hidden");
    }
  });

  // Boot: restore existing session cookie if valid
  (async () => {
    try {
      const data = await apiFetch("/api/auth/me");
      if (data && data.user) {
        setLoggedIn(data.user);
      } else {
        setLoggedOut();
      }
    } catch {
      setLoggedOut();
    }
  })();
})();
