(function () {
  "use strict";
  const FETCH_LIMIT = 500;
  const VALID_KEY_RE = /^[\x21-\x7E]+$/;
  const ALLOWED_PAGE_SIZES = [10, 20, 50, 100];

  let currentFilter = "all";
  let currentSource = "all";
  let policyStatus;
  let autoRefresh = true;
  let timer = null;
  let lastEvents = [];
  let reqSeq = 0;
  let currentPage = 1;
  let pageSize = loadPageSize();

  const $ = (id) => document.getElementById(id);

  function loadPageSize() {
    try {
      const saved = parseInt(localStorage.getItem("sg_page_size") || "20", 10);
      return ALLOWED_PAGE_SIZES.includes(saved) ? saved : 20;
    } catch (_) {
      return 20;
    }
  }

  function savePageSize(size) {
    try { localStorage.setItem("sg_page_size", String(size)); } catch (_) {}
  }

  function getApiKey() {
    try {
      const k = sessionStorage.getItem("sg_api_key") || "";
      if (k && !VALID_KEY_RE.test(k)) {
        sessionStorage.removeItem("sg_api_key");
        return "";
      }
      return k;
    } catch (_) {
      return "";
    }
  }

  function clearApiKey() {
    $("overview").classList.add("hidden");
    $("sourcePills").classList.add("hidden");
    for (const id of ["kVram", "persistInfo", "lastUpdated", "eventCount"]) $(id).textContent = "";
    policyStatus = undefined;
    try { sessionStorage.removeItem("sg_api_key"); } catch (_) {}
    $("clearKeyBtn").classList.add("hidden");
  }

  function authHeaders() {
    const key = getApiKey();
    return key ? { "Authorization": "Bearer " + key } : {};
  }

  function fmtUptime(secs) {
    if (secs == null) return "—";
    const d = Math.floor(secs / 86400);
    const h = Math.floor((secs % 86400) / 3600);
    const m = Math.floor((secs % 3600) / 60);
    const s = secs % 60;
    if (d > 0) return d + "d " + h + "h " + m + "m";
    if (h > 0) return h + "h " + m + "m";
    if (m > 0) return m + "m " + s + "s";
    return s + "s";
  }

  function fmtTime(ms) {
    try { return new Date(ms).toLocaleString(); } catch (_) { return String(ms); }
  }

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    return node;
  }

  function buildPageNumbers(page, totalPages) {
    if (totalPages <= 7) {
      return Array.from({ length: totalPages }, (_, i) => i + 1);
    }
    const pages = [1];
    const start = Math.max(2, page - 1);
    const end = Math.min(totalPages - 1, page + 1);
    if (start > 2) pages.push(null);
    for (let p = start; p <= end; p++) pages.push(p);
    if (end < totalPages - 1) pages.push(null);
    pages.push(totalPages);
    return pages;
  }

  function scrollToListTop() {
    const tb = document.querySelector(".toolbar");
    if (tb && tb.getBoundingClientRect().top < 0) {
      tb.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  function renderPager(totalItems, totalPages, startIdx, endIdx) {
    const bar = $("pagerBar");
    if (totalItems === 0) {
      bar.classList.add("hidden");
      return;
    }
    bar.classList.remove("hidden");
    $("pagerInfo").textContent =
      "Showing " + (startIdx + 1) + "–" + endIdx + " of " + totalItems +
      " (page " + currentPage + " / " + totalPages + ")";

    $("firstPageBtn").disabled = currentPage <= 1;
    $("prevPageBtn").disabled = currentPage <= 1;
    $("nextPageBtn").disabled = currentPage >= totalPages;
    $("lastPageBtn").disabled = currentPage >= totalPages;

    const pagesWrap = $("pagerPages");
    pagesWrap.replaceChildren();
    for (const p of buildPageNumbers(currentPage, totalPages)) {
      if (p === null) {
        pagesWrap.appendChild(el("span", "pager-ellipsis", "…"));
        continue;
      }
      const btn = el("button", p === currentPage ? "active" : "", String(p));
      btn.type = "button";
      btn.dataset.page = String(p);
      pagesWrap.appendChild(btn);
    }
  }

  const REASONS = {
    undeclared_tool: "Undeclared tool",
    host_scope: "Host outside the conversation",
    untrusted_destination: "Destination outside operator scope",
    approval_denied: "Execution approval declined",
    approval_unavailable: "Execution approval unavailable",
    approval_retry: "Execution retry blocked",
    scanner: "Scanner finding",
    judge_blocked: "Judge rejected the call",
    judge_unavailable: "Judge unavailable",
    policy: "Tool policy",
    credentials_signal: "Possible credential exposure",
    instruction_search: "Instruction phrase search",
    git_objects: "Unreachable Git objects"
  };
  const JUDGES = { allow: "Judge allowed", block: "Judge blocked", error: "Judge unavailable", none: "No judge called" };

  function sourceLabel(ev) {
    if (ev.source !== "safeagents") return "Nemotron";
    return ev.reason.startsWith("approval_") ? "OMP" : "SafeAgents";
  }

  function policySummary(feed) {
    const ready = feed?.status === "ok" && Array.isArray(feed.events);
    $("policyPanel").classList.toggle("hidden", !feed);
    $("overview").classList.toggle("combined", !!feed);
    $("sourcePills").classList.toggle("hidden", !feed && currentSource !== "safeagents");
    const rows = ready ? feed.events : [];
    const blocked = rows.filter(ev => ev.verdict === "blocked").length;
    const allowed = rows.filter(ev => ev.judge === "allow").length;
    $("pTotal").textContent = ready ? rows.length : "—";
    $("pBlock").textContent = ready ? blocked : "—";
    $("pWarn").textContent = ready ? rows.length - blocked : "—";
    $("policyInfo").textContent = ready
      ? allowed + " allowed by judge · Synced " + fmtTime(feed.updated_ms)
      : "Local decision feed unavailable";
    return rows;
  }

  function filteredEvents() {
    const q = $("searchInput").value.trim().toLowerCase();
    const id = /^#\d+$/.test(q) ? q.slice(1) : null;
    return lastEvents.filter(ev => {
      if (currentSource !== "all" && currentSource !== ev.source) return false;
      if (currentFilter === "alerts") {
        if (ev.outcome === "safe") return false;
      } else if (currentFilter !== "all" && currentFilter !== ev.outcome) {
        return false;
      }
      if (!q) return true;
      if (id) return String(ev.id) === id;
      return [ev.source, sourceLabel(ev), ev.verdict, ev.mode, ev.source_url, ev.category, ev.snippet, ev.tool,
        ev.reason, REASONS[ev.reason], JUDGES[ev.judge], ev.severity, "#" + ev.id
      ].join(" ").toLowerCase().includes(q);
    });
  }

  function scanContent(ev, left, card) {
    left.appendChild(el("span", "score", "score " + Number(ev.score).toFixed(4)));
    if (Number.isFinite(ev.injection_review?.score)) {
      left.appendChild(el("span", "score", "review " + ev.injection_review.score.toFixed(4)));
      if (Number.isFinite(ev.injection_review.wolf?.score)) {
        left.appendChild(el("span", "score", "wolf " + ev.injection_review.wolf.score.toFixed(4)));
      }
    }
    left.appendChild(el("span", "pill", ev.mode || "unknown"));
    if (ev.category) left.appendChild(el("span", "pill cat", ev.category));
    card.appendChild(el("div", "src", ev.source_url || "Source unavailable"));
    if (ev.snippet) card.appendChild(el("pre", "snippet", ev.snippet));
  }

  function policyContent(ev, left, card) {
    left.appendChild(el("span", "decision", REASONS[ev.reason] || "Tool policy"));
    const detail = el("div", "policy-line");
    detail.appendChild(el("span", "tool", ev.tool === "other" ? "Tool name withheld" : ev.tool));
    if (ev.severity) detail.appendChild(el("span", "context", ev.severity + " severity"));
    detail.appendChild(el("span", "context", JUDGES[ev.judge]));
    if (ev.verdict === "flagged") detail.appendChild(el("span", "context", "Log only"));
    card.appendChild(detail);
  }

  function renderEvents() {
    const filtered = filteredEvents();
    const list = $("eventsList");
    list.replaceChildren();
    $("eventCount").textContent = filtered.length + (filtered.length === 1 ? " decision" : " decisions");
    if (!filtered.length) {
      currentPage = 1;
      renderPager(0, 1, 0, 0);
      let message = "No decisions match these filters.";
      if (currentSource === "safeagents" && policyStatus !== "ok") {
        message = "SafeAgents history is unavailable on this connection.";
      } else if (currentSource === "safeagents" && currentFilter === "safe") {
        message = "SafeAgents records alerts only. Choose All verdicts to see logged tool calls.";
      } else if (!lastEvents.length) {
        message = "No recent decisions recorded.";
      }
      list.appendChild(el("div", "empty", message));
      return;
    }

    const totalPages = Math.ceil(filtered.length / pageSize);
    currentPage = Math.max(1, Math.min(currentPage, totalPages));
    const startIdx = (currentPage - 1) * pageSize;
    const endIdx = Math.min(filtered.length, startIdx + pageSize);
    for (const ev of filtered.slice(startIdx, endIdx)) {
      const local = ev.source === "safeagents";
      const label = sourceLabel(ev);
      const card = el("article", "ev v-" + ev.outcome + (local ? " policy" : ""));
      const top = el("div", "ev-top");
      const left = el("div", "ev-left");
      const status = local ? ev.verdict : { block: "Blocked", flag: "Flagged", safe: "Safe" }[ev.outcome];
      left.appendChild(el("span", "badge b-" + ev.outcome, status));
      left.appendChild(el("span", "source-tag", label));
      top.appendChild(left);
      const meta = el("div", "meta");
      const link = el("a", "event-link", "#" + ev.id);
      link.href = "#" + ev.source + "-" + ev.id;
      link.setAttribute("aria-label", "Open " + label + " event " + ev.id);
      meta.appendChild(link);
      if (!local) {
        meta.append(" · " + Number(ev.latency_ms).toFixed(1) + " ms · " + ev.prompt_tokens +
          " tok · " + ev.chunks_scanned + "/" + ev.total_chunks + " ch");
      }
      meta.append(" · " + fmtTime(ev.timestamp_ms));
      top.appendChild(meta);
      card.appendChild(top);
      if (local) policyContent(ev, left, card);
      else scanContent(ev, left, card);
      list.appendChild(card);
    }
    renderPager(filtered.length, totalPages, startIdx, endIdx);
  }

  function markSource() {
    for (const btn of $("sourcePills").querySelectorAll("button")) {
      const selected = btn.dataset.source === currentSource;
      btn.classList.toggle("active", selected);
      btn.setAttribute("aria-pressed", String(selected));
    }
  }

  function openLink() {
    const match = location.hash.match(/^#(nemotron|safeagents)(?:-(\d+))?$/);
    currentSource = match?.[1] || "all";
    $("searchInput").value = match?.[2] ? "#" + match[2] : "";
    $("verdictSelect").value = currentFilter = "all";
    currentPage = 1;
    markSource();
    if (lastEvents.length) renderEvents();
  }

  function updateSourceLink() {
    const hash = currentSource === "all" ? "" : "#" + currentSource;
    history.replaceState(null, "", location.pathname + location.search + hash);
  }

  function stopTimer() {
    if (timer) {
      clearInterval(timer);
      timer = null;
    }
  }

  function resetTimer() {
    stopTimer();
    if (autoRefresh) {
      timer = setInterval(refresh, 5000);
    }
  }

  async function refresh() {
    const seq = ++reqSeq;
    try {
      const qs = new URLSearchParams({ verdict: "all", limit: String(FETCH_LIMIT), include_safeagents: "true" });
      const res = await fetch("/v1/guard/events?" + qs.toString(), {
        headers: authHeaders(),
        cache: "no-store"
      });
      if (seq !== reqSeq) return; // Discard stale out-of-order response

      if (res.status === 401) {
        clearApiKey();
        lastEvents = [];
        currentPage = 1;
        $("pagerBar").classList.add("hidden");
        stopTimer();
        $("eventsList").replaceChildren(el("div", "empty", "Enter API key to view guard decisions."));
        $("authBox").classList.add("show");
        $("authErr").textContent = "Invalid or missing bearer token.";
        $("statusDot").classList.add("err");
        $("headerSub").textContent = "Authentication required";
        return;
      }
      if (!res.ok) {
        throw new Error("HTTP " + res.status);
      }

      $("authBox").classList.remove("show");
      $("authErr").textContent = "";
      if (getApiKey()) {
        $("clearKeyBtn").classList.remove("hidden");
      }

      const data = await res.json();
      if (seq !== reqSeq) return;

      const s = data.stats || {};
      const totalScans = (s.scan_safe || 0) + (s.scan_flag || 0) + (s.scan_block || 0);
      const sessionScans = s.session_scans ?? totalScans;
      $("overview").classList.remove("hidden");
      $("statusDot").classList.remove("err");
      $("headerSub").textContent = (s.model || "Nemotron") + " · " +
        (s.max_seq_len || 8192).toLocaleString() + " token context";
      $("kTotal").textContent = totalScans.toLocaleString();
      $("kUptime").textContent = sessionScans.toLocaleString() + " scans this session · Uptime " + fmtUptime(s.uptime_secs);
      $("kBlock").textContent = (s.scan_block || 0).toLocaleString();
      $("kFlag").textContent = (s.scan_flag || 0).toLocaleString();
      $("kSafe").textContent = (s.scan_safe || 0).toLocaleString();
      $("kLat").textContent = s.requests_total === 0 ? "—" : Number(s.avg_latency_ms || 0).toFixed(1) + " ms";
      $("kVram").textContent =
        "Weights " + (s.vram_weights_mb || 0) + " MiB · Scratch " + (s.vram_scratch_mb || 0) + " MiB";
      const cap = data.ring_capacity || FETCH_LIMIT;
      const recent = data.ring_counts || {};
      $("persistInfo").textContent = (data.audit_persistent ? "Persistent audit" : "In-memory audit") +
        " · Last " + (recent.total ?? cap) + " scans · " + (recent.block ?? 0) + " blocked · " +
        (recent.flag ?? 0) + " flagged · " + (recent.safe ?? 0) + " safe";
      $("lastUpdated").textContent = "Updated " + new Date().toLocaleTimeString();

      const scans = Array.isArray(data.events) ? data.events : [];
      const calls = policySummary(data.safeagents);
      policyStatus = data.safeagents?.status;
      lastEvents = [
        ...scans.map(ev => ({...ev, source: "nemotron", outcome: ev.verdict})),
        ...calls.map(ev => ({...ev, source: "safeagents", outcome: ev.verdict === "blocked" ? "block" : "flag"}))
      ].sort((a, b) => b.timestamp_ms - a.timestamp_ms || b.id - a.id);
      renderEvents();
    } catch (err) {
      if (seq !== reqSeq) return;
      $("statusDot").classList.add("err");
      $("headerSub").textContent = "Disconnected (" + (err && err.message ? err.message : "error") + ")";
    }
  }

  function submitApiKey() {
    const val = $("apiKeyInput").value.trim();
    if (!val) return;
    if (!VALID_KEY_RE.test(val)) {
      $("authErr").textContent = "API key must contain printable ASCII characters only.";
      return;
    }
    try { sessionStorage.setItem("sg_api_key", val); } catch (_) {}
    $("apiKeyInput").value = "";
    $("authErr").textContent = "";
    resetTimer();
    refresh();
  }

  $("sourcePills").addEventListener("click", e => {
    const btn = e.target.closest("button[data-source]");
    if (!btn) return;
    if (/^#\d+$/.test($("searchInput").value)) $("searchInput").value = "";
    currentSource = btn.dataset.source;
    currentPage = 1;
    if (currentSource === "safeagents" && currentFilter === "safe") {
      $("verdictSelect").value = currentFilter = "all";
    }
    markSource();
    updateSourceLink();
    renderEvents();
  });
  $("verdictSelect").addEventListener("change", () => {
    currentFilter = $("verdictSelect").value;
    currentPage = 1;
    renderEvents();
  });
  $("searchInput").addEventListener("input", () => {
    currentPage = 1;
    if (/^#(nemotron|safeagents)-/.test(location.hash)) updateSourceLink();
    renderEvents();
  });
  window.addEventListener("hashchange", openLink);

  $("pageSizeSelect").value = String(pageSize);
  $("pageSizeSelect").addEventListener("change", (e) => {
    const n = parseInt(e.target.value, 10);
    if (!ALLOWED_PAGE_SIZES.includes(n)) return;
    pageSize = n;
    currentPage = 1;
    savePageSize(n);
    renderEvents();
  });

  function goToPage(p) {
    currentPage = p;
    renderEvents();
    scrollToListTop();
  }

  $("firstPageBtn").addEventListener("click", () => goToPage(1));
  $("prevPageBtn").addEventListener("click", () => goToPage(Math.max(1, currentPage - 1)));
  $("nextPageBtn").addEventListener("click", () => goToPage(currentPage + 1));
  $("lastPageBtn").addEventListener("click", () => goToPage(Math.max(1, Math.ceil(filteredEvents().length / pageSize))));
  $("pagerPages").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-page]");
    if (!btn) return;
    const p = parseInt(btn.dataset.page, 10);
    if (Number.isFinite(p) && p >= 1) goToPage(p);
  });

  $("refreshBtn").addEventListener("click", refresh);
  $("autoBtn").addEventListener("click", () => {
    autoRefresh = !autoRefresh;
    $("autoBtn").classList.toggle("active", autoRefresh);
    $("autoBtn").setAttribute("aria-pressed", String(autoRefresh));
    $("autoBtn").textContent = autoRefresh ? "Auto-refresh · 5s" : "Auto-refresh off";
    resetTimer();
  });
  $("saveKeyBtn").addEventListener("click", submitApiKey);
  $("apiKeyInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      submitApiKey();
    }
  });
  $("clearKeyBtn").addEventListener("click", () => {
    ++reqSeq;
    clearApiKey();
    lastEvents = [];
    currentPage = 1;
    $("pagerBar").classList.add("hidden");
    stopTimer();
    $("eventsList").replaceChildren(el("div", "empty", "Session locked. Refresh or enter API key to unlock."));
    $("authBox").classList.add("show");
  });

  openLink();
  refresh();
  resetTimer();
})();
