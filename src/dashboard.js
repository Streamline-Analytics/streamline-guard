(function () {
  "use strict";
  const FETCH_LIMIT = 500;
  const VALID_KEY_RE = /^[\x21-\x7E]+$/;

  let currentFilter = "all";
  let autoRefresh = true;
  let timer = null;
  let lastEvents = [];
  let reqSeq = 0;

  const $ = (id) => document.getElementById(id);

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

  function canonicalVerdict(raw) {
    if (raw === "block") return "block";
    if (raw === "flag") return "flag";
    return "safe";
  }

  function renderEvents() {
    const list = $("eventsList");
    const q = $("searchInput").value.trim().toLowerCase();
    const filtered = lastEvents.filter((ev) => {
      if (!q) return true;
      const hay = [
        ev.verdict || "",
        ev.mode || "",
        ev.source_url || "",
        ev.category || "",
        ev.snippet || ""
      ].join(" ").toLowerCase();
      return hay.includes(q);
    });

    list.replaceChildren();
    if (filtered.length === 0) {
      list.appendChild(
        el("div", "empty", q ? "No events match your filter." : "No guard decisions recorded yet for this view.")
      );
      return;
    }

    for (const ev of filtered) {
      const verdict = canonicalVerdict(ev.verdict);
      const card = el("article", "ev v-" + verdict);

      const top = el("div", "ev-top");
      const left = el("div", "ev-left");
      left.appendChild(el("span", "badge b-" + verdict, verdict));
      left.appendChild(el("span", "score", "score=" + Number(ev.score || 0).toFixed(4)));
      left.appendChild(el("span", "pill", ev.mode || "unknown"));
      if (ev.category) {
        left.appendChild(el("span", "pill cat", ev.category));
      }
      top.appendChild(left);

      const rightText =
        "#" + ev.id + " · " +
        Number(ev.latency_ms || 0).toFixed(1) + " ms · " +
        (ev.prompt_tokens || 0) + " tok · " +
        (ev.chunks_scanned || 0) + "/" + (ev.total_chunks || 0) + " ch · " +
        fmtTime(ev.timestamp_ms);
      top.appendChild(el("div", "meta", rightText));
      card.appendChild(top);

      card.appendChild(el("div", "src", "source: " + (ev.source_url || "unknown")));

      if (ev.snippet) {
        card.appendChild(el("pre", "snippet", ev.snippet));
      }
      list.appendChild(card);
    }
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
      const qs = new URLSearchParams({ verdict: currentFilter, limit: String(FETCH_LIMIT) });
      const res = await fetch("/v1/guard/events?" + qs.toString(), {
        headers: authHeaders(),
        cache: "no-store"
      });
      if (seq !== reqSeq) return; // Discard stale out-of-order response

      if (res.status === 401) {
        clearApiKey();
        lastEvents = [];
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
      const h = data.ring_counts || {};
      const sessionScans = (s.scan_safe || 0) + (s.scan_flag || 0) + (s.scan_block || 0);

      $("statusDot").classList.remove("err");
      $("headerSub").textContent =
        (s.model || "nemotron-3.5-decision-8b-nvfp4") +
        " · max_seq=" + (s.max_seq_len || 8192) +
        " · native Blackwell FP8+NVFP4";

      $("kTotal").textContent = String(sessionScans);
      $("kUptime").textContent = "since restart · uptime " + fmtUptime(s.uptime_secs);
      $("kBlock").textContent = String(s.scan_block ?? 0);
      $("kBlockHist").textContent = "in loaded history: " + String(h.block ?? 0);
      $("kFlag").textContent = String(s.scan_flag ?? 0);
      $("kFlagHist").textContent = "in loaded history: " + String(h.flag ?? 0);
      $("kSafe").textContent = String(s.scan_safe ?? 0);
      $("kSafeHist").textContent = "in loaded history: " + String(h.safe ?? 0);
      $("kLat").textContent = Number(s.avg_latency_ms || 0).toFixed(1) + " ms";
      $("kVram").textContent =
        "Weights " + (s.vram_weights_mb || 0) + " MiB · Scratch " + (s.vram_scratch_mb || 0) + " MiB";

      const cap = data.ring_capacity || FETCH_LIMIT;
      $("persistInfo").textContent = data.audit_persistent
        ? "Audit log: persistent JSONL enabled (showing up to " + cap + " recent events; snippets saved only for flag/block)"
        : "Audit log: in-memory ring buffer (" + cap + " events; pass --audit-log to persist across restarts)";
      $("lastUpdated").textContent = "Last updated: " + new Date().toLocaleTimeString();

      lastEvents = Array.isArray(data.events) ? data.events : [];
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

  $("filterPills").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-filter]");
    if (!btn) return;
    currentFilter = btn.dataset.filter;
    for (const b of $("filterPills").querySelectorAll("button")) {
      b.classList.toggle("active", b === btn);
    }
    refresh();
  });

  $("searchInput").addEventListener("input", renderEvents);
  $("refreshBtn").addEventListener("click", refresh);
  $("autoBtn").addEventListener("click", () => {
    autoRefresh = !autoRefresh;
    $("autoBtn").classList.toggle("active", autoRefresh);
    $("autoBtn").textContent = autoRefresh ? "Auto-refresh: 5s" : "Auto-refresh: off";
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
    stopTimer();
    $("eventsList").replaceChildren(el("div", "empty", "Session locked. Refresh or enter API key to unlock."));
    $("authBox").classList.add("show");
  });

  refresh();
  resetTimer();
})();
