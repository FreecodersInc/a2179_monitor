(() => {
  const TEMPLATES = {
    hello: {
      id: "hello_dev", version: "1.0.0", kind: "script",
      code: "PRINT Hello from Browser Second Screen!\nSENSOR\n"
    },
    haptic: {
      id: "pulse_demo", version: "1.0.0", kind: "script",
      code: "PRINT Triggering DRV2605L haptic pulse\nHAPTIC 14\nSENSOR\n"
    },
    game: {
      id: "snake", version: "1.0.0", kind: "game",
      code: "PRINT Snake Arcade v1.0\n"
    }
  };

  const $ = (id) => document.getElementById(id);
  let lastState = null;

  function showToast(msg, isErr = false) {
    const el = $("toast");
    el.textContent = msg;
    el.className = "toast" + (isErr ? " err" : "");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.add("hidden"), 3500);
  }

  async function api(path, opts = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...opts,
    });
    return await res.json();
  }

  function renderEpdCanvas(frame) {
    if (!frame || !frame.ok || !frame.fb_b64) return;
    const raw = atob(frame.fb_b64);
    const canvas = $("epdCanvas");
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(frame.w, frame.h);
    for (let y = 0; y < frame.h; y++) {
      for (let x = 0; x < frame.w; x++) {
        const bitIdx = y * frame.w + x;
        const byteVal = raw.charCodeAt(bitIdx >> 3);
        const isBlack = (byteVal & (0x80 >> (bitIdx & 7))) !== 0;
        const px = bitIdx * 4;
        const c = isBlack ? 20 : 236;
        img.data[px] = c;
        img.data[px + 1] = isBlack ? 22 : 234;
        img.data[px + 2] = isBlack ? 24 : 224;
        img.data[px + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    $("epdScreenBadge").textContent = frame.screen;
    $("epdFrameHash").textContent = frame.sha256;
  }

  async function refreshState() {
    const st = await api("/api/state");
    lastState = st;
    const ws = st.ws || {};
    $("connDot").className = "dot" + (ws.ws_connected ? " online" : "");
    $("transportPill").textContent = "link: " + (ws.ws_transport || st.bridge_transport || "bridge");
    $("epdLockPill").textContent = "Mini E-Ink: " + (ws.epd_screen || "?") + (ws.epd_running_app ? " (" + ws.epd_running_app + ")" : "");
    $("epdAppName").textContent = ws.epd_running_app || "none";
    $("wsRunningBadge").textContent = ws.ws_running_app ? ("RUN: " + ws.ws_running_app) : "IDLE";
    if (ws.ws_output) $("consoleOut").textContent = ws.ws_output;

    $("hudGame").textContent = ws.ws_game_active ? ws.ws_game_id : "—";
    $("hudScore").textContent = String(ws.ws_game_score || 0);
    $("hudLevel").textContent = String(ws.ws_game_level || 1);
    $("hudTick").textContent = String(ws.ws_game_tick || 0);

    $("linkInfo").innerHTML = [
      ["Connected", ws.ws_connected ? "YES" : "NO"],
      ["Wi-Fi Radio", ws.wifi_on ? "ON" : "OFF"],
      ["2nd Screen View", ws.ws_view || "ide"],
      ["2nd Screen App", ws.ws_running_app || "none"],
      ["Installed Progs", String(ws.apps_count ?? 0)],
      ["Syncs", String(ws.ws_syncs ?? 0)],
    ].map(([k, v]) => "<li><span>" + k + "</span><strong>" + v + "</strong></li>").join("");

    const snap = st.snapshot || {};
    const telItems = [
      ["Battery", (snap.vbat_mv ?? "—") + " mV (" + (snap.soc_pct ?? "—") + "%)"],
      ["Pressure", (snap.baro_pa ?? "—") + " Pa"],
      ["Heading", (snap.hdg ?? "—") + " deg"],
      ["Humidity", snap.rh_cc != null ? (snap.rh_cc / 100).toFixed(1) + "%" : "—"],
      ["RTC", snap.rtc || "—"],
      ["GPS", snap.gps_fix ? ("FIX (" + snap.sats + " sats)") : "NO FIX"],
      ["OTA", (snap.ota_version || "—") + " (slot " + (snap.ota_slot ?? "—") + ")"],
      ["Haptics", String(snap.haptic_triggers ?? 0) + " triggers"],
    ];
    $("telemetryGrid").innerHTML = telItems
      .map(([k, v]) => '<div class="tel-card"><span>' + k + "</span><strong>" + v + "</strong></div>")
      .join("");
  }

  async function refreshEpd() {
    const fr = await api("/api/epd/frame");
    renderEpdCanvas(fr);
  }

  async function refreshPrograms() {
    const data = await api("/api/programs");
    const tbody = $("progTableBody");
    const progs = data.programs || [];
    tbody.innerHTML = progs.map((p) => {
      const badges = [];
      if (p.ws_running) badges.push('<span class="badge">2ND</span>');
      if (p.epd_running) badges.push('<span class="badge">E-INK</span>');
      return `<tr>
        <td><strong>${p.app_id}</strong></td>
        <td>${p.version}</td>
        <td>${p.kind}</td>
        <td>${p.size} B</td>
        <td>${p.transport}</td>
        <td>${badges.join(" ") || "stored"}</td>
        <td>
          <button class="btn btn-ghost" data-act="edit" data-id="${p.app_id}">Edit</button>
          <button class="btn btn-success" data-act="run" data-id="${p.app_id}">Run 2nd</button>
          <button class="btn btn-primary" data-act="epd" data-id="${p.app_id}">E-Ink</button>
          <button class="btn btn-danger" data-act="del" data-id="${p.app_id}">Del</button>
        </td>
      </tr>`;
    }).join("");
  }

  // Tabs
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const view = btn.dataset.view;
      document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === "view-" + view));
      await api("/api/view", { method: "POST", body: JSON.stringify({ view }) });
      if (view === "programs") await refreshPrograms();
      await refreshState();
    });
  });

  // Templates
  document.querySelectorAll("[data-tpl]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const t = TEMPLATES[btn.dataset.tpl];
      if (!t) return;
      $("progId").value = t.id;
      $("progVer").value = t.version;
      $("progKind").value = t.kind;
      $("progCode").value = t.code;
    });
  });

  // IDE buttons
  $("btnSaveProg").addEventListener("click", async () => {
    const res = await api("/api/programs", {
      method: "POST",
      body: JSON.stringify({
        app_id: $("progId").value,
        version: $("progVer").value,
        kind: $("progKind").value,
        code: $("progCode").value,
      }),
    });
    if (res.ok) {
      showToast("Saved " + res.app_id + " v" + res.version + " (" + res.size + "B) to flash");
      await refreshPrograms();
      await refreshState();
    } else {
      showToast("Save failed: " + (res.error || "unknown"), true);
    }
  });

  $("btnRunProg").addEventListener("click", async () => {
    const id = $("progId").value.trim();
    const res = await api("/api/programs/" + encodeURIComponent(id) + "/run", { method: "POST" });
    if (res.ok) {
      showToast("Running " + id + " on browser second screen (Mini E-Ink untouched)");
      await refreshState();
      await refreshPrograms();
    } else {
      showToast("Run failed: " + (res.error || "unknown"), true);
    }
  });

  $("btnStopProg").addEventListener("click", async () => {
    await api("/api/programs/stop", { method: "POST" });
    showToast("Stopped second-screen program");
    await refreshState();
    await refreshPrograms();
  });

  $("rawCmdForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const cmd = $("rawCmdInput").value.trim();
    if (!cmd) return;
    const res = await api("/api/cmd", { method: "POST", body: JSON.stringify({ cmd }) });
    $("consoleOut").textContent = "> " + cmd + "\n" + JSON.stringify(res, null, 2);
    $("rawCmdInput").value = "";
    await refreshState();
    await refreshEpd();
  });

  // Programs table actions
  $("progTableBody").addEventListener("click", async (e) => {
    const btn = e.target.closest("button[data-act]");
    if (!btn) return;
    const id = btn.dataset.id;
    const act = btn.dataset.act;
    if (act === "edit") {
      const res = await api("/api/programs/" + encodeURIComponent(id));
      if (res.ok) {
        $("progId").value = res.app_id;
        $("progVer").value = res.version;
        $("progKind").value = res.kind;
        $("progCode").value = res.code || "";
        document.querySelector('.tab[data-view="ide"]').click();
      }
    } else if (act === "run") {
      const res = await api("/api/programs/" + encodeURIComponent(id) + "/run", { method: "POST" });
      showToast(res.ok ? ("Running " + id + " on 2nd screen") : ("Error: " + res.error), !res.ok);
    } else if (act === "epd") {
      const res = await api("/api/programs/" + encodeURIComponent(id) + "/epd_launch", { method: "POST" });
      showToast(res.ok ? ("Launched " + id + " on Mini E-Ink") : ("Error: " + res.error), !res.ok);
      await refreshEpd();
    } else if (act === "del") {
      const res = await api("/api/programs/" + encodeURIComponent(id), { method: "DELETE" });
      showToast(res.ok ? ("Deleted " + id) : ("Cannot delete: " + res.error), !res.ok);
    }
    await refreshPrograms();
    await refreshState();
  });

  $("btnRefreshProgs").addEventListener("click", refreshPrograms);
  $("btnRefreshState").addEventListener("click", async () => { await refreshState(); await refreshEpd(); });

  // Explicit Mini E-Ink controls
  document.querySelectorAll("[data-epd]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await api("/api/epd/input", { method: "POST", body: JSON.stringify({ cmd: btn.dataset.epd }) });
      await refreshEpd();
      await refreshState();
    });
  });

  // Simple playable Snake/Pong browser canvas synced with ESP32 ws game commands
  let gameLoop = null;
  let gameMode = null;
  let snake = [{ x: 10, y: 7 }];
  let dir = { x: 1, y: 0 };
  let food = { x: 15, y: 7 };

  function drawGame() {
    const c = $("gameCanvas");
    const ctx = c.getContext("2d");
    ctx.fillStyle = "#090d13";
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.fillStyle = "#4ea1ff";
    if (!gameMode) {
      ctx.font = "16px monospace";
      ctx.fillText("Launch Snake or Pong to play on the 2nd screen", 28, 150);
      return;
    }
    const cell = 20;
    ctx.fillStyle = "#f87171";
    ctx.fillRect(food.x * cell + 2, food.y * cell + 2, cell - 4, cell - 4);
    ctx.fillStyle = "#34d399";
    snake.forEach((s) => ctx.fillRect(s.x * cell + 1, s.y * cell + 1, cell - 2, cell - 2));
  }

  async function stepSnake() {
    if (gameMode !== "snake") return;
    const head = { x: (snake[0].x + dir.x + 24) % 24, y: (snake[0].y + dir.y + 15) % 15 };
    snake.unshift(head);
    let delta = 0;
    if (head.x === food.x && head.y === food.y) {
      delta = 10;
      food = { x: Math.floor(Math.random() * 24), y: Math.floor(Math.random() * 15) };
      await api("/api/game/input", { method: "POST", body: JSON.stringify({ action: "eat", score_delta: delta }) });
      await refreshState();
    } else {
      snake.pop();
    }
    drawGame();
  }

  async function startGame(id) {
    clearInterval(gameLoop);
    gameMode = id;
    snake = [{ x: 10, y: 7 }, { x: 9, y: 7 }, { x: 8, y: 7 }];
    dir = { x: 1, y: 0 };
    await api("/api/game/start", { method: "POST", body: JSON.stringify({ game_id: id }) });
    showToast("Launched " + id + " on browser second screen");
    await refreshState();
    drawGame();
    if (id === "snake") gameLoop = setInterval(stepSnake, 220);
  }

  $("btnStartSnake").addEventListener("click", () => startGame("snake"));
  $("btnStartPong").addEventListener("click", () => startGame("pong"));
  $("btnStopGame").addEventListener("click", async () => {
    clearInterval(gameLoop);
    gameMode = null;
    await api("/api/game/stop", { method: "POST" });
    await refreshState();
    drawGame();
  });

  async function sendGameDir(name) {
    if (name === "up") dir = { x: 0, y: -1 };
    if (name === "down") dir = { x: 0, y: 1 };
    if (name === "left") dir = { x: -1, y: 0 };
    if (name === "right") dir = { x: 1, y: 0 };
    if (gameMode) {
      await api("/api/game/input", { method: "POST", body: JSON.stringify({ action: name, score_delta: 0 }) });
      await refreshState();
    }
  }

  document.querySelectorAll("[data-dir]").forEach((b) => b.addEventListener("click", () => sendGameDir(b.dataset.dir)));
  window.addEventListener("keydown", (e) => {
    if (!gameMode) return;
    const map = { ArrowUp: "up", w: "up", ArrowDown: "down", s: "down", ArrowLeft: "left", a: "left", ArrowRight: "right", d: "right" };
    if (map[e.key]) { e.preventDefault(); sendGameDir(map[e.key]); }
  });

  // Initial load
  drawGame();
  refreshState();
  refreshEpd();
  refreshPrograms();

  // Native Xtensa programs: the browser forwards requests only and never executes code.
  const nativeOut = document.getElementById("nativeOutput");
  function showNative(obj) {
    if (nativeOut) nativeOut.textContent = JSON.stringify(obj, null, 2);
  }
  async function refreshNative() {
    const list = await api("/api/native");
    const st = await api("/api/native/debug");
    const ul = document.getElementById("nativeList");
    if (ul) {
      ul.innerHTML = "";
      for (const pr of list.programs || []) {
        const li = document.createElement("li");
        li.textContent = pr.id + " slot " + pr.slot + " flash 0x" + Number(pr.flash_addr).toString(16) + " " + pr.size + " B";
        ul.appendChild(li);
      }
    }
    showNative(st);
  }
  function fileToB64(file) {
    return new Promise((resolve, reject) => {
      const r = new FileReader();
      r.onload = () => resolve(String(r.result).split(",")[1] || "");
      r.onerror = reject;
      r.readAsDataURL(file);
    });
  }
  const bindNative = (id, fn) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener("click", fn);
  };
  bindNative("btnNativeRefresh", refreshNative);
  bindNative("btnNativeLoad", async () => {
    const f = document.getElementById("nativeFile").files[0];
    if (!f) return showNative({ ok: false, error: "choose_hos_file" });
    const hos_b64 = await fileToB64(f);
    showNative(await api("/api/native/load", { method: "POST", body: JSON.stringify({ id: document.getElementById("nativeId").value, hos_b64 }) }));
    refreshNative();
  });
  bindNative("btnNativeStart", async () => {
    showNative(await api("/api/native/start", { method: "POST", body: JSON.stringify({
      id: document.getElementById("nativeId").value,
      timeout_ms: Number(document.getElementById("nativeTimeout").value || 0),
    }) }));
  });
  bindNative("btnNativeDebug", refreshNative);
  bindNative("btnNativeStop", async () => showNative(await api("/api/native/stop", { method: "POST", body: "{}" })));
})();
