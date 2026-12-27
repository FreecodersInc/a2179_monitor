(() => {
  const TEMPLATES = {
    hello: {
      id: "hello_dev", version: "1.0.0", kind: "script",
      code: "PRINT Hello from the Handheld OS Monitor!\nSENSOR\n"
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
      ["Monitor View", ws.ws_view || "ide"],
      ["Monitor App", ws.ws_running_app || "none"],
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
      if (p.ws_running) badges.push('<span class="badge">MONITOR</span>');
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
          <button class="btn btn-success" data-act="run" data-id="${p.app_id}">Run</button>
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
      await api("/api/view", { method: "POST", body: JSON.stringify({ view: view === "native" ? "ide" : view }) });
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
      showToast("Running " + id + " (Mini E-Ink untouched)");
      await refreshState();
      await refreshPrograms();
    } else {
      showToast("Run failed: " + (res.error || "unknown"), true);
    }
  });

  $("btnStopProg").addEventListener("click", async () => {
    await api("/api/programs/stop", { method: "POST" });
    showToast("Stopped script");
    await refreshState();
    await refreshPrograms();
  });

  $("rawCmdForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const cmd = $("rawCmdInput").value.trim();
    if (!cmd) return;
    await runConsoleCommand(cmd);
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
      showToast(res.ok ? ("Running " + id) : ("Error: " + res.error), !res.ok);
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
      ctx.fillText("Launch Snake or Pong to play in the monitor", 28, 150);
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
    showToast("Launched " + id + " in the monitor");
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

  // ---- Live console + Load & Run (Native Xtensa) ---------------------------
  // The browser forwards requests only and never executes native code.
  let consoleCursor = 0;
  let consoleFloor = 0; // lines with seq <= floor are hidden after Clear
  const cmdHistory = [];
  let cmdHistoryIdx = -1;

  function appendConsoleLines(lines) {
    const out = $("liveConsoleOut");
    if (!out) return;
    for (const ln of lines || []) {
      if (ln.seq <= consoleFloor) continue;
      const div = document.createElement("div");
      div.className = "cline " + (ln.kind || "system");
      const ts = document.createElement("span");
      ts.className = "ts";
      ts.textContent = ln.time || "";
      div.appendChild(ts);
      if (ln.kind === "cmd") {
        const pr = document.createElement("span");
        pr.className = "prompt";
        pr.textContent = "hos>";
        div.appendChild(pr);
      }
      div.appendChild(document.createTextNode(ln.text));
      out.appendChild(div);
    }
    while (out.childNodes.length > 2000) out.removeChild(out.firstChild);
    if ($("consoleAutoScroll").checked) out.scrollTop = out.scrollHeight;
  }

  function setBadge(el, state) {
    if (!el) return;
    const s = state || "idle";
    el.textContent = s;
    el.className = "badge" + (s === "running" ? " running" : (s === "exited" ? " exited" : ((s === "aborted" || s === "fault" || s === "killed") ? " failed" : "")));
  }

  function renderNativeStatus(n) {
    if (!n) return;
    const state = n.native_state || "idle";
    setBadge($("nativeStateBadge"), state);
    setBadge($("consoleNativeBadge"), state + (n.native_id ? " " + n.native_id : ""));
    $("nativeStateId").textContent = n.native_id || "none";
    const finished = state !== "running" && state !== "idle" && state !== "loaded";
    $("nativeExitCode").textContent = finished && n.native_exit !== undefined ? String(n.native_exit) : "\u2014";
    $("nativeReason").textContent = finished && n.native_reason ? n.native_reason : "\u2014";
    $("nativeIram").textContent = n.iram_addr && n.iram_addr !== "0x00000000" ? (n.iram_addr + (n.iram_exec ? " (exec)" : "")) : "\u2014";
  }

  function fillSelect(sel, items, keepEmptyLabel) {
    if (!sel) return;
    const prev = sel.value;
    sel.innerHTML = "";
    const empty = document.createElement("option");
    empty.value = "";
    empty.textContent = keepEmptyLabel;
    sel.appendChild(empty);
    for (const it of items) {
      const o = document.createElement("option");
      o.value = it.value;
      o.textContent = it.label;
      sel.appendChild(o);
    }
    if ([...sel.options].some((o) => o.value === prev)) sel.value = prev;
  }

  let deviceNative = [];
  async function refreshNative() {
    const [builtins, list, st] = await Promise.all([
      api("/api/native/builtins"), api("/api/native"), api("/api/native/status"),
    ]);
    deviceNative = list.programs || [];
    const hostItems = (builtins.programs || []).map((b) => ({ value: "host:" + b.id, label: b.id + " (built-in, " + b.size + " B)" }));
    const devOnly = deviceNative.filter((p) => !(builtins.programs || []).some((b) => b.id === p.id))
      .map((p) => ({ value: "dev:" + p.id, label: p.id + " (on device, slot " + p.slot + ")" }));
    fillSelect($("nativeBuiltin"), hostItems.concat(devOnly), "-- choose a program --");
    const slotItems = deviceNative.map((p) => ({ value: String(p.slot), label: "slot " + p.slot + ": " + p.id + " (" + p.size + " B)" }));
    fillSelect($("nativeSlot"), slotItems, "-- loaded programs --");
    fillSelect($("nativePipeSlot"), slotItems, "-- second program --");
    const ul = $("nativeList");
    ul.innerHTML = "";
    if (!deviceNative.length) {
      const li = document.createElement("li");
      li.textContent = "No native programs loaded yet. Choose a built-in program or upload a .hos file, then click Load.";
      ul.appendChild(li);
    }
    for (const pr of deviceNative) {
      const li = document.createElement("li");
      li.textContent = "slot " + pr.slot + "  " + pr.id + "  flash 0x" + Number(pr.flash_addr).toString(16) + "  " + pr.size + " B";
      ul.appendChild(li);
    }
    renderNativeStatus(st);
  }

  function fileToB64(file) {
    return new Promise((resolve, reject) => {
      const r = new FileReader();
      r.onload = () => resolve(String(r.result).split(",")[1] || "");
      r.onerror = reject;
      r.readAsDataURL(file);
    });
  }

  async function pollConsole() {
    try {
      const data = await api("/api/console?since=" + consoleCursor);
      if (typeof data.cursor === "number") consoleCursor = data.cursor;
      appendConsoleLines(data.lines);
      renderNativeStatus(data.native);
    } catch (e) { /* bridge temporarily unavailable */ }
  }

  async function runConsoleCommand(line) {
    const cmd = String(line || "").trim();
    if (!cmd) return;
    cmdHistory.push(cmd);
    cmdHistoryIdx = cmdHistory.length;
    if (cmd === "clear") { clearConsole(); return; }
    await api("/api/console/cmd", { method: "POST", body: JSON.stringify({ line: cmd }) });
    await pollConsole();
    await refreshNative();
    await refreshEpd();
  }

  function clearConsole() {
    consoleFloor = consoleCursor;
    $("liveConsoleOut").innerHTML = "";
  }

  function slotId(selId) {
    const v = $(selId).value;
    if (v === "") return "";
    const pr = deviceNative.find((p) => String(p.slot) === v);
    return pr ? pr.id : "";
  }

  async function loadSelected(runAfter) {
    const file = $("nativeFile").files[0];
    const choice = $("nativeBuiltin").value;
    let id = $("nativeId").value.trim();
    let loaded = true;
    if (file) {
      if (!id) id = file.name.replace(/\.hos$/i, "");
      const hos_b64 = await fileToB64(file);
      const res = await api("/api/native/load", { method: "POST", body: JSON.stringify({ id, hos_b64 }) });
      if (!res.ok) {
        loaded = false;
        showToast("Load failed: " + (res.error || "unknown"), true);
      } else if (res.id) {
        id = res.id;
        $("nativeId").value = id;
      }
    } else if (choice.startsWith("host:")) {
      id = choice.slice(5);
      $("nativeId").value = id;
      const res = await api("/api/console/cmd", { method: "POST", body: JSON.stringify({ line: "load " + id }) });
      if (!res.ok) loaded = false;
    } else if (choice.startsWith("dev:")) {
      id = choice.slice(4);
      $("nativeId").value = id;
    } else if (!id || !deviceNative.some((p) => p.id === id)) {
      showToast("Choose a built-in program or a .hos file to load", true);
      return;
    }
    if (runAfter && loaded) {
      await api("/api/console/cmd", { method: "POST", body: JSON.stringify({ line: "run " + id + " " + ($("nativeTimeout").value || "0") }) });
    }
    await pollConsole();
    await refreshNative();
    if (runAfter) $("nativeSlot").value = String((deviceNative.find((p) => p.id === id) || {}).slot ?? "");
  }

  const bindNative = (id, fn) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener("click", fn);
  };
  bindNative("btnNativeRefresh", refreshNative);
  bindNative("btnNativeLoad", () => loadSelected(false));
  bindNative("btnNativeLoadRun", () => loadSelected(true));
  bindNative("btnNativeStart", async () => {
    const id = slotId("nativeSlot") || $("nativeId").value.trim();
    if (!id) return showToast("Choose a slot to run", true);
    await api("/api/console/cmd", { method: "POST", body: JSON.stringify({ line: "run " + id + " " + ($("nativeTimeout").value || "0") }) });
    await pollConsole();
    await refreshNative();
  });
  bindNative("btnNativePipe", async () => {
    const a = slotId("nativeSlot");
    const b = slotId("nativePipeSlot");
    if (!a || !b) return showToast("Choose the source slot and the pipe-into slot", true);
    await api("/api/console/cmd", { method: "POST", body: JSON.stringify({ line: "pipe " + a + " " + b + " " + ($("nativeTimeout").value || "0") }) });
    await pollConsole();
    await refreshNative();
  });
  bindNative("btnNativeDebug", async () => {
    await api("/api/console/cmd", { method: "POST", body: JSON.stringify({ line: "status" }) });
    await pollConsole();
    await refreshNative();
  });
  bindNative("btnNativeStop", async () => {
    await api("/api/console/cmd", { method: "POST", body: JSON.stringify({ line: "stop" }) });
    await pollConsole();
    await refreshNative();
  });
  $("nativeBuiltin").addEventListener("change", () => {
    const v = $("nativeBuiltin").value;
    if (v.startsWith("host:") || v.startsWith("dev:")) $("nativeId").value = v.slice(v.indexOf(":") + 1);
  });
  $("nativeSlot").addEventListener("change", () => {
    const id = slotId("nativeSlot");
    if (id) $("nativeId").value = id;
  });

  $("consoleCmdForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = $("consoleCmdInput");
    const line = input.value;
    input.value = "";
    await runConsoleCommand(line);
  });
  $("consoleCmdInput").addEventListener("keydown", (e) => {
    if (e.key === "ArrowUp" && cmdHistory.length) {
      e.preventDefault();
      cmdHistoryIdx = Math.max(0, cmdHistoryIdx - 1);
      e.target.value = cmdHistory[cmdHistoryIdx] || "";
    } else if (e.key === "ArrowDown" && cmdHistory.length) {
      e.preventDefault();
      cmdHistoryIdx = Math.min(cmdHistory.length, cmdHistoryIdx + 1);
      e.target.value = cmdHistory[cmdHistoryIdx] || "";
    }
  });
  $("btnConsoleClear").addEventListener("click", clearConsole);

  refreshNative();
  pollConsole();
  setInterval(pollConsole, 700);
  setInterval(refreshState, 2500);
})();
