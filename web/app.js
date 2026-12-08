(() => {
  const frameImg = document.getElementById("mujoco-frame");
  const stage = document.getElementById("viewport-stage");
  const connBadge = document.getElementById("conn-badge");
  const providerSelect = document.getElementById("provider-select");
  const phaseLabel = document.getElementById("phase-label");
  const runningBanner = document.getElementById("running-banner");
  const runningLabel = document.getElementById("running-label");

  const hudEe = document.getElementById("hud-ee");
  const hudGripper = document.getElementById("hud-gripper");
  const hudHolding = document.getElementById("hud-holding");
  const objectsGrid = document.getElementById("objects-grid");

  const benchmarkChips = document.getElementById("benchmark-chips");
  const customChips = document.getElementById("custom-chips");
  const selectedScenarioBadge = document.getElementById("selected-scenario-badge");

  const promptForm = document.getElementById("prompt-form");
  const promptInput = document.getElementById("prompt-input");
  const useCacheCheckbox = document.getElementById("use-cache-checkbox");
  const injectSlipCheckbox = document.getElementById("inject-slip-checkbox");
  const slipToggleWrap = document.getElementById("slip-toggle-wrap");
  const runBtn = document.getElementById("run-btn");
  const resetBtn = document.getElementById("reset-btn");
  const clearTraceBtn = document.getElementById("clear-trace-btn");

  const kpiCalls = document.getElementById("kpi-calls");
  const kpiLatency = document.getElementById("kpi-latency");
  const kpiTokens = document.getElementById("kpi-tokens");
  const kpiCost = document.getElementById("kpi-cost");
  const verifyBadge = document.getElementById("verify-badge");
  const verifyDetail = document.getElementById("verify-detail");
  const traceList = document.getElementById("trace-list");

  let ws = null;
  let lastBlobUrl = null;
  let selectedScenarioId = null;
  let isRunning = false;

  // --- WebSocket Connection ---
  function connectWs() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.binaryType = "blob";

    ws.addEventListener("open", () => {
      connBadge.textContent = "MuJoCo Live";
      connBadge.classList.remove("disconnected");
      connBadge.classList.add("connected");
    });

    ws.addEventListener("close", () => {
      connBadge.textContent = "Reconnecting…";
      connBadge.classList.remove("connected");
      connBadge.classList.add("disconnected");
      setTimeout(connectWs, 1500);
    });

    ws.addEventListener("message", (event) => {
      if (event.data instanceof Blob) {
        const nextUrl = URL.createObjectURL(event.data);
        frameImg.src = nextUrl;
        if (lastBlobUrl) URL.revokeObjectURL(lastBlobUrl);
        lastBlobUrl = nextUrl;
        return;
      }

      const msg = JSON.parse(event.data);
      handleServerMessage(msg);
    });
  }

  function sendWs(payload) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
    }
  }

  // --- UI State Updates ---
  function renderSimState(sim) {
    if (!sim) return;
    hudEe.textContent = `(${sim.ee_pos.map((v) => v.toFixed(2)).join(", ")})`;
    hudGripper.textContent = sim.gripper_open ? "Open" : "Closed";
    hudHolding.textContent = sim.holding || "None";

    objectsGrid.innerHTML = "";
    for (const obj of sim.objects) {
      const card = document.createElement("div");
      card.className = "obj-card";

      const tags = [];
      if (obj.zone) tags.push(`<span class="tag ok">${escapeHtml(obj.zone)}</span>`);
      if (obj.fragile) tags.push(`<span class="tag warn">fragile</span>`);
      if (obj.deformable) tags.push(`<span class="tag">${obj.folded ? "folded" : "unfolded"}</span>`);
      if (obj.broken) tags.push(`<span class="tag err">BROKEN</span>`);

      card.innerHTML = `
        <div class="obj-card-top">
          <span>${escapeHtml(obj.name)}</span>
        </div>
        <div class="obj-meta">pos: [${obj.position.map((v) => v.toFixed(2)).join(", ")}]</div>
        <div class="obj-tags">${tags.join("")}</div>
      `;
      objectsGrid.appendChild(card);
    }
  }

  function resetTelemetry() {
    kpiCalls.textContent = "0";
    kpiLatency.textContent = "0.00s";
    kpiTokens.textContent = "0 / 0";
    kpiCost.textContent = "$0.00";
    verifyBadge.className = "verify-badge hidden";
    verifyDetail.classList.add("hidden");
  }

  function setRunningState(running, label = "Agent executing…") {
    isRunning = running;
    runBtn.disabled = running;
    resetBtn.disabled = running;
    runningLabel.textContent = label;
    runningBanner.classList.toggle("hidden", !running);
  }

  function appendTraceItem(html) {
    const empty = traceList.querySelector(".trace-empty");
    if (empty) empty.remove();
    const div = document.createElement("div");
    div.className = "trace-item";
    div.innerHTML = html;
    traceList.appendChild(div);
    traceList.scrollTop = traceList.scrollHeight;
  }

  function handleServerMessage(msg) {
    switch (msg.type) {
      case "state":
      case "reset_done":
        renderSimState(msg.sim);
        if (msg.type === "reset_done") {
          resetTelemetry();
        }
        break;

      case "task_started":
        setRunningState(true, `Running: ${msg.title}`);
        resetTelemetry();
        traceList.innerHTML = "";
        renderSimState(msg.sim);
        appendTraceItem(`
          <div class="trace-item-head">
            <span>GOAL (${escapeHtml(msg.scenario_id)})</span>
          </div>
          <div class="trace-final">${escapeHtml(msg.goal)}</div>
        `);
        break;

      case "step":
        renderSimState(msg.sim);
        if (msg.totals) {
          kpiCalls.textContent = String(msg.totals.llm_calls);
          kpiLatency.textContent = `${(msg.totals.latency_ms / 1000).toFixed(2)}s`;
          kpiTokens.textContent = `${msg.totals.input_tokens.toLocaleString()} / ${msg.totals.output_tokens.toLocaleString()}`;
          kpiCost.textContent = `$${msg.totals.est_cost_per_1k.toFixed(2)}`;
        }
        if (msg.tool_calls && msg.tool_calls.length > 0) {
          const callsHtml = msg.tool_calls
            .map((tc) => {
              const status = tc.result?.status || "ok";
              return `<div class="trace-call"><span class="trace-fn">${escapeHtml(tc.name)}</span>(${escapeHtml(JSON.stringify(tc.args))}) <span class="trace-status ${escapeHtml(status)}">[${escapeHtml(status)}]</span></div>`;
            })
            .join("");
          const locality =
            msg.provider === "cache" ? "CACHE HIT" : msg.is_local ? "LOCAL" : "CLOUD";
          const routeBadge = msg.route_reason
            ? `<div class="obj-meta" style="margin-bottom:0.2rem">Route: ${escapeHtml(msg.route_reason)}</div>`
            : "";
          appendTraceItem(`
            <div class="trace-item-head">
              <span>Turn ${String(msg.turn).padStart(2, "0")} · [${locality}] ${escapeHtml(msg.model)}</span>
              <span>${Math.round(msg.latency_ms)}ms · ${msg.input_tokens}in/${msg.output_tokens}out</span>
            </div>
            ${routeBadge}
            ${callsHtml}
          `);
        } else if (msg.final_text) {
          appendTraceItem(`
            <div class="trace-item-head">
              <span>Turn ${String(msg.turn).padStart(2, "0")} · FINAL RESPONSE</span>
              <span>${Math.round(msg.latency_ms)}ms · ${msg.input_tokens}in/${msg.output_tokens}out</span>
            </div>
            <div class="trace-final">${escapeHtml(msg.final_text)}</div>
          `);
        }
        break;

      case "task_done":
        setRunningState(false);
        renderSimState(msg.sim);
        if (msg.summary) {
          kpiCalls.textContent = String(msg.summary.llm_calls);
          kpiLatency.textContent = `${msg.summary.total_latency_s.toFixed(2)}s`;
          kpiTokens.textContent = `${msg.summary.input_tokens.toLocaleString()} / ${msg.summary.output_tokens.toLocaleString()}`;
          kpiCost.textContent = `$${msg.summary.est_cost_per_1k.toFixed(2)}`;
        }
        if (msg.success !== null && msg.success !== undefined) {
          verifyBadge.textContent = msg.success ? "BENCHMARK PASS" : "BENCHMARK FAIL";
          verifyBadge.className = `verify-badge ${msg.success ? "pass" : "fail"}`;
          verifyDetail.textContent = msg.verify_detail || "";
          verifyDetail.classList.remove("hidden");
        }
        break;

      case "error":
        setRunningState(false);
        appendTraceItem(`
          <div class="trace-item-head"><span class="trace-status error">ERROR</span></div>
          <div class="trace-final">${escapeHtml(msg.message)}</div>
        `);
        break;
    }
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // --- Interactive Camera Controls (Orbit / Pan / Zoom) ---
  let dragMode = null; // "orbit" | "pan"
  let lastX = 0;
  let lastY = 0;
  let pendingCamera = null;
  let rafScheduled = false;

  function flushCamera() {
    rafScheduled = false;
    if (!pendingCamera) return;
    sendWs({ type: "camera", ...pendingCamera });
    pendingCamera = null;
  }

  function queueCameraDelta(delta) {
    if (!pendingCamera) {
      pendingCamera = { d_azimuth: 0, d_elevation: 0, d_distance: 0, pan_x: 0, pan_y: 0 };
    }
    pendingCamera.d_azimuth += delta.d_azimuth || 0;
    pendingCamera.d_elevation += delta.d_elevation || 0;
    pendingCamera.d_distance += delta.d_distance || 0;
    pendingCamera.pan_x += delta.pan_x || 0;
    pendingCamera.pan_y += delta.pan_y || 0;
    if (!rafScheduled) {
      rafScheduled = true;
      requestAnimationFrame(flushCamera);
    }
  }

  stage.addEventListener("contextmenu", (e) => e.preventDefault());
  stage.addEventListener("pointerdown", (e) => {
    dragMode = e.button === 2 || e.shiftKey ? "pan" : "orbit";
    lastX = e.clientX;
    lastY = e.clientY;
    stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener("pointermove", (e) => {
    if (!dragMode) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    if (dragMode === "orbit") {
      queueCameraDelta({ d_azimuth: -dx * 0.45, d_elevation: -dy * 0.35 });
    } else {
      queueCameraDelta({ pan_x: -dx * 0.0022, pan_y: dy * 0.0022 });
    }
  });
  stage.addEventListener("pointerup", () => {
    dragMode = null;
  });
  stage.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      queueCameraDelta({ d_distance: e.deltaY * 0.0012 });
    },
    { passive: false }
  );

  // Camera Presets
  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-preset]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      sendWs({ type: "camera_preset", preset: btn.dataset.preset });
    });
  });

  // --- Prompt Selection & IME-safe Enter Submit ---
  function selectPrompt(goal, scenarioId = null, label = "Custom Prompt") {
    selectedScenarioId = scenarioId;
    promptInput.value = goal;
    selectedScenarioBadge.textContent = label;
    slipToggleWrap.classList.toggle("hidden", Boolean(scenarioId));

    document.querySelectorAll(".suggestion-chip").forEach((c) => {
      c.classList.toggle("active", c.dataset.chipId === (scenarioId || label));
    });
  }

  promptInput.addEventListener("input", () => {
    if (selectedScenarioId) {
      selectedScenarioId = null;
      selectedScenarioBadge.textContent = "Custom Prompt";
      slipToggleWrap.classList.remove("hidden");
      document.querySelectorAll(".suggestion-chip").forEach((c) => c.classList.remove("active"));
    }
  });

  // Modern Web Guidance: IME-safe Enter-to-submit with Safari keyCode === 229 fallback
  promptInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (event.isComposing || event.keyCode === 229) {
        return;
      }
      promptForm.requestSubmit();
    }
  });

  promptForm.addEventListener("submit", (e) => {
    e.preventDefault();
    if (isRunning) return;
    const goal = promptInput.value.trim();
    if (!goal) return;
    sendWs({
      type: "run_task",
      scenario_id: selectedScenarioId,
      goal,
      inject_slip: injectSlipCheckbox.checked,
      use_cache: useCacheCheckbox ? useCacheCheckbox.checked : true,
      provider: providerSelect ? providerSelect.value : "hybrid",
    });
  });

  resetBtn.addEventListener("click", () => sendWs({ type: "reset" }));
  clearTraceBtn.addEventListener("click", () => {
    traceList.innerHTML =
      '<p class="trace-empty">Trace cleared. Pick a scenario or write a custom prompt to run.</p>';
    resetTelemetry();
  });

  // --- Bootstrap Config ---
  async function loadConfig() {
    const res = await fetch("/api/config");
    const cfg = await res.json();
    phaseLabel.textContent = cfg.phase;

    if (providerSelect && Array.isArray(cfg.providers)) {
      providerSelect.innerHTML = "";
      for (const p of cfg.providers) {
        const opt = document.createElement("option");
        opt.value = p.id;
        opt.textContent = p.label;
        if (p.id === cfg.default_provider) opt.selected = true;
        providerSelect.appendChild(opt);
      }
    }

    benchmarkChips.innerHTML = "";
    for (const s of cfg.benchmark_scenarios) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn-chip suggestion-chip";
      btn.dataset.chipId = s.id;
      btn.textContent = `${s.title}`;
      btn.title = s.goal;
      btn.addEventListener("click", () => selectPrompt(s.goal, s.id, `Benchmark · ${s.complexity}`));
      benchmarkChips.appendChild(btn);
    }

    customChips.innerHTML = "";
    for (const c of cfg.custom_suggestions) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn-chip suggestion-chip";
      btn.dataset.chipId = c.title;
      btn.textContent = c.title;
      btn.title = c.goal;
      btn.addEventListener("click", () => selectPrompt(c.goal, null, "Custom Prompt"));
      customChips.appendChild(btn);
    }

    // Pre-select the first benchmark scenario for quick 1-click start
    if (cfg.benchmark_scenarios.length > 0) {
      const first = cfg.benchmark_scenarios[0];
      selectPrompt(first.goal, first.id, `Benchmark · ${first.complexity}`);
    }
  }

  loadConfig();
  connectWs();
})();
