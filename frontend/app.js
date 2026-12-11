"use strict";
// Minecraft Forge AI — Phase 1 browser client. No build step: plain JS.

const $ = (sel) => document.querySelector(sel);
const state = { token: "", meta: null, system: null, projects: [], project: null, convs: [], conv: null, providers: [], streaming: false, modelOk: false };

// ---- token storage (browser storage can be unavailable; fall back to memory) ----
const store = {
  get(k) { try { return localStorage.getItem(k) || ""; } catch { return ""; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* memory only */ } },
  del(k) { try { localStorage.removeItem(k); } catch { /* ignore */ } },
};

function toast(msg) {
  const t = $("#toast"); t.textContent = msg; t.hidden = false;
  clearTimeout(toast.timer); toast.timer = setTimeout(() => (t.hidden = true), 3000);
}
function esc(s) { return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
function openModal(id) { $(id).hidden = false; }
function closeModals() { document.querySelectorAll(".modal").forEach((m) => { if (m.id !== "modal-login") m.hidden = true; }); }

async function api(path, opts = {}) {
  const headers = { ...(opts.headers || {}) };
  if (state.token) headers.Authorization = `Bearer ${state.token}`;
  if (opts.json !== undefined) { headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(opts.json); }
  const res = await fetch(`/api${path}`, { ...opts, headers });
  if (res.status === 401) { showLogin("Token was rejected."); throw new Error("unauthorized"); }
  if (opts.raw) return res;
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

// ---- login ----
function showLogin(err = "") { $("#login-error").textContent = err; openModal("#modal-login"); }
$("#login-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  state.token = $("#login-token").value.trim();
  try { await api("/meta"); store.set("forge-token", state.token); $("#modal-login").hidden = true; await boot(); }
  catch (err) { if (err.message !== "unauthorized") $("#login-error").textContent = err.message; }
});

// ---- mobile tabs ----
document.querySelectorAll("[data-go]").forEach((b) => b.addEventListener("click", () => ($("#app").dataset.tab = b.dataset.go)));
document.querySelectorAll("[data-close]").forEach((b) => b.addEventListener("click", closeModals));

// ---- projects ----
async function loadProjects() {
  state.projects = await api("/projects");
  const ul = $("#project-list");
  ul.innerHTML = state.projects.length ? "" : '<li class="muted small">No projects yet</li>';
  for (const p of state.projects) {
    const li = document.createElement("li");
    li.className = state.project && state.project.id === p.id ? "active" : "";
    li.innerHTML = `${esc(p.name)}<span class="sub">${esc(p.edition)} · ${esc(p.framework)} · ${esc(p.mc_version)}</span>`;
    li.addEventListener("click", () => openProject(p.id));
    ul.appendChild(li);
  }
}

function fillFrameworks() {
  const form = $("#project-form");
  const list = state.meta.frameworks[form.edition.value] || [];
  form.framework.innerHTML = list.map((f) => `<option value="${f}">${f}</option>`).join("");
}
$("#btn-new-project").addEventListener("click", () => { $("#project-form").reset(); fillFrameworks(); $("#project-error").textContent = ""; openModal("#modal-project"); });
$("#project-form").edition.addEventListener("change", fillFrameworks);
$("#project-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = e.target;
  try {
    const p = await api("/projects", { method: "POST", json: {
      name: f.name.value, description: f.description.value, edition: f.edition.value,
      mc_version: f.mc_version.value, framework: f.framework.value } });
    closeModals(); await loadProjects(); await openProject(p.id);
  } catch (err) { $("#project-error").textContent = err.message; }
});

async function openProject(id) {
  state.project = await api(`/projects/${id}`);
  store.set("forge-project", id);
  const p = state.project;
  $("#chat-project-name").textContent = p.name;
  $("#project-info").innerHTML = `
    <dt>Edition</dt><dd>${esc(p.edition)}</dd><dt>Version</dt><dd>${esc(p.mc_version)}</dd>
    <dt>Framework</dt><dd>${esc(p.framework)}</dd><dt>About</dt><dd>${esc(p.description || "—")}</dd>`;
  renderHistory(p.history);
  ["#btn-new-file", "#btn-delete-project", "#input", "#btn-send"].forEach((s) => ($(s).disabled = false));
  await Promise.all([loadProjects(), loadTree(), loadConversations()]);
  $("#app").dataset.tab = "chat";
}

$("#btn-delete-project").addEventListener("click", async () => {
  const p = state.project; if (!p) return;
  const typed = window.prompt(`This deletes "${p.name}" and all its files. It cannot be undone.\nType the project name to confirm:`);
  if (typed === null) return;
  try {
    await api(`/projects/${p.id}?confirm=${encodeURIComponent(typed)}`, { method: "DELETE" });
    state.project = null; store.del("forge-project"); location.reload();
  } catch (err) { toast(err.message); }
});

// ---- files ----
function renderHistory(items) {
  $("#history").innerHTML = (items || []).map((h) =>
    `<li>${new Date(h.created_at * 1000).toLocaleString()} · ${esc(h.kind)} · ${esc(h.detail)}</li>`).join("");
}
async function loadTree() {
  const [tree, detail] = await Promise.all([api(`/projects/${state.project.id}/tree`), api(`/projects/${state.project.id}`)]);
  renderHistory(detail.history);
  const ul = $("#file-tree");
  ul.innerHTML = tree.length ? "" : '<li class="dir">No files yet</li>';
  for (const f of tree) {
    const depth = f.path.split("/").length - 1;
    const li = document.createElement("li");
    li.className = f.type;
    li.style.paddingLeft = `${6 + depth * 14}px`;
    li.textContent = (f.type === "dir" ? "▸ " : "") + f.path.split("/").pop();
    li.title = f.path;
    if (f.type === "file") li.addEventListener("click", () => openEditor(f.path));
    ul.appendChild(li);
  }
}

$("#btn-new-file").addEventListener("click", () => {
  const path = window.prompt("New file path (e.g. src/main/resources/plugin.yml):");
  if (path) openEditor(path.trim(), "");
});

// Editor: Monaco from the CDN when reachable, a plain textarea otherwise.
const editor = { monaco: null, instance: null, path: "", loading: null };
function languageFor(path) {
  const ext = path.split(".").pop().toLowerCase();
  return ({ java: "java", kt: "kotlin", kts: "kotlin", json: "json", mcmeta: "json", yml: "yaml", yaml: "yaml",
    js: "javascript", ts: "typescript", py: "python", xml: "xml", md: "markdown", toml: "ini", properties: "ini" })[ext] || "plaintext";
}
function loadMonaco() {
  if (editor.loading) return editor.loading;
  editor.loading = new Promise((resolve) => {
    const base = "https://cdn.jsdelivr.net/npm/monaco-editor@0.52.2/min/vs";
    const s = document.createElement("script");
    const timer = setTimeout(() => resolve(null), 8000);
    s.src = `${base}/loader.js`;
    s.onerror = () => { clearTimeout(timer); resolve(null); };
    s.onload = () => {
      window.require.config({ paths: { vs: base } });
      window.require(["vs/editor/editor.main"], () => { clearTimeout(timer); resolve(window.monaco); }, () => { clearTimeout(timer); resolve(null); });
    };
    document.head.appendChild(s);
  });
  return editor.loading;
}
async function openEditor(path, preset) {
  let content = preset;
  if (content === undefined) {
    try { content = (await api(`/projects/${state.project.id}/file?path=${encodeURIComponent(path)}`)).content; }
    catch (err) { toast(err.message); return; }
  }
  editor.path = path;
  $("#editor-path").textContent = path;
  $("#editor-state").textContent = "";
  openModal("#modal-editor");
  const host = $("#editor-host");
  host.innerHTML = "";
  editor.instance = null;
  const monaco = await loadMonaco();
  if (monaco) {
    editor.instance = monaco.editor.create(host, { value: content, language: languageFor(path), theme: "vs-dark",
      automaticLayout: true, minimap: { enabled: false }, fontSize: 13 });
  } else {
    const ta = document.createElement("textarea"); ta.value = content; ta.spellcheck = false; host.appendChild(ta);
  }
}
function editorValue() { return editor.instance ? editor.instance.getValue() : $("#editor-host textarea").value; }
async function saveFile(path, content) {
  await api(`/projects/${state.project.id}/file?path=${encodeURIComponent(path)}`, { method: "PUT", json: { content } });
  await loadTree();
}
$("#editor-save").addEventListener("click", async () => {
  try { await saveFile(editor.path, editorValue()); $("#editor-state").textContent = "Saved"; }
  catch (err) { $("#editor-state").textContent = err.message; }
});
$("#editor-delete").addEventListener("click", async () => {
  if (!window.confirm(`Delete ${editor.path}? This cannot be undone.`)) return;
  try { await api(`/projects/${state.project.id}/file?path=${encodeURIComponent(editor.path)}&confirm=true`, { method: "DELETE" }); closeModals(); await loadTree(); }
  catch (err) { toast(err.message); }
});

// ---- chat ----
async function loadConversations(selectId, reopen = true) {
  state.convs = await api(`/projects/${state.project.id}/conversations`);
  if (!state.convs.length) state.convs = [await api(`/projects/${state.project.id}/conversations`, { method: "POST", json: {} })];
  const sel = $("#conv-select");
  sel.innerHTML = state.convs.map((c) => `<option value="${c.id}">${esc(c.title)}</option>`).join("");
  sel.value = selectId || state.convs[0].id;
  if (reopen) await openConversation(sel.value);
}
$("#conv-select").addEventListener("change", (e) => openConversation(e.target.value));
$("#btn-new-chat").addEventListener("click", async () => {
  if (!state.project) return;
  const c = await api(`/projects/${state.project.id}/conversations`, { method: "POST", json: {} });
  await loadConversations(c.id);
});

async function openConversation(id) {
  state.conv = await api(`/conversations/${id}`);
  const box = $("#messages");
  box.innerHTML = "";
  if (!state.conv.messages.length) box.innerHTML = '<div class="empty">Ask for a feature, paste an error, or describe a plugin idea.</div>';
  for (const m of state.conv.messages) addMessage(m.role, m.content, m.error, m.model, m.meta);
}

// Minimal, safe markdown: fenced code blocks, headings, bold, inline code, paragraphs.
function renderMarkdown(text, streaming) {
  const out = [];
  const parts = text.split(/```/);
  parts.forEach((part, i) => {
    if (i % 2 === 1) {
      const nl = part.indexOf("\n");
      const lang = nl >= 0 ? part.slice(0, nl).trim() : "";
      const code = nl >= 0 ? part.slice(nl + 1) : part;
      // Path hint: the last "File: …" line written before this block.
      const before = parts[i - 1] || "";
      const m = before.match(/File:\s*`?([\w./\-]+)`?\s*$/);
      const closed = i < parts.length - 1 || !streaming;
      out.push(`<div class="code"><div class="bar"><span>${esc(m ? m[1] : lang || "code")}</span>${closed
        ? `<span><button class="btn small" data-copy>Copy</button> <button class="btn small" data-save="${esc(m ? m[1] : "")}">Save to project</button></span>` : ""}</div><pre><code>${esc(code)}</code></pre></div>`);
    } else {
      const blocks = part.split(/\n{2,}/).map((b) => b.trim()).filter(Boolean);
      for (const b of blocks) {
        let h = esc(b).replace(/`([^`\n]+)`/g, "<code>$1</code>").replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
        if (/^#{1,3} /.test(b)) out.push(`<h4>${h.replace(/^#{1,3} /, "")}</h4>`);
        else out.push(`<p>${h.replace(/\n/g, "<br>")}</p>`);
      }
    }
  });
  return out.join("");
}

// Speed line under a reply: tokens, tokens per second, thinking time.
function statsText(meta) {
  if (!meta) return "";
  const bits = [];
  if (meta.completion_tokens) bits.push(`${meta.completion_tokens.toLocaleString()} tokens`);
  if (meta.tokens_per_s) bits.push(`${meta.tokens_per_s} tok/s`);
  if (meta.seconds) bits.push(`${Math.round(meta.seconds)} s`);
  return bits.length ? ` · ${bits.join(" · ")}` : "";
}

function addMessage(role, content, error, model, meta) {
  const box = $("#messages");
  box.querySelector(".empty")?.remove();
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.innerHTML = `<div class="who">${role === "user" ? "You" : `Forge AI${model ? ` · ${esc(model)}` : ""}`}<span class="stats">${esc(statsText(meta))}</span></div>
    <div class="body"><details class="thinking" hidden><summary>Thinking…</summary><pre></pre></details><div class="answer"></div></div>`;
  const answer = div.querySelector(".answer");
  answer.innerHTML = role === "user" ? `<p>${esc(content).replace(/\n/g, "<br>")}</p>` : renderMarkdown(content, false);
  if (meta && meta.truncated) answer.insertAdjacentHTML("afterend", `<div class="note">Reply hit the token limit and was cut off. Ask the AI to continue.</div>`);
  if (error) div.querySelector(".body").insertAdjacentHTML("beforeend", `<div class="err">⚠ ${esc(error)}</div>`);
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
  return div;
}

$("#messages").addEventListener("click", async (e) => {
  const btn = e.target.closest("button"); if (!btn) return;
  const code = btn.closest(".code")?.querySelector("code")?.textContent ?? "";
  if (btn.hasAttribute("data-copy")) {
    try { await navigator.clipboard.writeText(code); toast("Copied"); } catch { toast("Copy not allowed here"); }
  } else if (btn.hasAttribute("data-save")) {
    const path = window.prompt("Save to which file in the project?", btn.dataset.save || "");
    if (!path) return;
    try { await saveFile(path.trim(), code); toast(`Saved ${path.trim()}`); } catch (err) { toast(err.message); }
  }
});

$("#input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) $("#composer").requestSubmit();
});
$("#composer").addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = $("#input").value.trim();
  if (!text || !state.conv || state.streaming) return;
  state.streaming = true; $("#btn-send").disabled = true; $("#input").value = "";
  addMessage("user", text);
  const div = addMessage("assistant", "");
  const body = div.querySelector(".body"), answer = div.querySelector(".answer");
  const think = div.querySelector(".thinking"), thinkPre = think.querySelector("pre"), thinkSum = think.querySelector("summary");
  answer.classList.add("cursor");
  let reply = "", thought = "", thinkStart = 0, thinkSecs = 0;
  const scroll = () => { const m = $("#messages"); if (m.scrollHeight - m.scrollTop - m.clientHeight < 200) m.scrollTop = m.scrollHeight; };
  const json = { message: text };
  if (!$("#think").hidden && $("#think").value) json.thinking = $("#think").value;
  try {
    const res = await api(`/conversations/${state.conv.id}/messages`, { method: "POST", json, raw: true });
    if (!res.ok) { const d = await res.json().catch(() => ({})); throw new Error(d.error || `HTTP ${res.status}`); }
    const reader = res.body.getReader(); const dec = new TextDecoder(); let buf = "";
    for (;;) {
      const { value, done } = await reader.read(); if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) >= 0) {
        const raw = buf.slice(0, idx); buf = buf.slice(idx + 2);
        const ev = (raw.match(/^event: (.*)$/m) || [])[1];
        const data = JSON.parse((raw.match(/^data: (.*)$/m) || [, "{}"])[1]);
        if (ev === "thinking") {
          if (!thought) { thinkStart = Date.now(); think.hidden = false; }
          thought += data.text; thinkPre.textContent = thought;
          thinkSum.textContent = `Thinking… (${thought.split(/\s+/).length} words)`;
          if (think.open) thinkPre.scrollTop = thinkPre.scrollHeight;
          scroll();
        } else if (ev === "token") {
          if (thought && !thinkSecs) { thinkSecs = Math.max(1, Math.round((Date.now() - thinkStart) / 1000)); thinkSum.textContent = `Thought for ${thinkSecs} s`; }
          reply += data.text; answer.innerHTML = renderMarkdown(reply, true); scroll();
        } else if (ev === "start") {
          div.querySelector(".who").firstChild.textContent = `Forge AI · ${data.model}${data.thinking ? ` · think ${data.thinking}` : ""}`;
        } else if (ev === "done") {
          div.querySelector(".stats").textContent = statsText(data.meta);
          if (data.meta && data.meta.truncated) answer.insertAdjacentHTML("afterend", `<div class="note">Reply hit the token limit and was cut off. Ask the AI to continue.</div>`);
        } else if (ev === "error") {
          body.insertAdjacentHTML("beforeend", `<div class="err">⚠ ${esc(data.message)}</div>`);
        }
      }
    }
    if (thought && !thinkSecs) thinkSum.textContent = `Thought for ${Math.max(1, Math.round((Date.now() - thinkStart) / 1000))} s`;
    answer.innerHTML = renderMarkdown(reply, false);
  } catch (err) {
    body.insertAdjacentHTML("beforeend", `<div class="err">⚠ ${esc(err.message)}</div>`);
  } finally {
    answer.classList.remove("cursor"); state.streaming = false; $("#btn-send").disabled = false;
    // Refresh chat titles only, so the thinking shown above the reply stays on screen.
    if (state.conv) { const cid = state.conv.id; loadConversations(cid, false).catch(() => {}); }
  }
});

// ---- model settings ----
async function loadProviders() {
  state.providers = await api("/providers");
  const ul = $("#provider-list");
  ul.innerHTML = "";
  for (const p of state.providers) {
    const li = document.createElement("li");
    li.innerHTML = `<div class="row between"><span>${esc(p.name)}${p.is_default ? " <span class='muted small'>(default)</span>" : ""}</span>
      <span class="row gap"><button class="btn small" data-test>Test</button><button class="btn small" data-edit>Edit</button><button class="btn small danger" data-del>✕</button></span></div>
      <span class="sub">${esc(p.model)} @ ${esc(p.base_url)}${p.managed ? " · this pod's GPU" : ""}</span><span class="sub" data-result></span>`;
    if (p.managed) li.querySelector("[data-del]").remove();
    li.querySelector("[data-test]").addEventListener("click", async () => {
      const r = await api(`/providers/${p.id}/health`).catch((e) => ({ ok: false, detail: e.message }));
      li.querySelector("[data-result]").textContent = (r.ok ? "✓ " : "✗ ") + r.detail;
    });
    li.querySelector("[data-edit]").addEventListener("click", () => {
      const f = $("#provider-form");
      for (const k of ["id", "name", "base_url", "model", "api_key_env"]) f[k].value = p[k] || "";
      f.params.value = p.params && Object.keys(p.params).length ? JSON.stringify(p.params) : "";
      f.is_default.checked = p.is_default;
      setManagedForm(p.managed);
    });
    li.querySelector("[data-del]")?.addEventListener("click", async () => {
      if (!window.confirm(`Remove provider "${p.name}"?`)) return;
      try { await api(`/providers/${p.id}`, { method: "DELETE" }); await loadProviders(); } catch (err) { toast(err.message); }
    });
    ul.appendChild(li);
  }
  checkModel();
}
function setManagedForm(managed) {
  const f = $("#provider-form");
  for (const k of ["base_url", "model", "api_key_env", "params"]) f[k].readOnly = managed;
  $("#provider-managed-note").hidden = !managed;
}
function defaultProvider() { return state.providers.find((p) => p.is_default) || state.providers[0]; }

async function checkModel() {
  const def = defaultProvider();
  if (!def) return;
  $("#think").hidden = !def.supports_thinking;
  const r = await api(`/providers/${def.id}/health`).catch((e) => ({ ok: false, detail: e.message }));
  state.modelOk = r.ok;
  $("#model-dot").className = `status-dot ${r.ok ? "ok" : "bad"}`;
  const starting = !r.ok && def.managed && state.system && state.system.model_server.state === "running";
  $("#model-status").textContent = `${def.model}: ${starting ? "starting (downloading or loading, see Model log)" : r.detail}`;
}

// ---- server (GPU, model process, disk) ----
function fmtUptime(s) { if (s == null) return ""; const m = Math.floor(s / 60); return m >= 60 ? `${Math.floor(m / 60)} h ${m % 60} min` : `${m} min`; }
async function loadSystem() {
  const s = state.system = await api("/system");
  const lines = [`<div><span class="muted">Profile</span> ${esc(s.profile.label)}</div>`];
  if (s.gpus.length) for (const g of s.gpus) lines.push(`<div><span class="muted">GPU ${g.index}</span> ${esc(g.name)} · ${Math.round(g.memory_gb)} GB · driver ${esc(g.driver)}</div>`);
  else lines.push(`<div class="bad">No GPU: ${esc(s.gpu_error || "not detected")}</div>`);
  const ms = s.model_server;
  const msText = { running: `running ${fmtUptime(ms.uptime_s)}${ms.restarts ? ` · restarted ${ms.restarts}×` : ""}`,
    exited: `stopped (exit code ${ms.exit_code}), see Model log`, failed: "could not start, see Model log",
    stopped: "not started", external: "not managed by this pod" }[ms.state] || ms.state;
  lines.push(`<div class="${ms.state === "exited" || ms.state === "failed" ? "bad" : ""}"><span class="muted">Model server</span> ${esc(msText)}</div>`);
  if (s.disk && s.disk.free_gb != null) lines.push(`<div><span class="muted">Volume</span> ${s.disk.free_gb} GB free of ${s.disk.total_gb} GB</div>`);
  for (const w of s.warnings) lines.push(`<div class="warn">⚠ ${esc(w)}</div>`);
  $("#server-info").innerHTML = lines.join("");
  $("#btn-restart-model").hidden = ms.state === "external";
  if (s.default_thinking) $("#think").title = `How long the model thinks before answering. Auto = ${s.default_thinking} (FORGE_THINKING).`;
}
async function refreshStatus() {
  await loadSystem().catch(() => {});
  if (!state.providers.length) state.providers = await api("/providers").catch(() => []);
  await checkModel();
}
// Poll while the model is starting (first start downloads it), slowly once it is up.
async function statusLoop() {
  if (state.token) await refreshStatus().catch(() => {});
  setTimeout(statusLoop, state.modelOk ? 60000 : 10000);
}

async function loadLog() {
  try {
    const r = await api("/system/log?lines=300");
    const pre = $("#log-pre"), atEnd = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 40;
    pre.textContent = r.lines.length ? r.lines.join("\n") : "(no output yet)";
    if (atEnd) pre.scrollTop = pre.scrollHeight;
    $("#log-state").textContent = `updated ${new Date().toLocaleTimeString()}`;
  } catch (err) { $("#log-state").textContent = err.message; }
}
$("#btn-log").addEventListener("click", async () => {
  openModal("#modal-log"); await loadLog(); $("#log-pre").scrollTop = $("#log-pre").scrollHeight;
  clearInterval(loadLog.timer);
  loadLog.timer = setInterval(() => { if ($("#modal-log").hidden) clearInterval(loadLog.timer); else if ($("#log-follow").checked) loadLog(); }, 5000);
});
$("#log-refresh").addEventListener("click", loadLog);
$("#btn-restart-model").addEventListener("click", async () => {
  if (!window.confirm("Restart the model server? Replies in progress stop, and loading takes a few minutes.")) return;
  try { await api("/system/model/restart?confirm=true", { method: "POST" }); toast("Model server restarting"); await refreshStatus(); }
  catch (err) { toast(err.message); }
});
$("#think").addEventListener("change", (e) => store.set("forge-think", e.target.value));
$("#btn-settings").addEventListener("click", async () => { openModal("#modal-settings"); await loadProviders(); });
$("#provider-reset").addEventListener("click", () => { $("#provider-form").reset(); setManagedForm(false); });
$("#provider-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = e.target;
  const json = { name: f.name.value, base_url: f.base_url.value, model: f.model.value, api_key_env: f.api_key_env.value, is_default: f.is_default.checked };
  try {
    if (f.params.value.trim()) {
      try { json.params = JSON.parse(f.params.value); } catch { throw new Error("Extra request fields must be valid JSON, e.g. {\"temperature\": 0.2}"); }
      if (!json.params || typeof json.params !== "object" || Array.isArray(json.params)) throw new Error("Extra request fields must be a JSON object");
    }
    if (f.id.value) await api(`/providers/${f.id.value}`, { method: "PUT", json });
    else await api("/providers", { method: "POST", json });
    f.reset(); setManagedForm(false); $("#provider-error").textContent = ""; await loadProviders();
  } catch (err) { $("#provider-error").textContent = err.message; }
});

// ---- boot ----
async function boot() {
  state.meta = await api("/meta");
  await loadProjects();
  state.providers = await api("/providers");
  $("#think").value = store.get("forge-think");
  await loadSystem().catch(() => {});
  checkModel();
  if (!boot.looping) { boot.looping = true; setTimeout(statusLoop, 10000); }
  const last = store.get("forge-project");
  if (last && state.projects.some((p) => p.id === last)) await openProject(last);
  else $("#app").dataset.tab = "projects";
}

(async () => {
  state.token = store.get("forge-token");
  try { await boot(); } catch (err) { if (err.message !== "unauthorized") toast(err.message); }
})();
