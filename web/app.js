const $ = (id) => document.getElementById(id);
const state = { docs: [], scope: null, lastSources: [] };

const fmt = (n) => (n == null ? "–" : n);
const esc = (s) => (s || "").replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error((await r.text()).slice(0, 200));
  return r.json();
}

/* ---------------- status ---------------- */
async function refresh() {
  try {
    const s = await api("/api/system");
    const st = s.stores;
    $("status").innerHTML = [
      pill("pgvector", st.postgres_pgvector.enabled),
      pill("neo4j", st.neo4j.enabled),
      pill("redis", st.redis.enabled),
      pill("embed", s.models.embedder.backend.startsWith("onnx")),
      pill("llm", s.models.llm.enabled),
      `<span class="pill">p50 ${fmt(s.latency_ms.p50)} ms</span>`,
    ].join("");
    const pg = st.postgres_pgvector;
    $("stores").innerHTML = [
      store("documents", pg.documents), store("chunks", pg.chunks),
      store("metrics", pg.metrics), store("hyde", pg.hyde),
      store("graph nodes", st.neo4j.nodes), store("graph rels", st.neo4j.relationships),
      store("cache hits", (st.redis.exact || 0) + (st.redis.semantic || 0) + (st.redis.plan || 0)),
      store("queries", s.latency_ms.n),
    ].join("");
    state.docs = s.documents || [];
    renderDocs();
  } catch (e) {
    $("status").innerHTML = `<span class="pill off">offline</span>`;
  }
}
const pill = (label, on) => `<span class="pill ${on ? "on" : "off"}">${label}</span>`;
const store = (label, v) => `<div class="store"><b>${label}</b><span>${v ?? 0}</span></div>`;

function renderDocs() {
  $("docCount").textContent = state.docs.length;
  $("docs").innerHTML = state.docs.length
    ? state.docs.map((d) => `
      <div class="doc ${state.scope === d.doc_id ? "active" : ""}" data-id="${d.doc_id}">
        <div class="name">${esc(d.company)} ${d.fiscal_year || ""}</div>
        <div class="meta">${esc(d.filename).slice(0, 34)} · ${d.page_count}p · ${d.chunk_count} chunks · ${d.metric_count} metrics</div>
        <div class="meta"><span class="chip ${d.stage === "indexed" ? "done" : d.stage === "failed" ? "fail" : ""}">${d.stage}</span></div>
      </div>`).join("")
    : `<p class="muted">No documents yet.</p>`;
  document.querySelectorAll(".doc").forEach((el) =>
    el.addEventListener("click", () => {
      const id = Number(el.dataset.id);
      state.scope = state.scope === id ? null : id;
      renderDocs();
    }));
}

/* ---------------- upload ---------------- */
$("pick").onclick = () => $("file").click();
$("file").onchange = (e) => e.target.files[0] && upload(e.target.files[0]);
["dragenter", "dragover"].forEach((ev) => $("drop").addEventListener(ev, (e) => { e.preventDefault(); $("drop").classList.add("hot"); }));
["dragleave", "drop"].forEach((ev) => $("drop").addEventListener(ev, (e) => { e.preventDefault(); $("drop").classList.remove("hot"); }));
$("drop").addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) upload(f); });

async function upload(file) {
  const fd = new FormData();
  fd.append("file", file);
  fd.append("company", $("company").value);
  fd.append("doc_type", $("docType").value);
  fd.append("use_llm", $("useLlm").checked ? "true" : "false");
  $("stages").innerHTML = `<div class="stage"><span class="spin"></span><b>upload</b> parsing and indexing…</div>`;
  try {
    const r = await api("/api/ingest", { method: "POST", body: fd });
    $("stages").innerHTML = (r.stages || []).map((s) => `<div class="stage"><b>${s.stage}</b>${esc(s.detail)}</div>`).join("")
      + `<div class="stage"><b>done</b>${r.pages} pages · ${r.chunks} chunks · ${r.metrics} metrics · ${r.entities} entities · ${r.seconds}s</div>`;
    await refresh();
    addBot(`Indexed <strong>${esc(r.company)} ${r.fiscal_year || ""}</strong>: ${r.pages} pages, ${r.sections} sections, ${r.chunks} chunks, ${r.metrics} financial metrics, ${r.entities} graph entities, ${r.hyde_questions} HyDE questions.`, null);
  } catch (e) {
    $("stages").innerHTML = `<div class="stage"><b>error</b>${esc(e.message)}</div>`;
  }
}

/* ---------------- ask ---------------- */
$("ask").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = $("q").value.trim();
  if (!q) return;
  $("q").value = "";
  $("welcome")?.remove();
  addUser(q);
  const holder = addBot(`<span class="spin"></span> routing…`, null);
  $("send").disabled = true;
  try {
    const r = await api("/api/query", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ question: q, doc_ids: state.scope ? [state.scope] : null, no_cache: $("noCache").checked }),
    });
    holder.remove();
    addBot(null, r);
    renderSources(r.sources || []);
    renderTrace(r.trace);
    refresh();
  } catch (err) {
    holder.remove();
    addBot(`Something failed: ${esc(err.message)}`, null);
  } finally {
    $("send").disabled = false;
  }
});

function addUser(text) {
  const el = document.createElement("div");
  el.className = "msg user";
  el.textContent = text;
  $("chat").appendChild(el);
  $("chat").scrollTop = 1e9;
}

function addBot(html, r) {
  const el = document.createElement("div");
  el.className = "msg bot";
  if (!r) { el.innerHTML = html; $("chat").appendChild(el); $("chat").scrollTop = 1e9; return el; }
  const g = r.guardrails || {};
  const faith = (g.faithfulness || {}).score;
  const conf = g.confidence || "–";
  const paths = (r.per_path ? Object.entries(r.per_path).filter(([, n]) => n > 0).map(([p, n]) => `${p}:${n}`).join(" ") : "");
  const tags = [
    tag(`route ${r.route}`, ""),
    r.paths && r.paths.length ? tag(`paths ${r.paths.join("+")}`, "") : "",
    paths ? tag(paths, "") : "",
    tag(`cache ${r.cache}`, r.cache === "miss" ? "" : "good"),
    tag(`${r.latency_ms} ms`, ""),
    faith != null ? tag(`faithfulness ${faith}`, faith >= 0.75 ? "good" : "warn") : tag("faithfulness n/a", "warn"),
    tag(`confidence ${conf}`, conf === "High" ? "good" : conf === "Low" || conf === "Uncertain" ? "warn" : ""),
    r.guardrails && r.guardrails.citations && !r.guardrails.citations.ok ? tag("citation check failed", "bad") : "",
    g.blocked ? tag(`blocked: ${g.reason}`, "bad") : "",
    r.mode && r.mode.startsWith("extractive") ? tag("extractive fallback", "warn") : "",
  ].join("");
  el.innerHTML = `<div class="answer">${linkCitations(esc(r.answer))}</div><div class="meta">${tags}</div>`;
  $("chat").appendChild(el);
  $("chat").scrollTop = 1e9;
  return el;
}

const tag = (t, cls) => (t ? `<span class="tagpill ${cls}">${esc(t)}</span>` : "");
const linkCitations = (text) => text.replace(/\[(\d{1,2})\]/g, (m, n) => `<sup data-n="${n}">${n}</sup>`);

function renderSources(sources) {
  state.lastSources = sources;
  if (!sources.length) { $("sources").innerHTML = `<p class="muted">No citations for this answer.</p>`; return; }
  $("sources").innerHTML = sources.map((s) => `
    <div class="source" data-n="${s.n}">
      <div class="head"><span><span class="n">[${s.n}]</span> ${esc(s.company || "filing")} · p.${s.page ?? "–"}</span><span>${esc(s.path)}</span></div>
      <div class="head"><span>${esc((s.heading || "").slice(0, 46))}</span><span>${s.score}</span></div>
      <p>${esc(s.snippet)}…</p>
    </div>`).join("");
}

function renderTrace(trace) {
  if (!trace || !trace.steps || !trace.steps.length) { $("trace").innerHTML = `<p class="muted">No agent loop for this question (single-pass route).</p>`; return; }
  $("trace").innerHTML = trace.steps.map((s) => `<div class="step"><b>${esc(s.action)}</b> ${esc(JSON.stringify(s.action_input))}<br>${esc(s.thought)}<br><span class="muted">${esc(s.observation)}</span></div>`).join("")
    + `<div class="step"><b>stop</b>${esc(trace.stopped)}</div>`;
}

/* ---------------- samples ---------------- */
async function samples() {
  const s = await api("/api/system").catch(() => null);
  const docs = (s && s.documents) || [];
  const base = [
    "What was total revenue and how did it change year over year?",
    "Summarise the main risk factors in this filing.",
    "Which sections mention competition?",
  ];
  const dyn = docs.length ? [
    `What was ${docs[0].company}'s net income?`,
    `What does ${docs[0].company} say about liquidity?`,
  ] : [];
  $("samples").innerHTML = [...dyn, ...base].map((q) => `<button class="sample">${esc(q)}</button>`).join("");
  document.querySelectorAll(".sample").forEach((b) => (b.onclick = () => { $("q").value = b.textContent; $("ask").requestSubmit(); }));
}

$("q").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("ask").requestSubmit(); }
});

refresh();
samples();
setInterval(refresh, 15000);
