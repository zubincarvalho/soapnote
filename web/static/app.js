// Margin — front-end logic for the SOAP note demo.
"use strict";

const SECTION_NAMES = { S: "Subjective", O: "Objective", A: "Assessment", P: "Plan" };
const SECTION_ORDER = ["S", "O", "A", "P"];

const el = (id) => document.getElementById(id);
const form = el("encounter-form");
const statusDot = el("status-dot");
const statusText = el("status-text");
const generateBtn = el("generate-btn");
const clearBtn = el("clear-btn");
const copyBtn = el("copy-btn");
const retryBtn = el("retry-btn");

const states = {
  empty: el("state-empty"),
  loading: el("state-loading"),
  error: el("state-error"),
  chart: el("chart"),
};

const API_BASE = (window.SOAP_API_BASE || "").replace(/\/+$/, "");
let mode = "sample"; // "backend" once a live /api/status responds
let lastNote = null; // { meta, sections } for copy

// --- State machine ----------------------------------------------------
function show(which) {
  for (const [key, node] of Object.entries(states)) {
    node.hidden = key !== which;
  }
  copyBtn.disabled = which !== "chart";
}

// --- Model status ------------------------------------------------------
function setStatus(state, detail) {
  if (state === "sample") {
    statusDot.className = "status__dot status__dot--sample";
    statusText.textContent = "Sample mode";
    generateBtn.disabled = false;
    return;
  }
  statusDot.className = "status__dot status__dot--" + (state === "ready" ? "ready" : state === "error" ? "error" : "loading");
  if (state === "ready") {
    statusText.textContent = "Model ready";
    generateBtn.disabled = false;
  } else if (state === "error") {
    statusText.textContent = "Model unavailable";
    generateBtn.disabled = true;
  } else {
    statusText.textContent = "Starting model";
    generateBtn.disabled = true;
  }
  if (state === "error" && detail) {
    el("error-msg").textContent = detail;
  }
}

// Detect whether a live inference backend is reachable. Falls back to sample mode.
async function detectMode() {
  try {
    const res = await fetch(API_BASE + "/api/status", { cache: "no-store" });
    if (res.ok) {
      const data = await res.json();
      mode = "backend";
      if (data.default_router) {
        const radio = form.querySelector(`input[name="router"][value="${data.default_router}"]`);
        if (radio) radio.checked = true;
      }
      setStatus(data.state, data.detail);
      if (data.state === "loading") setTimeout(pollStatus, 1500);
      return;
    }
  } catch (_) {
    // no backend; use bundled samples
  }
  mode = "sample";
  setStatus("sample");
}

async function pollStatus() {
  try {
    const res = await fetch(API_BASE + "/api/status", { cache: "no-store" });
    const data = await res.json();
    setStatus(data.state, data.detail);
    if (data.state === "loading") setTimeout(pollStatus, 1500);
  } catch (_) {
    setStatus("error", "Cannot reach the inference server.");
  }
}

// --- Helpers -----------------------------------------------------------
function patientLine(values) {
  const bits = [];
  const demo = [values.age && `${values.age} yo`, values.sex].filter(Boolean).join(" ");
  if (demo) bits.push(demo);
  if (values.visit_type) bits.push(values.visit_type);
  if (values.chief_complaint) bits.push("CC: " + values.chief_complaint);
  return bits.join("  ·  ") || "Patient encounter";
}

function timestamp() {
  const d = new Date();
  return d.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" }) +
    "  " + d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
}

// Per-utterance routing from the backend: [{speaker, text, section}].
function renderRouting(router, routed) {
  const box = el("routing");
  const list = el("routing-list");
  list.textContent = "";
  if (!routed || !routed.length) {
    box.hidden = true;
    return;
  }
  el("routing-router").textContent = router ? "· " + router : "";
  for (const item of routed) {
    const li = document.createElement("li");
    li.className = "routing__item";
    const tag = document.createElement("span");
    tag.className = "routing__tag routing__tag--" + item.section;
    tag.textContent = item.section;
    tag.title = SECTION_NAMES[item.section] || item.section;
    const text = document.createElement("span");
    text.className = "routing__text";
    text.textContent = item.speaker + ": " + item.text;
    li.append(tag, text);
    list.appendChild(li);
  }
  box.hidden = false;
}

function renderChart(meta, sections) {
  const body = el("chart-body");
  body.textContent = "";
  const tpl = el("section-template");

  for (const key of SECTION_ORDER) {
    const node = tpl.content.firstElementChild.cloneNode(true);
    node.classList.add("soap--" + key);
    const tab = node.querySelector(".soap__tab");
    tab.setAttribute("data-letter", key);

    const labelId = "soap-label-" + key;
    const label = node.querySelector(".soap__label");
    label.textContent = SECTION_NAMES[key].toUpperCase();
    label.id = labelId;
    node.setAttribute("aria-labelledby", labelId);

    const text = node.querySelector(".soap__text");
    const value = (sections[key] || "").trim();
    if (value) {
      text.textContent = value;
    } else {
      text.textContent = "No content drafted for this section.";
      text.classList.add("soap__text--empty");
    }
    body.appendChild(node);
  }

  el("chart-patient").textContent = meta.patient;
  el("chart-stamp").textContent = meta.stamp;
  states.chart.setAttribute("data-fresh", "true");
  show("chart");
  // Clear the fresh flag after the reveal so re-layouts do not replay it.
  setTimeout(() => states.chart.removeAttribute("data-fresh"), 600);
}

function noteToText(meta, sections) {
  const lines = ["SOAP NOTE", meta.patient, "Generated " + meta.stamp, ""];
  for (const key of SECTION_ORDER) {
    lines.push(SECTION_NAMES[key].toUpperCase());
    lines.push((sections[key] || "").trim() || "—");
    lines.push("");
  }
  return lines.join("\n").trim() + "\n";
}

// --- Generate ----------------------------------------------------------
async function handleSubmit(event) {
  event.preventDefault();
  const data = new FormData(form);
  const values = Object.fromEntries(data.entries());

  if (!String(values.notes || "").trim() && !String(values.chief_complaint || "").trim()) {
    show("error");
    el("error-msg").textContent = "Add a chief complaint or encounter notes before generating.";
    return;
  }

  show("loading");
  try {
    let sections;
    let routing = null;
    if (mode === "backend") {
      const res = await fetch(API_BASE + "/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(values),
      });
      const payload = await res.json();
      if (!res.ok) {
        throw new Error(payload.error || "The note could not be generated.");
      }
      sections = payload.sections;
      routing = { router: payload.router, routed: payload.routed };
    } else {
      // Sample mode: no model. Brief pause so the loading state is visible.
      await new Promise((r) => setTimeout(r, 650));
      sections = window.draftSampleNote(values);
    }
    const meta = { patient: patientLine(values), stamp: timestamp() };
    lastNote = { meta, sections };
    renderChart(meta, sections);
    renderRouting(routing && routing.router, routing && routing.routed);
  } catch (err) {
    show("error");
    el("error-msg").textContent =
      err.message || "The note could not be generated. Check the encounter details and try again.";
  }
}

// --- Copy / clear ------------------------------------------------------
async function handleCopy() {
  if (!lastNote) return;
  const text = noteToText(lastNote.meta, lastNote.sections);
  try {
    await navigator.clipboard.writeText(text);
    flashCopy("Copied");
  } catch (_) {
    // Fallback for environments without the async clipboard API.
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
    flashCopy("Copied");
  }
}

function flashCopy(label) {
  const original = copyBtn.textContent;
  copyBtn.textContent = label;
  setTimeout(() => { copyBtn.textContent = original; }, 1400);
}

function handleClear() {
  form.reset();
  lastNote = null;
  show("empty");
  el("error-msg").textContent =
    "The note could not be generated. Check the encounter details and try again.";
  el("age").focus();
}

// --- Wire up -----------------------------------------------------------
form.addEventListener("submit", handleSubmit);
copyBtn.addEventListener("click", handleCopy);
clearBtn.addEventListener("click", handleClear);
retryBtn.addEventListener("click", () => form.requestSubmit());

show("empty");
detectMode();
