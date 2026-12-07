const DATA_URL = "./expert_annotation_sample.csv";
const SUBMIT_ENDPOINT = window.ANNOTATION_SUBMIT_ENDPOINT || "/submit-annotation";
const SUBMIT_MODE = window.ANNOTATION_SUBMIT_MODE || "auto";
const STORAGE_KEY = "contract-qa-expert-annotation-v2";
const TIME_KEY = `${STORAGE_KEY}-timing`;
const THEME_KEY = "contract-qa-expert-annotation-theme";

const dimensions = [
  {
    key: "expert_correctness",
    label: "Correctness",
    hint: "1 fails, 5 fully correct",
    values: [1, 2, 3, 4, 5],
  },
  {
    key: "expert_completeness",
    label: "Completeness",
    hint: "1 incomplete, 5 complete",
    values: [1, 2, 3, 4, 5],
  },
  {
    key: "expert_faithfulness",
    label: "Faithfulness",
    hint: "1 unsupported, 5 grounded",
    values: [1, 2, 3, 4, 5],
  },
  {
    key: "expert_contractual_soundness",
    label: "Contractual Soundness",
    hint: "1 unsound, 5 sound",
    values: [1, 2, 3, 4, 5],
  },
  {
    key: "expert_factuality",
    label: "Factuality",
    hint: "1 severe hallucination, 5 none",
    values: [1, 2, 3, 4, 5],
  },
];

const state = {
  rows: [],
  annotations: {},
  timing: null,
  filteredIds: [],
  activeId: null,
};

const els = {
  dataStatus: document.getElementById("dataStatus"),
  progressText: document.getElementById("progressText"),
  currentItemText: document.getElementById("currentItemText"),
  progressBar: document.getElementById("progressBar"),
  searchInput: document.getElementById("searchInput"),
  familyFilter: document.getElementById("familyFilter"),
  typeFilter: document.getElementById("typeFilter"),
  statusFilter: document.getElementById("statusFilter"),
  clearFilters: document.getElementById("clearFilters"),
  visibleCount: document.getElementById("visibleCount"),
  itemList: document.getElementById("itemList"),
  itemBadge: document.getElementById("itemBadge"),
  questionTitle: document.getElementById("questionTitle"),
  metaRow: document.getElementById("metaRow"),
  questionText: document.getElementById("questionText"),
  contextText: document.getElementById("contextText"),
  referenceAnswerText: document.getElementById("referenceAnswerText"),
  candidateAnswerText: document.getElementById("candidateAnswerText"),
  scoreControls: document.getElementById("scoreControls"),
  notesInput: document.getElementById("notesInput"),
  flagCheckbox: document.getElementById("flagCheckbox"),
  prevButton: document.getElementById("prevButton"),
  nextButton: document.getElementById("nextButton"),
  submitButton: document.getElementById("submitButton"),
  resetItemButton: document.getElementById("resetItemButton"),
  downloadBackupButton: document.getElementById("downloadBackupButton"),
  importFileInput: document.getElementById("importFileInput"),
  themeToggle: document.getElementById("themeToggle"),
  toast: document.getElementById("toast"),
  submitModal: document.getElementById("submitModal"),
  submitConfirmStep: document.getElementById("submitConfirmStep"),
  submitNameStep: document.getElementById("submitNameStep"),
  submitCancelButton: document.getElementById("submitCancelButton"),
  submitConfirmButton: document.getElementById("submitConfirmButton"),
  submitBackButton: document.getElementById("submitBackButton"),
  submitFinalButton: document.getElementById("submitFinalButton"),
  submitNameInput: document.getElementById("submitNameInput"),
};

function loadAnnotations() {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
  } catch {
    return {};
  }
}

function saveAnnotations() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(state.annotations));
}

function loadTiming() {
  try {
    const saved = JSON.parse(localStorage.getItem(TIME_KEY) || "{}");
    return {
      started_at: saved.started_at || new Date().toISOString(),
      active_ms: Number(saved.active_ms || 0),
      last_resume_at: null,
    };
  } catch {
    return {
      started_at: new Date().toISOString(),
      active_ms: 0,
      last_resume_at: null,
    };
  }
}

function saveTiming(timing = state.timing) {
  if (!timing) return;
  localStorage.setItem(
    TIME_KEY,
    JSON.stringify({
      started_at: timing.started_at,
      active_ms: Math.max(0, Math.round(timing.active_ms || 0)),
    }),
  );
}

function currentTimingSnapshot() {
  const timing = state.timing || loadTiming();
  let activeMs = Number(timing.active_ms || 0);
  if (timing.last_resume_at) {
    activeMs += Date.now() - timing.last_resume_at;
  }
  return {
    started_at: timing.started_at,
    active_ms: Math.max(0, Math.round(activeMs)),
  };
}

function pauseTiming() {
  if (!state.timing) return;
  state.timing = currentTimingSnapshot();
  state.timing.last_resume_at = null;
  saveTiming();
}

function resumeTiming() {
  if (!state.timing) state.timing = loadTiming();
  if (!state.timing.last_resume_at) state.timing.last_resume_at = Date.now();
}

function formatDuration(ms) {
  const totalSeconds = Math.round(ms / 1000);
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;
  return [hours, minutes, seconds].map((part) => String(part).padStart(2, "0")).join(":");
}

function rowById(id) {
  return state.rows.find((row) => row.expert_item_id === id);
}

function annotationFor(id) {
  if (!state.annotations[id]) {
    state.annotations[id] = {
      expert_correctness: "",
      expert_completeness: "",
      expert_faithfulness: "",
      expert_contractual_soundness: "",
      expert_factuality: "",
      expert_notes: "",
      flagged: false,
    };
  }
  return state.annotations[id];
}

function isComplete(id) {
  const annotation = annotationFor(id);
  return dimensions.every((dimension) => annotation[dimension.key] !== "");
}

function isFlagged(id) {
  return Boolean(annotationFor(id).flagged);
}

function showToast(message) {
  els.toast.textContent = message;
  els.toast.classList.add("visible");
  window.clearTimeout(showToast.timer);
  showToast.timer = window.setTimeout(() => els.toast.classList.remove("visible"), 1600);
}

function escapeCsv(value) {
  const text = String(value ?? "");
  return `"${text.replace(/"/g, '""')}"`;
}

function download(filename, content, type) {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

function timestampForFilename(date = new Date()) {
  return date.toISOString().replace(/[:.]/g, "-");
}

function safeName(value) {
  return String(value || "anonymous")
    .trim()
    .replace(/[^a-zA-Z0-9._-]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 80) || "anonymous";
}

function showSubmitModal() {
  return new Promise((resolve) => {
    const cleanup = () => {
      els.submitModal.classList.remove("visible");
      els.submitModal.setAttribute("aria-hidden", "true");
      els.submitCancelButton.onclick = null;
      els.submitConfirmButton.onclick = null;
      els.submitBackButton.onclick = null;
      els.submitFinalButton.onclick = null;
      els.submitNameInput.onkeydown = null;
    };
    const showStep = (step) => {
      els.submitConfirmStep.classList.toggle("hidden", step !== "confirm");
      els.submitNameStep.classList.toggle("hidden", step !== "name");
      if (step === "name") window.setTimeout(() => els.submitNameInput.focus(), 0);
    };
    els.submitNameInput.value = "";
    els.submitModal.classList.add("visible");
    els.submitModal.setAttribute("aria-hidden", "false");
    showStep("confirm");

    els.submitCancelButton.onclick = () => {
      cleanup();
      resolve(null);
    };
    els.submitConfirmButton.onclick = () => showStep("name");
    els.submitBackButton.onclick = () => showStep("confirm");
    els.submitFinalButton.onclick = () => {
      const annotatorName = els.submitNameInput.value.trim();
      if (!annotatorName) {
        showToast("Please enter your name");
        els.submitNameInput.focus();
        return;
      }
      cleanup();
      resolve(annotatorName);
    };
    els.submitNameInput.onkeydown = (event) => {
      if (event.key === "Enter") els.submitFinalButton.click();
      if (event.key === "Escape") els.submitCancelButton.click();
    };
  });
}

function populateFilters() {
  const families = [...new Set(state.rows.map((row) => row.family))].sort();
  const types = [...new Set(state.rows.map((row) => row.type))].sort();

  for (const family of families) {
    const option = document.createElement("option");
    option.value = family;
    option.textContent = family;
    els.familyFilter.append(option);
  }

  for (const type of types) {
    const option = document.createElement("option");
    option.value = type;
    option.textContent = type;
    els.typeFilter.append(option);
  }
}

function applyFilters() {
  const query = els.searchInput.value.trim().toLowerCase();
  const family = els.familyFilter.value;
  const type = els.typeFilter.value;
  const status = els.statusFilter.value;

  state.filteredIds = state.rows
    .filter((row) => {
      const haystack = [
        row.expert_item_id,
        row.contract,
        row.section,
        row.family,
        row.type,
        row.question,
      ]
        .join(" ")
        .toLowerCase();
      if (query && !haystack.includes(query)) return false;
      if (family && row.family !== family) return false;
      if (type && row.type !== type) return false;
      if (status === "complete" && !isComplete(row.expert_item_id)) return false;
      if (status === "incomplete" && isComplete(row.expert_item_id)) return false;
      if (status === "flagged" && !isFlagged(row.expert_item_id)) return false;
      return true;
    })
    .map((row) => row.expert_item_id);

  if (!state.activeId || !state.filteredIds.includes(state.activeId)) {
    state.activeId = state.filteredIds[0] || state.rows[0]?.expert_item_id || null;
  }

  renderList();
  renderActive();
  updateProgress();
}

function renderList() {
  els.itemList.innerHTML = "";
  els.visibleCount.textContent = `${state.filteredIds.length} items`;

  const fragment = document.createDocumentFragment();
  for (const id of state.filteredIds) {
    const row = rowById(id);
    const button = document.createElement("button");
    button.type = "button";
    button.className = `item-row${id === state.activeId ? " active" : ""}`;
    button.addEventListener("click", () => {
      state.activeId = id;
      renderList();
      renderActive();
    });

    const dot = document.createElement("span");
    dot.className = `status-dot${isComplete(id) ? " complete" : ""}${isFlagged(id) ? " flagged" : ""}`;

    const title = document.createElement("div");
    title.className = "item-row-title";
    title.textContent = row.question;

    const meta = document.createElement("div");
    meta.className = "item-row-meta";
    meta.innerHTML = `<span>${row.expert_item_id}</span><span>${row.family}</span><span>${row.section}</span>`;

    button.append(dot, title, meta);
    fragment.append(button);
  }

  els.itemList.append(fragment);
}

function renderMeta(row) {
  els.metaRow.innerHTML = "";
  const chips = [
    row.expert_item_id,
    `Contract Form: ${row.family}`,
    `Contractual Terms and Processes: ${row.type}`,
    `Original Category: ${row.original_type}`,
    row.contract,
    `Section ${row.section}`,
  ];
  for (const chip of chips) {
    const span = document.createElement("span");
    span.className = "meta-chip";
    span.textContent = chip;
    els.metaRow.append(span);
  }
}

function renderScoreControls(row, annotation) {
  els.scoreControls.innerHTML = "";
  for (const dimension of dimensions) {
    const wrapper = document.createElement("div");
    wrapper.className = "score-row";

    const label = document.createElement("div");
    label.className = "score-label";
    label.innerHTML = `<strong>${dimension.label}</strong><span class="score-hint">${dimension.hint}</span>`;

    const options = document.createElement("div");
    options.className = `score-options${dimension.penalty ? " penalty" : ""}`;

    for (const value of dimension.values) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = `score-option${String(annotation[dimension.key]) === String(value) ? " selected" : ""}`;
      button.textContent = value;
      button.addEventListener("click", () => {
        annotationFor(row.expert_item_id)[dimension.key] = value;
        saveAnnotations();
        renderActive();
        renderList();
        updateProgress();
      });
      options.append(button);
    }

    wrapper.append(label, options);
    els.scoreControls.append(wrapper);
  }
}

function renderActive() {
  const row = rowById(state.activeId);
  if (!row) return;

  const annotation = annotationFor(row.expert_item_id);
  els.itemBadge.textContent = row.expert_item_id;
  els.questionTitle.textContent = row.question;
  els.questionText.textContent = row.question;
  els.contextText.textContent = row.context;
  els.referenceAnswerText.textContent = row.reference_answer;
  els.candidateAnswerText.textContent = row.candidate_answer;
  els.notesInput.value = annotation.expert_notes || "";
  els.flagCheckbox.checked = Boolean(annotation.flagged);
  renderMeta(row);
  renderScoreControls(row, annotation);

  const index = state.rows.findIndex((item) => item.expert_item_id === row.expert_item_id);
  els.currentItemText.textContent = `${index + 1} of ${state.rows.length}`;
}

function updateProgress() {
  const total = state.rows.length;
  const complete = state.rows.filter((row) => isComplete(row.expert_item_id)).length;
  els.progressText.textContent = `${complete} / ${total} complete`;
  els.progressBar.style.width = total ? `${(complete / total) * 100}%` : "0";
}

function moveActive(delta) {
  if (!state.filteredIds.length) return;
  saveAnnotations();
  const currentIndex = Math.max(0, state.filteredIds.indexOf(state.activeId));
  const nextIndex = Math.min(Math.max(currentIndex + delta, 0), state.filteredIds.length - 1);
  state.activeId = state.filteredIds[nextIndex];
  renderList();
  renderActive();
}

function exportRows() {
  return state.rows.map((row) => {
    const annotation = annotationFor(row.expert_item_id);
    return {
      ...row,
      expert_correctness: annotation.expert_correctness,
      expert_completeness: annotation.expert_completeness,
      expert_faithfulness: annotation.expert_faithfulness,
      expert_contractual_soundness: annotation.expert_contractual_soundness,
      expert_factuality: annotation.expert_factuality,
      expert_notes: annotation.expert_notes || "",
      flagged: annotation.flagged ? "TRUE" : "FALSE",
    };
  });
}

function buildCsvContent() {
  const fields = [
    "expert_item_id",
    "family",
    "type",
    "original_type",
    "contract",
    "section",
    "question",
    "context",
    "reference_answer",
    "candidate_answer",
    "expert_correctness",
    "expert_completeness",
    "expert_faithfulness",
    "expert_contractual_soundness",
    "expert_factuality",
    "expert_notes",
    "flagged",
  ];
  const lines = [fields.join(",")];
  for (const row of exportRows()) {
    lines.push(fields.map((field) => escapeCsv(row[field])).join(","));
  }
  return lines.join("\n");
}

function buildBackupContent() {
  return JSON.stringify(exportRows(), null, 2);
}

function buildMetadataContent(annotatorName, submittedAt) {
  const timing = currentTimingSnapshot();
  const completedItems = state.rows.filter((row) => isComplete(row.expert_item_id)).length;
  const flaggedItems = state.rows.filter((row) => isFlagged(row.expert_item_id)).length;
  return JSON.stringify(
    {
      schema_version: "annotation_metadata_v1",
      annotator_name: annotatorName,
      started_at: timing.started_at,
      submitted_at: submittedAt.toISOString(),
      duration_ms: timing.active_ms,
      duration_seconds: Math.round(timing.active_ms / 1000),
      duration_minutes: Number((timing.active_ms / 60000).toFixed(2)),
      duration_hms: formatDuration(timing.active_ms),
      total_items: state.rows.length,
      completed_items: completedItems,
      flagged_items: flaggedItems,
      platform_url: window.location.href,
      user_agent: navigator.userAgent,
    },
    null,
    2,
  );
}

function isGoogleAppsScriptEndpoint(url) {
  return SUBMIT_MODE === "google_apps_script" || /script\.google\.com|script\.googleusercontent\.com/i.test(url);
}

async function submitAnnotation() {
  saveAnnotations();
  const annotatorName = await showSubmitModal();
  if (!annotatorName) return;
  const submittedAt = new Date();
  const timestamp = timestampForFilename(submittedAt);
  const safeAnnotatorName = safeName(annotatorName);
  const baseName = `anonymous_${safeAnnotatorName}_${timestamp}`;
  const csvFilename = `${baseName}_expert_annotation.csv`;
  const metadataFilename = `${baseName}_expert_metadata.json`;
  const csvContent = buildCsvContent();
  const metadataContent = buildMetadataContent(annotatorName, submittedAt);
  const payload = {
    annotator_name: annotatorName,
    submitted_at: submittedAt.toISOString(),
    csv_content: csvContent,
    metadata_content: metadataContent,
  };

  if (SUBMIT_ENDPOINT) {
    try {
      els.submitButton.disabled = true;
      els.submitButton.textContent = "Submitting...";
      if (isGoogleAppsScriptEndpoint(SUBMIT_ENDPOINT)) {
        await fetch(SUBMIT_ENDPOINT, {
          method: "POST",
          mode: "no-cors",
          headers: { "Content-Type": "text/plain;charset=utf-8" },
          body: JSON.stringify(payload),
        });
      } else {
        const response = await fetch(SUBMIT_ENDPOINT, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
      }
      showToast("Submission uploaded");
      return;
    } catch (error) {
      download(csvFilename, csvContent, "text/csv;charset=utf-8");
      download(metadataFilename, metadataContent, "application/json;charset=utf-8");
      showToast("Upload unavailable; files downloaded");
    } finally {
      els.submitButton.disabled = false;
      els.submitButton.textContent = "Submit";
    }
  } else {
    download(csvFilename, csvContent, "text/csv;charset=utf-8");
    download(metadataFilename, metadataContent, "application/json;charset=utf-8");
    showToast("Files downloaded");
  }
}

function parseCsv(text) {
  const rows = [];
  let row = [];
  let current = "";
  let quoted = false;

  for (let i = 0; i < text.length; i += 1) {
    const char = text[i];
    const next = text[i + 1];

    if (char === '"' && quoted && next === '"') {
      current += '"';
      i += 1;
    } else if (char === '"') {
      quoted = !quoted;
    } else if (char === "," && !quoted) {
      row.push(current);
      current = "";
    } else if ((char === "\n" || char === "\r") && !quoted) {
      if (char === "\r" && next === "\n") i += 1;
      row.push(current);
      current = "";
      if (row.some((cell) => cell !== "")) rows.push(row);
      row = [];
    } else {
      current += char;
    }
  }

  if (current || row.length) {
    row.push(current);
    rows.push(row);
  }

  const headers = (rows.shift() || []).map((header, index) =>
    index === 0 ? header.replace(/^\uFEFF/, "") : header,
  );
  return rows.map((values) =>
    Object.fromEntries(headers.map((header, index) => [header, values[index] || ""])),
  );
}

function importProgress(rows) {
  let imported = 0;
  for (const row of rows) {
    const id = row.expert_item_id;
    if (!id || !rowById(id)) continue;
    const annotation = annotationFor(id);
    for (const dimension of dimensions) {
      const value = row[dimension.key];
      if (value !== undefined && value !== "") annotation[dimension.key] = Number(value);
    }
    if (row.expert_notes !== undefined) annotation.expert_notes = row.expert_notes;
    if (row.flagged !== undefined) annotation.flagged = String(row.flagged).toLowerCase() === "true";
    imported += 1;
  }
  saveAnnotations();
  applyFilters();
  showToast(`Imported ${imported} items`);
}

function bindEvents() {
  for (const input of [els.searchInput, els.familyFilter, els.typeFilter, els.statusFilter]) {
    input.addEventListener("input", applyFilters);
  }

  els.clearFilters.addEventListener("click", () => {
    els.searchInput.value = "";
    els.familyFilter.value = "";
    els.typeFilter.value = "";
    els.statusFilter.value = "";
    applyFilters();
  });

  els.notesInput.addEventListener("input", () => {
    if (!state.activeId) return;
    annotationFor(state.activeId).expert_notes = els.notesInput.value;
    saveAnnotations();
  });

  els.flagCheckbox.addEventListener("change", () => {
    if (!state.activeId) return;
    annotationFor(state.activeId).flagged = els.flagCheckbox.checked;
    saveAnnotations();
    renderList();
    updateProgress();
  });

  els.prevButton.addEventListener("click", () => moveActive(-1));
  els.nextButton.addEventListener("click", () => moveActive(1));
  els.submitButton.addEventListener("click", submitAnnotation);
  els.downloadBackupButton.addEventListener("click", () => {
    download("expert_annotation_backup.json", buildBackupContent(), "application/json;charset=utf-8");
  });

  els.resetItemButton.addEventListener("click", () => {
    if (!state.activeId) return;
    delete state.annotations[state.activeId];
    saveAnnotations();
    renderActive();
    renderList();
    updateProgress();
    showToast("Item reset");
  });

  els.importFileInput.addEventListener("change", async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    const rows = file.name.endsWith(".json") ? JSON.parse(text) : parseCsv(text);
    importProgress(rows);
    event.target.value = "";
  });

  els.themeToggle.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem(THEME_KEY, next);
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      pauseTiming();
    } else {
      resumeTiming();
    }
  });
  window.addEventListener("beforeunload", pauseTiming);
}

async function init() {
  const theme = localStorage.getItem(THEME_KEY);
  if (theme) document.documentElement.dataset.theme = theme;

  state.timing = loadTiming();
  resumeTiming();
  bindEvents();
  try {
    const response = await fetch(DATA_URL);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    state.rows = parseCsv(await response.text());
    state.annotations = loadAnnotations();
    state.activeId = state.rows[0]?.expert_item_id || null;
    populateFilters();
    applyFilters();
    els.dataStatus.textContent = `${state.rows.length} items loaded`;
    showToast("Dataset loaded");
  } catch (error) {
    els.dataStatus.textContent = "Dataset failed to load";
    els.questionTitle.textContent = "Could not load dataset";
    els.questionText.textContent = `Start a local server from the project root and open this page. ${error.message}`;
  }
}

init();
