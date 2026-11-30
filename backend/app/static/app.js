// Page logic: talks to the API, fills the side panels and handles the keyboard.
// The drawing itself lives in canvas.js.
import { AnnotationCanvas } from "./canvas.js";
import { LabelManager } from "./labels.js";

// The model is asked for everything above this score. Each label's own threshold
// (or the slider) then hides the weaker ones in the browser, with no new model run.
const SUGGEST_THRESHOLD = 0.01;   // some domains score right boxes this low (blood cells)

const state = {
  projects: [],
  project: null,
  images: [],
  index: -1,          // position of the open image in state.images
  dirty: false,       // unsaved changes on the open image?
  openedAt: 0,        // when the open image was shown, for timing
  mode: "manual",     // "manual" or "assisted", recorded with every event
  suggesting: false,  // true while waiting for the model
  autoLabelling: false, // true while a background auto-label job runs
  aiConfig: null,     // prompts and thresholds for the open project's classes
  models: [],         // OWLv2 plus every trained model the server has
  switchingModel: false, // true while the project changes model: no suggestions meanwhile
  modelReady: false,  // has the server finished loading the model?
  samReady: false,    // has the server loaded SAM (the smart-select model)?
};

const $ = (id) => document.getElementById(id);

// ---------- API helpers ----------

async function api(method, url, body) {
  const options = { method, headers: {} };
  if (body instanceof FormData) {
    options.body = body;
  } else if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  const response = await fetch(url, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    // FastAPI sends a sentence for our own errors and a list for invalid input.
    const detail = typeof body.detail === "string" ? body.detail
      : Array.isArray(body.detail) ? body.detail.map((d) => d.msg).join("; ") : response.statusText;
    throw new Error(detail);
  }
  return response.json();
}

// Events are fire-and-forget: a failed log must never block annotating.
function logEvent(eventType, payload = {}) {
  const image = state.images[state.index];
  api("POST", "/api/events", {
    image_id: image ? image.id : null,
    mode: state.mode,
    event_type: eventType,
    payload,
  }).catch((err) => console.warn("event not logged:", err));
}

function setStatus(message, isError = false) {
  $("status").textContent = message;
  $("status").classList.toggle("error", isError);
}

function colorFor(className) {
  const label = state.project?.labels.find((l) => l.name === className);
  return label ? label.color : "#888888";
}

// ---------- canvas ----------

const canvas = new AnnotationCanvas($("canvas"), {
  colorFor,
  onChange(kind, details = {}) {
    state.dirty = true;
    logEvent(kind, { box_count: canvas.boxes.length, ...details });
    if (kind === "sam_accepted") setStatus(`Kept the SAM outline as "${details.class_name}". Click the next object.`);
    renderBoxList();
    renderProposalList();
  },
  onTick(kind, details) {
    logEvent(kind, details);   // ticking is work too: the effort study counts it
  },
  onSegment: samSegment,
  onDraw: placeSamPicker,
  onSamState(sam) {
    renderSamPicker(sam);
    if (sam.busy) setStatus(state.samReady ? "SAM is outlining (without a GPU, the first click on an image can take up to a minute)..." : "Loading SAM (first time takes about 20 s, longer without a GPU)...");
    else if (sam.error) setStatus(`SAM: ${sam.error}`, true);
    else if (sam.result) setStatus(`SAM outline ready (quality ${Math.round(sam.result.score * 100)}%). ` +
                                   "Pick its label above the outline (or 1-9). Click to add, Shift+click to remove, Esc to cancel.");
  },
  onSelect(index) {
    renderBoxList();
    renderProposalList();
    const item = index >= 0 ? canvas.boxes[index] : canvas.proposals[canvas.selectedProposal];
    if (item) highlightClass(item.class_name);
  },
});

// ---------- projects ----------

async function loadProjects(selectId) {
  state.projects = await api("GET", "/api/projects");
  const select = $("project-select");
  select.innerHTML = "";
  for (const p of state.projects) {
    select.add(new Option(p.name, p.id));
  }
  if (state.projects.length === 0) {
    setStatus("Create a project to begin.");
    return;
  }
  select.value = selectId ?? state.projects[0].id;
  await openProject(Number(select.value));
}

async function openProject(projectId) {
  if (state.dirty) await save("in_progress");   // never lose work when switching projects
  state.project = state.projects.find((p) => p.id === projectId);
  state.index = -1;
  state.dirty = false;
  canvas.clear();   // until an image of this project opens, show nothing from the last one
  renderBoxList();
  renderProposalList();
  renderClasses();
  loadAiConfig();
  setCurrentClass(state.project.classes[0]);
  await loadImages();
  if (state.project.labels.length === 0) setStatus("Add labels with Labels > Manage to start.");
  else if (state.images.length > 0) await openImage(firstUnfinished());
  else setStatus("Upload images to start labelling.");
}

async function createProject() {
  const name = prompt("Project name:");
  if (!name) return;
  // Labels are optional here: they can be added, renamed and removed any time.
  const labelText = prompt("First labels, separated by commas (optional, you can change them later):", "");
  if (labelText === null) return;
  const classes = labelText.split(",").map((c) => c.trim()).filter(Boolean);
  try {
    const project = await api("POST", "/api/projects", { name, classes });
    await loadProjects(project.id);
    if (classes.length === 0) labelManager.open(project.id);
  } catch (err) {
    setStatus(`Could not create project: ${err.message}`, true);
  }
}

// A COCO zip becomes a new project with its labels, images and boxes.
async function importDataset(file) {
  if (!file) return;
  if (state.dirty) await save("in_progress");
  const form = new FormData();
  form.append("file", file);
  setStatus(`Importing ${file.name}...`);
  try {
    const result = await api("POST", "/api/projects/import", form);
    await loadProjects(result.project.id);
    const skipped = result.skipped.length ? ` Skipped ${result.skipped.length}: ${result.skipped[0].reason}.` : "";
    setStatus(`Imported ${result.images} image(s) with ${result.boxes} box(es) into "${result.project.name}".${skipped}`);
    logEvent("dataset_imported", { images: result.images, boxes: result.boxes });
  } catch (err) {
    setStatus(`Import failed: ${err.message}`, true);
  }
}

// After labels changed: reload the project, keep the open image, and show its
// boxes again (a renamed label renames its boxes on the server).
async function refreshProject() {
  if (state.dirty) await save("in_progress");
  state.projects = await api("GET", "/api/projects");
  state.project = state.projects.find((p) => p.id === state.project.id);
  $("project-select").selectedOptions[0].text = state.project.name;
  renderClasses();
  await loadAiConfig();
  if (!state.project.classes.includes(canvas.currentClass)) setCurrentClass(state.project.classes[0]);
  else highlightClass(canvas.currentClass);
  if (state.index >= 0) await openImage(state.index);
  else if (state.images.length > 0) await openImage(firstUnfinished());
}

const labelManager = new LabelManager($("label-dialog"), { api, onChanged: refreshProject });

async function manageLabels() {
  if (!state.project) return;
  if (state.dirty) await save("in_progress");   // a rename must not meet unsaved boxes
  labelManager.open(state.project.id);
}

// ---------- images ----------

async function loadImages() {
  state.images = await api("GET", `/api/projects/${state.project.id}/images`);
  renderImageList();
}

function firstUnfinished() {
  const i = state.images.findIndex((img) => img.status !== "done");
  return i >= 0 ? i : 0;
}

async function uploadImages(fileList) {
  if (!state.project || fileList.length === 0) return;
  const form = new FormData();
  for (const file of fileList) form.append("files", file);
  setStatus(`Uploading ${fileList.length} file(s)...`);
  try {
    const result = await api("POST", `/api/projects/${state.project.id}/images`, form);
    const skipped = result.skipped.map((s) => `${s.file_name} (${s.reason})`).join(", ");
    // Tell the user when a file was changed to make it viewable, e.g. a 16-bit TIFF.
    const converted = result.uploaded.filter((u) => u.notes.length)
      .map((u) => `${u.original_name} → ${u.file_name} (${u.notes.join(", ")})`).join("; ");
    setStatus(`Uploaded ${result.uploaded.length}.` + (converted ? ` Converted: ${converted}.` : "") +
              (skipped ? ` Skipped: ${skipped}` : ""), result.skipped.length > 0 && result.uploaded.length === 0);
    if (result.uploaded.length) logEvent("images_uploaded", { count: result.uploaded.length, converted: converted ? 1 : 0 });
    await loadImages();
    if (state.index < 0 && state.images.length > 0) await openImage(0);
  } catch (err) {
    setStatus(`Upload failed: ${err.message}`, true);
  }
}

function loadImageElement(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("image failed to load"));
    img.src = url;
  });
}

async function openImage(index) {
  if (index < 0 || index >= state.images.length) return;
  if (state.dirty) await save("in_progress");   // never lose work when switching images

  const image = state.images[index];
  try {
    const [element, boxes, proposals] = await Promise.all([
      loadImageElement(`/api/images/${image.id}/file`),
      api("GET", `/api/images/${image.id}/annotations`),
      api("GET", `/api/images/${image.id}/proposals`),
    ]);
    // Suggestions from an earlier visit that were never saved are still waiting.
    const pending = proposals.filter((p) => p.decision === "pending").sort((a, b) => b.score - a.score);
    state.index = index;
    state.dirty = false;
    state.openedAt = performance.now();
    canvas.setImage(element, boxes, pending);
    renderImageList();
    renderBoxList();
    renderProposalList();
    setStatus(`${image.file_name} (${index + 1} of ${state.images.length})`);
    logEvent("image_opened");
    if (canvas.tool === "sam") prepareSam();
    // In assisted mode an empty image gets suggestions right away
    // (unless auto-label already ran on it and found nothing).
    if (state.mode === "assisted" && boxes.length === 0 && pending.length === 0 && image.status === "new") suggest();
  } catch (err) {
    setStatus(`Could not open image: ${err.message}`, true);
  }
}

// ---------- AI suggestions ----------

async function suggest() {
  const image = state.images[state.index];
  // Not while the model changes: the page reloads the image then and would drop the answer.
  if (!image || state.suggesting || state.switchingModel || state.mode !== "assisted") return;
  // Save first: accepted boxes must point to proposals the server has stored as
  // decided, because asking again replaces every proposal still pending.
  if (state.dirty && !(await save("in_progress"))) return;

  state.suggesting = true;
  updateAiControls();
  setStatus(state.modelReady ? "Asking the model..." : "Loading the model (first time takes about 25 s)...");
  try {
    const result = await api("POST", `/api/images/${image.id}/proposals`, { threshold: SUGGEST_THRESHOLD });
    if (state.images[state.index]?.id !== image.id) return;   // user moved on meanwhile
    canvas.setProposals(result.proposals);
    renderProposalList();
    const shown = canvas.visibleProposals().length;
    setStatus(`Model suggested ${result.proposals.length} box(es), ${shown} shown, in ${result.seconds} s.`);
    logEvent("ai_suggested", {
      model: result.model, seconds: result.seconds, count: result.proposals.length,
      shown, min_score: canvas.minScore,
    });
  } catch (err) {
    setStatus(`AI suggest failed: ${err.message}`, true);
  } finally {
    state.suggesting = false;
    updateAiControls();
    refreshModelStatus();
  }
}

// ---------- smart select: SAM outlines what you click ----------

async function samSegment(prompt) {
  const image = state.images[state.index];
  if (!image) throw new Error("no image open");
  const started = performance.now();
  try {
    const result = await api("POST", `/api/images/${image.id}/segment`, prompt);
    state.samReady = true;
    logEvent("sam_segmented", {
      points: prompt.points.length, box: Boolean(prompt.box), score: result.score,
      seconds: result.seconds, round_trip: Math.round(performance.now() - started) / 1000,
    });
    refreshSamStatus();
    return result;
  } catch (err) {
    setStatus(`SAM: ${err.message}`, true);
    throw err;
  }
}

// The label picker that floats above SAM's outline: one click on a label keeps the outline
// as a box of that label. Enter keeps it with the label already chosen.
function renderSamPicker(sam) {
  const picker = $("sam-picker");
  if (!sam.result || sam.busy || !state.project) {
    picker.hidden = true;
    return;
  }
  picker.innerHTML = "";
  state.project.classes.forEach((name, i) => {
    const button = document.createElement("button");
    button.className = name === canvas.currentClass ? "active" : "";
    button.title = `Keep as "${name}"` + (i < 9 ? ` (${i + 1})` : "");
    button.innerHTML = `<span class="swatch" style="background:${colorFor(name)}"></span><span class="label"></span>` +
                       (i < 9 ? `<kbd>${i + 1}</kbd>` : "");
    button.querySelector(".label").textContent = name;
    button.onmousedown = (e) => e.stopPropagation();
    button.onclick = () => keepSamAs(name);
    picker.appendChild(button);
  });
  picker.hidden = false;
  placeSamPicker();
}

// Just above the outline's box; below it when there is no room above. Always inside the view.
function placeSamPicker() {
  const picker = $("sam-picker");
  const result = canvas.sam.result;
  if (!result || canvas.sam.busy) {
    picker.hidden = true;
    return;
  }
  if (picker.hidden) return;
  const [x, y, w, h] = result.box;
  const top = canvas.toScreen({ x, y });
  const bottom = canvas.toScreen({ x: x + w, y: y + h });
  const wrap = picker.parentElement.getBoundingClientRect();
  const left = Math.min(Math.max(top.x, 6), wrap.width - picker.offsetWidth - 6);
  let y0 = top.y - picker.offsetHeight - 8;
  if (y0 < 6) y0 = Math.min(bottom.y + 8, wrap.height - picker.offsetHeight - 6);
  picker.style.left = `${Math.max(left, 6)}px`;
  picker.style.top = `${Math.max(y0, 6)}px`;
}

function keepSamAs(name) {
  setCurrentClass(name);
  canvas.confirmSam();
}

// Let SAM read the open image in the background: on a CPU that takes up to a minute,
// and it is better spent while the user looks at the image than after the first click.
function prepareSam() {
  const image = state.images[state.index];
  if (image) api("POST", `/api/images/${image.id}/sam/prepare`).catch(() => {});
}

function setTool(tool) {
  canvas.setTool(tool);
  $("tool-box").classList.toggle("active", tool === "box");
  $("tool-sam").classList.toggle("active", tool === "sam");
  logEvent("tool_changed", { tool });
  if (tool === "sam") {
    setStatus("Smart select: click an object (Shift+click: not this part) or drag a box around it.");
    if (!state.samReady) api("POST", "/api/sam/load").then(refreshSamStatus).catch(() => {});
    prepareSam();
  }
}

// O: SAM outlines the selected box or suggestion.
async function outlineSelected() {
  if (canvas.selected < 0 && canvas.selectedProposal < 0) {
    return setStatus("Select a box or suggestion first, then press O to outline it.");
  }
  setStatus(state.samReady ? "SAM is outlining the box..." : "Loading SAM (first time takes about 20 s)...");
  await canvas.outlineSelected();
  if (!$("status").classList.contains("error")) setStatus("Outline added to the box.");
}

async function refreshSamStatus() {
  try {
    const s = await api("GET", "/api/sam/status");
    state.samReady = s.loaded;
    $("sam-status").textContent = s.loaded ? `SAM: ready on ${s.device}`
      : canvas.tool === "sam" ? "SAM: loading..." : "SAM: loads when you first use Smart select";
    if (!s.loaded && canvas.tool === "sam") setTimeout(refreshSamStatus, 2000);
  } catch {
    $("sam-status").textContent = "SAM: status unknown";
  }
}

// ---------- which model makes the suggestions ----------

async function loadModels() {
  state.models = await api("GET", "/api/models").catch(() => []);
  renderModelSelect();
}

function renderModelSelect() {
  const select = $("model-select");
  select.innerHTML = "";
  for (const m of state.models ?? []) {
    const text = m.kind === "zero-shot" ? "OWLv2 (zero-shot, any label)"
                                        : `${m.name} (trained: ${m.classes.join(", ")})`;
    select.add(new Option(text, m.name));
  }
  select.value = state.project?.model ?? "owlv2-base";
  select.disabled = !state.project || state.autoLabelling || state.suggesting || state.switchingModel;
}

async function chooseModel(name) {
  if (!state.project || state.suggesting) return;
  state.switchingModel = true;
  updateAiControls();
  try {
    if (state.dirty) await save("in_progress");
    await api("PATCH", `/api/projects/${state.project.id}`, { model: name });
    logEvent("model_changed", { model: name });
    await refreshProject();   // the thresholds belong to the model, so reload them
    setStatus(`Suggestions now come from ${name}. Press S for new ones.`);
  } catch (err) {
    setStatus(`Could not switch model: ${err.message}`, true);
  } finally {
    state.switchingModel = false;
    updateAiControls();
    renderModelSelect();
  }
}

// A trained model only knows its own labels: say which project labels it cannot suggest.
function renderModelNote() {
  const missing = state.aiConfig?.labels_without_model ?? [];
  $("model-note").textContent = missing.length ? `No suggestions for: ${missing.join(", ")} (not in this model)` : "";
}

async function refreshModelStatus() {
  if (state.aiConfig?.kind === "trained") {   // small and quick to load: no waiting needed
    state.modelReady = true;
    $("model-status").textContent = `Model: ${state.aiConfig.model}, trained on your labels`;
    return;
  }
  try {
    const s = await api("GET", "/api/models/status");
    state.modelReady = s.loaded;
    $("model-status").textContent = s.loaded
      ? `Model: ${s.name}, ready on ${s.device}`
      : `Model: ${s.name}, not loaded yet`;
  } catch {
    $("model-status").textContent = "Model: status unknown";
  }
}

// Button text that changes while the app runs, keeping the button's icon in front of it.
function setButton(id, icon, text) {
  const button = $(id);
  button.innerHTML = `<i class="ti ti-${icon}" aria-hidden="true"></i>`;
  button.append(text);
}

function updateAiControls() {
  const assisted = state.mode === "assisted";
  $("suggest").disabled = !assisted || state.suggesting || state.switchingModel;
  $("model-select").disabled = !state.project || state.autoLabelling || state.suggesting || state.switchingModel;
  setButton("suggest", state.suggesting ? "loader-2" : "wand", state.suggesting ? "Thinking..." : "AI suggest");
  $("suggest").title = assisted ? "Ask the model for boxes on this image (S)"
                                : "Switch Mode to AI-assisted to use suggestions";
  const shown = canvas.visibleProposals().length;
  const ticked = canvas.tickedVisible().length;
  $("select-all").disabled = !assisted || shown === 0;
  $("select-all").checked = shown > 0 && ticked === shown;
  $("select-all").indeterminate = ticked > 0 && ticked < shown;   // some, not all
  $("accept-selected").disabled = !assisted || ticked === 0;
  $("reject-selected").disabled = !assisted || ticked === 0;
  setButton("accept-selected", "check", ticked ? `Accept selected (${ticked})` : "Accept selected");
  setButton("reject-selected", "x", ticked ? `Reject selected (${ticked})` : "Reject selected");
  // In review, Enter accepts the ticked suggestions, so the button says how many.
  const approving = assisted && ticked > 0;
  $("save-next").textContent = approving ? `Accept ${ticked} & next` : "Save & next";
  $("save-next").title = approving
    ? "Accept the ticked suggestions, drop the unticked ones, save, and open the next image (Enter)"
    : "Save and open next image (Enter)";
  const newCount = state.images.filter((img) => img.status === "new" && img.annotation_count === 0).length;
  const unfinishedCount = state.images.filter((img) => img.status !== "done" && !img.pending_count).length;
  $("auto-label").disabled = !assisted || state.autoLabelling || newCount === 0;
  $("auto-label-all").disabled = !assisted || state.autoLabelling || unfinishedCount === 0;
  if (!state.autoLabelling) {
    setButton("auto-label", "bolt", `Auto-label new images (${newCount})`);
    setButton("auto-label-all", "stack-2", `Auto-label all unfinished (${unfinishedCount})`);
  }
}

function renderThresholdHint() {
  const parts = (state.project?.classes ?? []).map((c) => `${c} ${canvas.thresholdFor(c).toFixed(2)}`);
  $("threshold-hint").textContent = canvas.usePerClass ? parts.join(" · ") : "";
  // Hovering the thresholds shows exactly what the model is asked for each class.
  const config = state.aiConfig;
  $("threshold-hint").title = config
    ? Object.entries(config.prompts).map(([c, texts]) => `${c}: "${texts.join('", "')}"`).join("\n") +
      `\nignored look-alikes: "${config.distractors.join('", "')}"`
    : "";
}

// Prompts and thresholds depend on the project's class names, so ask the server per project.
async function loadAiConfig() {
  try {
    state.aiConfig = await api("GET", `/api/projects/${state.project.id}/ai-config`);
    canvas.classThresholds = state.aiConfig.class_thresholds;
  } catch {
    state.aiConfig = null;
    canvas.classThresholds = {};
  }
  canvas.afterVisibilityChange();
  renderThresholdHint();
  renderProposalList();
  renderModelSelect();
  renderModelNote();
  refreshModelStatus();
}

// ---------- auto-label ----------

async function startAutoLabel(scope = "new") {
  if (!state.project || state.mode !== "assisted") return;
  if (state.dirty && !(await save("in_progress"))) return;
  try {
    const job = await api("POST", `/api/projects/${state.project.id}/auto-label`, { scope });
    logEvent("auto_label_started", { images: job.total, scope });
    watchAutoLabel();
  } catch (err) {
    setStatus(`Auto-label failed: ${err.message}`, true);
  }
}

// Ask the server for progress every second until the job ends.
async function watchAutoLabel() {
  state.autoLabelling = true;
  updateAiControls();
  while (true) {
    const job = await api("GET", "/api/auto-label").catch(() => ({ running: false, error: "lost contact" }));
    if (job.total) {
      const perImage = job.done ? ` (${(job.seconds / job.done).toFixed(1)} s per image)` : "";
      setButton("auto-label", "loader-2", `Auto-labelling ${job.done} / ${job.total}...`);
      setStatus(`Auto-labelling ${job.done} of ${job.total} images${perImage}.`);
    }
    if (!job.running) {
      state.autoLabelling = false;
      await loadImages();
      const failed = job.failed ? ` ${job.failed} failed: ${job.error}` : "";
      setStatus(`Auto-label finished: ${job.done - (job.failed ?? 0)} image(s) ready for review, ` +
                `${job.proposals ?? 0} suggestions.${failed}`, Boolean(job.failed));
      // If the open image was just labelled and is untouched, show its suggestions.
      const open = state.images[state.index];
      if (open && open.status === "review" && !state.dirty && canvas.proposals.length === 0) {
        await openImage(state.index);
      }
      updateAiControls();
      return;
    }
    await new Promise((resolve) => setTimeout(resolve, 1000));
  }
}

// A dropdown with every label of the project, coloured like the label, to fix a wrong label
// in one click. Clicks on it must not also select the row it sits in.
function labelSelect(current, onPick) {
  const select = document.createElement("select");
  select.className = "relabel";
  select.title = "Change the label";
  for (const name of state.project?.classes ?? []) select.add(new Option(name, name, false, name === current));
  if (!(state.project?.classes ?? []).includes(current)) select.add(new Option(current, current, false, true));
  select.style.color = colorFor(current);
  select.onclick = (e) => e.stopPropagation();
  select.onchange = () => { onPick(select.value); select.blur(); };
  return select;
}

function renderProposalList() {
  const list = $("proposal-list");
  list.innerHTML = "";
  canvas.proposals.forEach((p, i) => {
    if (!canvas.isVisible(i)) return;
    const ticked = canvas.isTicked(p);
    const li = document.createElement("li");
    li.className = (i === canvas.selectedProposal ? "active " : "") + (ticked ? "" : "unticked");
    li.innerHTML = `<input type="checkbox" title="Tick to keep (T)" ${ticked ? "checked" : ""}>
                    <span class="swatch dashed" style="border-color:${colorFor(p.class_name)}"></span>
                    <span class="label"></span>
                    <span class="score" style="--pct:${Math.round(p.score * 100)}%">${Math.round(p.score * 100)}%</span>`;
    li.querySelector(".label").replaceWith(labelSelect(p.class_name, (name) => canvas.relabelProposal(i, name)));
    const box = li.querySelector("input");
    box.onclick = (e) => e.stopPropagation();   // ticking must not also select the row
    box.onchange = () => { canvas.toggleTick(i); box.blur(); };
    li.onclick = () => canvas.selectProposal(i);
    list.appendChild(li);
  });
  const shown = canvas.visibleProposals().length;
  const total = canvas.proposals.length;
  $("proposal-count").textContent = total ? `${canvas.tickedVisible().length} ticked, ${shown} of ${total} shown` : "";
  updateAiControls();
}

async function save(status = "done") {
  const image = state.images[state.index];
  if (!image) return false;
  // Finishing an image in assisted mode is the review decision: every suggestion
  // still shown is approved. The reviewer only has to reject or fix the wrong ones.
  // Hidden (low-confidence) suggestions are not approved; the server rejects them.
  let approved = 0;
  if (status === "done" && state.mode === "assisted") approved = canvas.acceptTicked("review_approved");
  const boxes = canvas.getBoxes().map((b) => ({
    class_name: b.class_name, x: b.x, y: b.y, w: b.w, h: b.h,
    polygon: b.polygon ?? null, origin: b.origin ?? "manual", proposal_id: b.proposal_id ?? null,
  }));
  try {
    await api("PUT", `/api/images/${image.id}/annotations`,
              { annotations: boxes, status, rejected_proposal_ids: canvas.rejectedProposalIds() });
    state.dirty = false;
    image.status = status;
    image.annotation_count = boxes.length;
    logEvent("image_saved", {
      status,
      box_count: boxes.length,
      seconds_open: Math.round(performance.now() - state.openedAt) / 1000,
    });
    renderImageList();
    setStatus(`Saved ${boxes.length} box(es) on ${image.file_name}` +
              (approved ? `, ${approved} suggestion(s) approved.` : "."));
    return true;
  } catch (err) {
    setStatus(`Save failed: ${err.message}`, true);
    return false;
  }
}

// ---------- export ----------

async function exportProject() {
  if (!state.project) return;
  const format = $("export-format").value;
  const fileName = `${state.project.name.replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "") || "project"}_${format}.zip`;

  // Chrome and Edge can show a real "Save as" dialog. It must open straight away,
  // while the click still counts as the user's action, so it comes before any waiting.
  let fileHandle = null;
  if (window.showSaveFilePicker) {
    try {
      fileHandle = await window.showSaveFilePicker({
        suggestedName: fileName,
        types: [{ description: "Zip archive", accept: { "application/zip": [".zip"] } }],
      });
    } catch (err) {
      if (err.name === "AbortError") return setStatus("Export cancelled.");
      fileHandle = null;   // dialog not allowed here: fall back to a normal download
    }
  }

  if (state.dirty && !(await save("in_progress"))) return;   // export what is on screen
  setStatus(`Preparing ${format.toUpperCase()} export...`);
  try {
    const response = await fetch(`/api/projects/${state.project.id}/export?format=${format}`);
    if (!response.ok) {
      const detail = await response.json().catch(() => ({}));
      throw new Error(detail.detail ?? response.statusText);
    }
    const blob = await response.blob();
    if (fileHandle) {
      const writable = await fileHandle.createWritable();
      await writable.write(blob);
      await writable.close();
    } else {
      downloadBlob(blob, fileName);
    }
    const done = state.images.filter((img) => img.status === "done").length;
    const where = fileHandle ? `saved as ${fileHandle.name}` : `downloaded as ${fileName} (see your Downloads folder)`;
    setStatus(`Exported ${done} finished image(s), ${where}.`);
    logEvent("exported", { format, images: done });
  } catch (err) {
    setStatus(`Export failed: ${err.message}`, true);
  }
}

// Fallback for browsers without a "Save as" dialog: a temporary link with the
// download attribute. Some browsers ignore clicks on links that are not on the page,
// so it is added to the page, clicked, and removed again.
function downloadBlob(blob, fileName) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = fileName;
  link.style.display = "none";
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 60000);   // free the memory once the download started
}

async function saveAndNext() {
  if (await save("done")) await openImage(Math.min(state.index + 1, state.images.length - 1));
}

// ---------- side panels ----------

function renderImageList() {
  const list = $("image-list");
  list.innerHTML = "";
  state.images.forEach((img, i) => {
    const li = document.createElement("li");
    li.className = i === state.index ? "active" : "";
    const statusText = { new: "New", review: "To review", in_progress: "In progress", done: "Done" }[img.status] ?? img.status;
    li.innerHTML = `<img class="thumb" loading="lazy" alt="" src="/api/images/${img.id}/file">
                    <span class="meta"><span class="name"></span>
                      <span class="pill ${img.status}">${statusText}</span></span>
                    <span class="count" title="Boxes">${img.annotation_count}</span>`;
    li.querySelector(".name").textContent = img.file_name;   // textContent: file names are never treated as HTML
    li.onclick = () => openImage(i);
    list.appendChild(li);
  });
  const done = state.images.filter((img) => img.status === "done").length;
  const review = state.images.filter((img) => img.status === "review").length;
  $("progress").textContent = `${done} / ${state.images.length} done` + (review ? `, ${review} to review` : "");
  $("progress-bar").style.width = state.images.length ? `${(100 * done) / state.images.length}%` : "0%";
  updateAiControls();
}

function renderClasses() {
  const container = $("class-list");
  container.innerHTML = "";
  state.project.classes.forEach((name, i) => {
    const button = document.createElement("button");
    button.dataset.className = name;
    button.innerHTML = `<span class="swatch" style="background:${colorFor(name)}"></span>
                        <span class="label"></span><kbd>${i < 9 ? i + 1 : ""}</kbd>`;
    button.querySelector(".label").textContent = name;
    button.onclick = () => chooseClass(name);
    container.appendChild(button);
  });
}

function chooseClass(name) {
  setCurrentClass(name);
  canvas.setClassOfSelected(name);   // also relabels the selected box, if any
}

function setCurrentClass(name) {
  canvas.currentClass = name;
  highlightClass(name);
}

function highlightClass(name) {
  for (const button of $("class-list").children) {
    button.classList.toggle("active", button.dataset.className === name);
  }
}

function originBadge(box) {
  const [cls, text, title] = { model: ["ai", "AI", "Suggested by the detector"],
                               sam: ["sam", "SAM", "Outlined by SAM"] }[box.origin] ?? ["hand", "hand", "Drawn by hand"];
  const outline = box.polygon && box.origin !== "sam"
    ? '<span class="origin sam" title="Has an outline from SAM"><i class="ti ti-shape" aria-hidden="true"></i></span>' : "";
  return `<span class="origin ${cls}" title="${title}">${text}</span>${outline}`;
}

function renderBoxList() {
  const list = $("box-list");
  list.innerHTML = "";
  canvas.boxes.forEach((box, i) => {
    const li = document.createElement("li");
    li.className = i === canvas.selected ? "active" : "";
    li.innerHTML = `<span class="swatch" style="background:${colorFor(box.class_name)}"></span>
                    <span class="label"></span>
                    ${originBadge(box)}
                    <span class="size">${Math.round(box.w)}×${Math.round(box.h)}</span>`;
    li.querySelector(".label").replaceWith(labelSelect(box.class_name, (name) => canvas.relabelBox(i, name)));
    li.onclick = () => canvas.select(i);
    list.appendChild(li);
  });
  $("box-count").textContent = canvas.boxes.length;
}

// ---------- keyboard ----------

document.addEventListener("keydown", (e) => {
  if (e.target.matches("input, select, textarea") || $("label-dialog").open) return;
  const ctrl = e.ctrlKey || e.metaKey;

  if (ctrl && e.key.toLowerCase() === "s") { e.preventDefault(); save("done"); }
  else if (ctrl && e.key.toLowerCase() === "z") { e.preventDefault(); canvas.undo(); }
  else if (ctrl) return;   // leave other Ctrl shortcuts (copy, select all) to the browser
  else if (e.key === "Backspace" && canvas.hasSamPreview()) { e.preventDefault(); canvas.undoSamPoint(); }
  else if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); canvas.deleteSelected(); }
  else if (e.key === "Tab") { e.preventDefault(); canvas.cycleProposal(e.shiftKey ? -1 : 1); }
  else if (e.key.toLowerCase() === "a" && e.shiftKey) { if (state.mode === "assisted") canvas.acceptAllVisible(); }
  else if (e.key.toLowerCase() === "a") canvas.acceptProposal();
  else if (e.key.toLowerCase() === "x") canvas.rejectProposal();
  else if (e.key.toLowerCase() === "t") canvas.toggleTick();
  else if (e.key.toLowerCase() === "s") suggest();
  else if (e.key === "Enter" && canvas.hasSamPreview()) { e.preventDefault(); canvas.confirmSam(); }
  else if (e.key === "Enter") { e.preventDefault(); saveAndNext(); }
  else if (e.key === "ArrowRight") openImage(state.index + 1);
  else if (e.key === "ArrowLeft") openImage(state.index - 1);
  else if (e.key === "Escape" && canvas.hasSamPreview()) canvas.cancelSam();
  else if (e.key === "Escape") canvas.select(-1);
  else if (e.key.toLowerCase() === "m") setTool(canvas.tool === "sam" ? "box" : "sam");
  else if (e.key.toLowerCase() === "b") setTool("box");
  else if (e.key.toLowerCase() === "o") outlineSelected();
  else if (e.key.toLowerCase() === "f") canvas.fitToView();
  else if (e.key === " ") { e.preventDefault(); canvas.panKeyDown = true; }
  else if (/^[1-9]$/.test(e.key) && state.project) {
    const name = state.project.classes[Number(e.key) - 1];
    if (name && canvas.sam.result && !canvas.sam.busy) keepSamAs(name);
    else if (name) chooseClass(name);
  }
});

document.addEventListener("keyup", (e) => {
  if (e.key === " ") canvas.panKeyDown = false;
});

// Warn before closing the tab with unsaved work.
window.addEventListener("beforeunload", (e) => {
  if (state.dirty) e.preventDefault();
});

// ---------- buttons ----------

$("project-select").onchange = (e) => openProject(Number(e.target.value));
$("new-project").onclick = createProject;
$("manage-labels").onclick = manageLabels;
$("upload-input").onchange = (e) => { uploadImages(e.target.files); e.target.value = ""; };
$("import-input").onchange = (e) => { importDataset(e.target.files[0]); e.target.value = ""; };

// Drag image files from the desktop anywhere onto the page to upload them.
document.addEventListener("dragover", (e) => {
  if (!e.dataTransfer.types.includes("Files")) return;
  e.preventDefault();
  document.body.classList.add("dropping");
});
document.addEventListener("dragleave", (e) => {
  if (e.relatedTarget === null) document.body.classList.remove("dropping");
});
document.addEventListener("drop", (e) => {
  if (!e.dataTransfer.types.includes("Files")) return;
  e.preventDefault();
  document.body.classList.remove("dropping");
  if (!state.project) return setStatus("Create a project first, then drop images.", true);
  uploadImages(e.dataTransfer.files);
});
$("mode-select").onchange = (e) => {
  state.mode = e.target.value;
  e.target.blur();   // give the keyboard back to the shortcuts
  updateAiControls();
};
$("suggest").onclick = suggest;
$("auto-label").onclick = () => startAutoLabel("new");
$("auto-label-all").onclick = () => startAutoLabel("unfinished");
$("model-select").onchange = (e) => { chooseModel(e.target.value); e.target.blur(); };
$("per-class").onchange = (e) => {
  canvas.setUsePerClass(e.target.checked);
  $("min-score").disabled = e.target.checked;
  renderThresholdHint();
  renderProposalList();
  logEvent("threshold_mode_changed", { per_class: e.target.checked });
  e.target.blur();
};
$("export").onclick = exportProject;
$("export-format").onchange = (e) => e.target.blur();
$("select-all").onchange = (e) => { canvas.setAllTicked(e.target.checked); e.target.blur(); };
$("accept-selected").onclick = () => canvas.acceptTicked();
$("reject-selected").onclick = () => canvas.rejectTicked();
$("min-score").oninput = (e) => {
  const value = Number(e.target.value);
  $("min-score-value").textContent = value.toFixed(2);
  canvas.setMinScore(value);
  renderProposalList();
};
$("min-score").onchange = (e) => {
  logEvent("min_score_changed", { min_score: Number(e.target.value) });
  e.target.blur();
};
$("save").onclick = () => save("done");
$("save-next").onclick = saveAndNext;
$("prev").onclick = () => openImage(state.index - 1);
$("next").onclick = () => openImage(state.index + 1);
$("fit").onclick = () => canvas.fitToView();
$("delete").onclick = () => canvas.deleteSelected();
$("undo").onclick = () => canvas.undo();
$("tool-box").onclick = () => setTool("box");
$("tool-sam").onclick = () => setTool("sam");
$("outline").onclick = outlineSelected;

updateAiControls();
refreshModelStatus();
refreshSamStatus();
loadModels();
// A job may still be running from before a page reload: keep showing its progress.
api("GET", "/api/auto-label").then((job) => { if (job.running) watchAutoLabel(); }).catch(() => {});
// While the model loads in the background (PRELOAD_MODELS=1), keep the status fresh.
const statusTimer = setInterval(() => (state.modelReady ? clearInterval(statusTimer) : refreshModelStatus()), 3000);

loadProjects().catch((err) => setStatus(`Could not reach the server: ${err.message}`, true));
