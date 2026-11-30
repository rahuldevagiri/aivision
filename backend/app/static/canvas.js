// Annotation canvas: shows one image with its boxes and lets the user draw, select,
// move and resize boxes with the mouse. It also shows AI proposals as dashed boxes
// that the user accepts (they become normal boxes) or rejects.
//
// Two tools: "box" draws boxes by hand; "sam" (smart select) sends clicks or a dragged
// box to SAM, shows the outline it found as a preview, and Enter turns it into a box
// with that outline (polygon).
//
// Two coordinate systems exist:
//   image pixels  - where boxes are stored. They never change when you zoom.
//   screen pixels - where the mouse is. They change with every zoom and pan.
// The "view" converts between them: screen = image * scale + offset.

const HANDLE_SIZE = 8;     // corner handle size, in screen pixels
const MIN_BOX_SIZE = 3;    // smaller boxes are treated as accidental clicks, in image pixels
const MAX_HISTORY = 100;   // undo steps kept
const DRAG_THRESHOLD = 4;  // mouse must move this far (screen px) before a click becomes a drag

export class AnnotationCanvas {
  constructor(canvas, { colorFor, onChange, onSelect, onTick, onSegment, onSamState, onDraw }) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.colorFor = colorFor;   // class name -> colour
    this.onChange = onChange;   // called after every edit, with the kind of edit and details
    this.onSelect = onSelect;   // called when the selected box or proposal changes
    this.onTick = onTick;       // called when the user ticks or unticks suggestions (counted as work)
    this.onSegment = onSegment; // ({points, box}) -> Promise of {polygon, box, score}: asks SAM
    this.onSamState = onSamState;   // called when the SAM preview starts, changes or ends
    this.onDraw = onDraw;       // called after every redraw (zoom, pan...), to move things laid over the canvas

    this.image = null;
    this.boxes = [];
    this.selected = -1;
    this.proposals = [];        // AI suggestions not yet accepted, highest score first
    this.selectedProposal = -1;
    this.minScore = 0.2;        // proposals below this score are hidden...
    this.classThresholds = {};  // ...or, when usePerClass is on, below their class's threshold
    this.usePerClass = true;
    this.knownProposalIds = new Set();   // every proposal shown on this image, decided or not
    this.tickedIds = new Set();          // proposals ticked in the list: "keep these"
    this.currentClass = null;
    this.view = { scale: 1, x: 0, y: 0 };
    this.action = null;         // what the mouse is doing right now
    this.history = [];
    this.panKeyDown = false;    // true while the space bar is held
    this.autoFit = true;        // fit the image to the window whenever the window resizes
    this.tool = "box";          // "box" or "sam"
    this.sam = emptySam();      // clicks, box and outline of the smart-select preview
    this.imageVersion = 0;      // changes with every image, so late SAM answers can be dropped

    this.bindMouse();
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
  }

  // ---------- public methods ----------

  setImage(image, boxes, proposals = []) {
    this.image = image;
    this.imageVersion += 1;
    this.resetSam();
    this.boxes = boxes.map((b) => ({ ...b }));
    this.proposals = proposals.map((p) => ({ ...p }));
    this.knownProposalIds = new Set(proposals.map((p) => p.id));
    this.tickedIds = new Set(proposals.map((p) => p.id));   // all ticked to start with
    this.selectedProposal = -1;
    this.history = [];
    this.select(-1);
    this.resize();
    this.fitToView();
  }

  // No image: for a project that has none yet.
  clear() {
    this.image = null;
    this.imageVersion += 1;
    this.resetSam();
    this.boxes = [];
    this.proposals = [];
    this.knownProposalIds = new Set();
    this.history = [];
    this.select(-1);
  }

  getBoxes() {
    return this.boxes.map((b) => ({ ...b }));
  }

  fitToView() {
    this.autoFit = true;   // keep refitting on window resize until the user zooms or pans
    if (!this.image) return;
    const { width, height } = this.canvas.getBoundingClientRect();
    if (width === 0 || height === 0) return;   // not laid out yet; resize() will call us again
    const scale = 0.95 * Math.min(width / this.image.width, height / this.image.height);
    this.view = {
      scale,
      x: (width - this.image.width * scale) / 2,
      y: (height - this.image.height * scale) / 2,
    };
    this.draw();
  }

  select(index) {
    this.selected = index;
    if (index >= 0) this.selectedProposal = -1;   // only one thing is selected at a time
    this.onSelect(index);
    this.draw();
  }

  deleteSelected() {
    if (this.selectedProposal >= 0) return this.rejectProposal();
    if (this.selected < 0) return;
    this.saveHistory();
    this.boxes.splice(this.selected, 1);
    this.select(-1);
    this.onChange("box_deleted");
  }

  // Change the label of any suggestion or box straight from the side lists, without
  // selecting it first. A relabelled suggestion counts as "edited" when accepted.
  relabelProposal(index, className) {
    const p = this.proposals[index];
    if (!p || p.class_name === className) return;
    this.saveHistory();
    p.class_name = className;
    this.draw();
    this.onChange("proposal_relabelled", { proposal_id: p.id, to: className });
  }

  relabelBox(index, className) {
    const box = this.boxes[index];
    if (!box || box.class_name === className) return;
    this.saveHistory();
    box.class_name = className;
    this.draw();
    this.onChange("box_relabelled", { to: className });
  }

  setClassOfSelected(className) {
    const p = this.proposals[this.selectedProposal];
    if (p) {
      // Fix the class before accepting. The server will count it as "edited".
      if (p.class_name === className) return;
      this.saveHistory();
      p.class_name = className;
      this.draw();
      this.onChange("proposal_relabelled", { proposal_id: p.id });
      return;
    }
    if (this.selected < 0 || this.boxes[this.selected].class_name === className) return;
    this.saveHistory();
    this.boxes[this.selected].class_name = className;
    this.draw();
    this.onChange("box_relabelled");
  }

  // ---------- smart select (SAM) ----------

  setTool(tool) {
    this.tool = tool;
    if (tool !== "sam") this.resetSam();
    this.draw();
  }

  hasSamPreview() {
    return this.sam.points.length > 0 || this.sam.box !== null;
  }

  resetSam() {
    const had = this.hasSamPreview();
    this.sam = emptySam();
    if (had) this.onSamState?.(this.sam);
  }

  cancelSam() {
    this.resetSam();
    this.draw();
  }

  // Backspace: take back the last click (or the dragged box when no clicks are left).
  undoSamPoint() {
    if (this.sam.points.length) this.sam.points.pop();
    else this.sam.box = null;
    if (this.hasSamPreview()) this.runSam();
    else this.cancelSam();
  }

  // Ask SAM for the outline of what the current clicks and box show. Only the newest
  // answer counts: a click made while SAM was still busy replaces the older question.
  async runSam() {
    const request = ++this.sam.request;
    const version = this.imageVersion;
    this.sam.busy = true;
    this.onSamState?.(this.sam);
    this.draw();
    try {
      const result = await this.onSegment({
        points: this.sam.points.map((p) => [p.x, p.y, p.label]),
        box: this.sam.box && [this.sam.box.x, this.sam.box.y, this.sam.box.w, this.sam.box.h],
      });
      if (version !== this.imageVersion || request !== this.sam.request) return;
      this.sam.result = result;
      this.sam.error = null;
    } catch (err) {
      if (version !== this.imageVersion || request !== this.sam.request) return;
      this.sam.result = null;
      this.sam.error = err.message;
    }
    this.sam.busy = false;
    this.onSamState?.(this.sam);
    this.draw();
  }

  // Enter: the previewed outline becomes a box of the current label. False if there is none.
  confirmSam() {
    const r = this.sam.result;
    if (!r || this.sam.busy || !this.currentClass) return false;
    const [x, y, w, h] = r.box;
    this.saveHistory();
    this.boxes.push({ class_name: this.currentClass, x, y, w, h, polygon: r.polygon, origin: "sam" });
    const score = r.score;
    this.resetSam();
    this.select(-1);
    this.onChange("sam_accepted", { class_name: this.currentClass, score, points: r.polygon.length });
    return true;
  }

  // O: let SAM outline the object inside the selected box (or suggestion, which is accepted
  // first). The box keeps its size and place; it only gains an outline.
  async outlineSelected() {
    if (this.selectedProposal >= 0) {
      const index = this.selectedProposal;
      this.acceptProposal(index);
      this.select(this.boxes.length - 1);   // the box just made from it
    }
    const box = this.boxes[this.selected];
    if (!box || !this.onSegment) return;
    const version = this.imageVersion;
    let result;
    try {
      result = await this.onSegment({ points: [], box: [box.x, box.y, box.w, box.h] });
    } catch {
      return;   // the page has already said why
    }
    if (version !== this.imageVersion || !this.boxes.includes(box)) return;
    this.saveHistory();
    // SAM may spill a pixel or two over the box: keep the outline inside it.
    box.polygon = result.polygon.map(([px, py]) => [
      Math.min(Math.max(px, box.x), box.x + box.w),
      Math.min(Math.max(py, box.y), box.y + box.h),
    ]);
    this.draw();
    this.onChange("sam_outlined", { score: result.score, points: box.polygon.length });
  }

  undo() {
    if (this.history.length === 0) return;
    ({ boxes: this.boxes, proposals: this.proposals } = JSON.parse(this.history.pop()));
    this.selectedProposal = -1;
    this.select(-1);
    this.onChange("undo");
  }

  // ---------- AI proposals ----------

  setProposals(proposals) {
    this.proposals = proposals.map((p) => ({ ...p }));
    this.knownProposalIds = new Set(proposals.map((p) => p.id));
    this.tickedIds = new Set(proposals.map((p) => p.id));
    // Old undo steps may point to proposals the server has just replaced, so start fresh.
    this.history = [];
    this.selectProposal(this.nextVisibleProposal(0));
  }

  thresholdFor(className) {
    return this.usePerClass ? (this.classThresholds[className] ?? 0.2) : this.minScore;
  }

  isVisible(index) {
    const p = this.proposals[index];
    return p.score >= this.thresholdFor(p.class_name);
  }

  // Proposals the user removed with X, Del or by deleting the accepted box:
  // known on this image, but neither pending any more nor used by a box.
  rejectedProposalIds() {
    const pending = new Set(this.proposals.map((p) => p.id));
    const used = new Set(this.boxes.map((b) => b.proposal_id).filter((id) => id != null));
    return [...this.knownProposalIds].filter((id) => !pending.has(id) && !used.has(id));
  }

  visibleProposals() {
    return this.proposals.filter((p, i) => this.isVisible(i));
  }

  setMinScore(value) {
    this.minScore = value;
    this.afterVisibilityChange();
  }

  setUsePerClass(on) {
    this.usePerClass = on;
    this.afterVisibilityChange();
  }

  afterVisibilityChange() {
    if (this.selectedProposal >= 0 && !this.isVisible(this.selectedProposal)) this.selectProposal(-1);
    else this.draw();
  }

  selectProposal(index) {
    this.selectedProposal = index;
    this.selected = -1;
    this.onSelect(-1);
    this.draw();
  }

  // First visible proposal at or after `from` (or before it, if step is -1),
  // wrapping around the list. -1 if none is visible.
  nextVisibleProposal(from, step = 1) {
    const n = this.proposals.length;
    for (let k = 0; k < n; k++) {
      const i = (((from + k * step) % n) + n) % n;
      if (this.isVisible(i)) return i;
    }
    return -1;
  }

  cycleProposal(step) {
    if (this.proposals.length === 0) return;
    const start = this.selectedProposal < 0 ? (step > 0 ? 0 : -1) : this.selectedProposal + step;
    this.selectProposal(this.nextVisibleProposal(start, step));
  }

  // An accepted proposal becomes a normal box that remembers where it came from.
  // If the user later moves or relabels the box, the server counts it as "edited".
  acceptProposal(index = this.selectedProposal) {
    if (index < 0) return;
    this.saveHistory();
    const [p] = this.proposals.splice(index, 1);
    this.boxes.push(proposalToBox(p));
    this.selectProposal(this.nextVisibleProposal(index));   // ready for the next A or X
    this.onChange("proposal_accepted", { proposal_id: p.id, class_name: p.class_name, score: p.score });
  }

  rejectProposal(index = this.selectedProposal) {
    if (index < 0) return;
    this.saveHistory();
    const [p] = this.proposals.splice(index, 1);
    this.selectProposal(this.nextVisibleProposal(index));
    this.onChange("proposal_rejected", { proposal_id: p.id, class_name: p.class_name, score: p.score });
  }

  // ---------- ticking: choose several proposals, then accept or reject them together ----------

  isTicked(p) {
    return this.tickedIds.has(p.id);
  }

  tickedVisible() {
    return this.visibleProposals().filter((p) => this.isTicked(p));
  }

  toggleTick(index = this.selectedProposal) {
    const p = this.proposals[index];
    if (!p) return;
    if (this.tickedIds.has(p.id)) this.tickedIds.delete(p.id);
    else this.tickedIds.add(p.id);
    this.onTick?.("proposal_ticked", { proposal_id: p.id, ticked: this.tickedIds.has(p.id) });
    this.onSelect(-1);   // lets the page redraw its list
    this.draw();
  }

  setAllTicked(on) {
    for (const p of this.visibleProposals()) {
      if (on) this.tickedIds.add(p.id);
      else this.tickedIds.delete(p.id);
    }
    this.onTick?.("proposals_ticked_all", { ticked: on });
    this.onSelect(-1);
    this.draw();
  }

  acceptTicked(kind = "proposals_accepted_selected") {
    return this.acceptAllVisible(kind, (p) => this.isTicked(p));
  }

  rejectTicked() {
    const rejected = this.tickedVisible();
    if (rejected.length === 0) return 0;
    this.saveHistory();
    this.proposals = this.proposals.filter((p) => !rejected.includes(p));
    this.selectProposal(-1);
    this.onChange("proposals_rejected_selected", { count: rejected.length });
    return rejected.length;
  }

  // Returns how many were accepted. kind names the event: a button press, or approval on review.
  // which() narrows the visible proposals, e.g. to the ticked ones.
  acceptAllVisible(kind = "proposals_accepted_all", which = () => true) {
    const accepted = this.visibleProposals().filter(which);
    if (accepted.length === 0) return 0;
    this.saveHistory();
    this.proposals = this.proposals.filter((p) => !accepted.includes(p));
    this.boxes.push(...accepted.map(proposalToBox));
    this.selectProposal(-1);
    this.onChange(kind, { count: accepted.length });
    return accepted.length;
  }

  // ---------- coordinates ----------

  toImage(point) {
    return {
      x: (point.x - this.view.x) / this.view.scale,
      y: (point.y - this.view.y) / this.view.scale,
    };
  }

  toScreen(point) {
    return {
      x: point.x * this.view.scale + this.view.x,
      y: point.y * this.view.scale + this.view.y,
    };
  }

  mousePosition(event) {
    const rect = this.canvas.getBoundingClientRect();
    return { x: event.clientX - rect.left, y: event.clientY - rect.top };
  }

  // Keep a point inside the image, so boxes can never stick out of it.
  clampToImage(point) {
    return {
      x: Math.min(Math.max(point.x, 0), this.image.width),
      y: Math.min(Math.max(point.y, 0), this.image.height),
    };
  }

  // ---------- hit testing: what is under the mouse? ----------

  corners(box) {
    return {
      nw: { x: box.x, y: box.y },
      ne: { x: box.x + box.w, y: box.y },
      sw: { x: box.x, y: box.y + box.h },
      se: { x: box.x + box.w, y: box.y + box.h },
    };
  }

  handleAt(screenPoint) {
    if (this.selected < 0) return null;
    for (const [name, corner] of Object.entries(this.corners(this.boxes[this.selected]))) {
      const s = this.toScreen(corner);
      if (Math.abs(s.x - screenPoint.x) <= HANDLE_SIZE && Math.abs(s.y - screenPoint.y) <= HANDLE_SIZE) {
        return name;
      }
    }
    return null;
  }

  boxAt(screenPoint) {
    // If boxes overlap (a wheel inside a car), pick the smallest one,
    // because the small box is impossible to reach any other way.
    const p = this.toImage(screenPoint);
    let best = -1;
    this.boxes.forEach((b, i) => {
      const inside = p.x >= b.x && p.x <= b.x + b.w && p.y >= b.y && p.y <= b.y + b.h;
      if (inside && (best < 0 || b.w * b.h < this.boxes[best].w * this.boxes[best].h)) best = i;
    });
    return best;
  }

  proposalAt(screenPoint) {
    const p = this.toImage(screenPoint);
    let best = -1;
    this.proposals.forEach((b, i) => {
      if (!this.isVisible(i)) return;
      const inside = p.x >= b.x && p.x <= b.x + b.w && p.y >= b.y && p.y <= b.y + b.h;
      if (inside && (best < 0 || b.w * b.h < this.proposals[best].w * this.proposals[best].h)) best = i;
    });
    return best;
  }

  // The box or proposal under the mouse. The smaller one wins, as in boxAt().
  itemAt(screenPoint) {
    const box = this.boxAt(screenPoint);
    const proposal = this.proposalAt(screenPoint);
    if (proposal < 0) return { kind: "box", index: box };
    if (box < 0) return { kind: "proposal", index: proposal };
    const area = (b) => b.w * b.h;
    return area(this.proposals[proposal]) < area(this.boxes[box])
      ? { kind: "proposal", index: proposal }
      : { kind: "box", index: box };
  }

  // ---------- mouse ----------

  bindMouse() {
    this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    this.canvas.addEventListener("mousedown", (e) => this.onMouseDown(e));
    window.addEventListener("mousemove", (e) => this.onMouseMove(e));
    window.addEventListener("mouseup", (e) => this.onMouseUp(e));
    this.canvas.addEventListener("wheel", (e) => this.onWheel(e), { passive: false });
    // Double-click a proposal to accept it.
    this.canvas.addEventListener("dblclick", (e) => {
      const item = this.itemAt(this.mousePosition(e));
      if (item.kind === "proposal" && item.index >= 0) this.acceptProposal(item.index);
    });
  }

  onMouseDown(event) {
    if (!this.image) return;
    const screen = this.mousePosition(event);
    const start = this.toImage(screen);

    // Middle button, right button or space + left button: pan the view.
    if (event.button === 1 || event.button === 2 || this.panKeyDown) {
      this.autoFit = false;
      this.action = { type: "pan", lastScreen: screen };
      return;
    }

    // Smart select: a click adds a point (Shift+click: "not this"), a drag gives SAM a box.
    if (this.tool === "sam") {
      this.action = { type: "sam-pending", startScreen: screen, start: this.clampToImage(start),
                      label: event.shiftKey || event.altKey ? 0 : 1 };
      return;
    }

    const handle = this.handleAt(screen);
    if (handle) {
      this.saveHistory();
      this.action = { type: "resize", handle, original: { ...this.boxes[this.selected] } };
      return;
    }

    const hit = this.itemAt(screen);
    if (hit.kind === "box" && hit.index >= 0 && hit.index === this.selected) {
      // Dragging the selected box moves it.
      this.saveHistory();
      this.action = { type: "move", start, original: { ...this.boxes[hit.index] }, moved: false };
      return;
    }

    // Anywhere else: wait and see. A click selects; a drag draws a new box.
    // This lets you draw a wheel box inside an existing car box.
    this.action = { type: "pending", hit, startScreen: screen, start: this.clampToImage(start),
                    ctrl: event.ctrlKey || event.metaKey };
  }

  onMouseMove(event) {
    if (!this.image) return;
    const screen = this.mousePosition(event);
    const point = this.toImage(screen);
    const a = this.action;

    if (!a) {
      this.updateCursor(screen);
      return;
    }

    if (a.type === "sam-pending") {
      if (Math.hypot(screen.x - a.startScreen.x, screen.y - a.startScreen.y) >= DRAG_THRESHOLD) {
        this.action = { type: "sam-box", start: a.start, end: this.clampToImage(point) };
      }
    } else if (a.type === "sam-box") {
      a.end = this.clampToImage(point);
    } else if (a.type === "pending") {
      const distance = Math.hypot(screen.x - a.startScreen.x, screen.y - a.startScreen.y);
      if (distance < DRAG_THRESHOLD || !this.currentClass) return;
      this.select(-1);
      this.action = { type: "draw", start: a.start, end: this.clampToImage(point) };
    } else if (a.type === "pan") {
      this.view.x += screen.x - a.lastScreen.x;
      this.view.y += screen.y - a.lastScreen.y;
      a.lastScreen = screen;
    } else if (a.type === "draw") {
      a.end = this.clampToImage(point);
    } else if (a.type === "move") {
      const box = this.boxes[this.selected];
      const dx = point.x - a.start.x;
      const dy = point.y - a.start.y;
      // Clamp so the whole box stays inside the image.
      box.x = Math.min(Math.max(a.original.x + dx, 0), this.image.width - box.w);
      box.y = Math.min(Math.max(a.original.y + dy, 0), this.image.height - box.h);
      if (a.original.polygon) {   // the outline moves with its box
        const mx = box.x - a.original.x, my = box.y - a.original.y;
        box.polygon = a.original.polygon.map(([px, py]) => [px + mx, py + my]);
      }
      a.moved = true;
    } else if (a.type === "resize") {
      const fixed = this.corners(a.original)[opposite(a.handle)];
      const dragged = this.clampToImage(point);
      const box = this.boxes[this.selected];
      Object.assign(box, rectFromPoints(fixed, dragged));
      if (a.original.polygon) box.polygon = scalePolygon(a.original.polygon, a.original, box);
    }
    this.draw();
  }

  onMouseUp() {
    const a = this.action;
    this.action = null;
    if (!a) return;

    if (a.type === "sam-pending") {
      this.sam.points.push({ x: a.start.x, y: a.start.y, label: a.label });
      this.runSam();
    } else if (a.type === "sam-box") {
      const rect = rectFromPoints(a.start, a.end);
      if (rect.w >= MIN_BOX_SIZE && rect.h >= MIN_BOX_SIZE) {
        this.sam.box = rect;
        this.runSam();
      }
    } else if (a.type === "pending") {
      // It was a click: select the box or proposal under it, or nothing.
      if (a.hit.kind === "proposal" && a.ctrl) this.toggleTick(a.hit.index);   // Ctrl+click ticks
      else if (a.hit.kind === "proposal") this.selectProposal(a.hit.index);
      else this.select(a.hit.index);
    } else if (a.type === "draw") {
      const rect = rectFromPoints(a.start, a.end);
      if (rect.w >= MIN_BOX_SIZE && rect.h >= MIN_BOX_SIZE) {
        this.saveHistory();
        this.boxes.push({ class_name: this.currentClass, ...rect, origin: "manual" });
        // Leave the new box unselected. Otherwise pressing a number key to pick
        // the class for the NEXT box would relabel this one instead.
        this.select(-1);
        this.onChange("box_drawn");
      }
    } else if (a.type === "move") {
      if (a.moved) this.onChange("box_moved");
      else this.history.pop();   // it was only a click to select, nothing to undo
    } else if (a.type === "resize") {
      const box = this.boxes[this.selected];
      if (box.w < MIN_BOX_SIZE || box.h < MIN_BOX_SIZE) {
        Object.assign(box, a.original);   // too small: undo the resize
        this.history.pop();
      } else {
        this.onChange("box_resized");
      }
    }
    this.draw();
  }

  onWheel(event) {
    if (!this.image) return;
    event.preventDefault();
    this.autoFit = false;
    const screen = this.mousePosition(event);
    const before = this.toImage(screen);
    const factor = event.deltaY < 0 ? 1.15 : 1 / 1.15;
    this.view.scale = Math.min(Math.max(this.view.scale * factor, 0.05), 40);
    // Move the view so the image point under the mouse stays under the mouse.
    this.view.x = screen.x - before.x * this.view.scale;
    this.view.y = screen.y - before.y * this.view.scale;
    this.draw();
  }

  updateCursor(screen) {
    const handle = this.handleAt(screen);
    if (this.panKeyDown) this.canvas.style.cursor = "grab";
    else if (this.tool === "sam") this.canvas.style.cursor = this.sam.busy ? "progress" : "copy";
    else if (handle === "nw" || handle === "se") this.canvas.style.cursor = "nwse-resize";
    else if (handle === "ne" || handle === "sw") this.canvas.style.cursor = "nesw-resize";
    else if (this.selected >= 0 && this.boxAt(screen) === this.selected) this.canvas.style.cursor = "move";
    else if (this.proposalAt(screen) >= 0) this.canvas.style.cursor = "pointer";
    else this.canvas.style.cursor = this.currentClass ? "crosshair" : "default";
  }

  saveHistory() {
    // Proposals are saved too, so undoing an accept or reject brings the proposal back.
    this.history.push(JSON.stringify({ boxes: this.boxes, proposals: this.proposals }));
    if (this.history.length > MAX_HISTORY) this.history.shift();
  }

  // ---------- drawing ----------

  resize() {
    // A canvas has its own pixel grid. Match it to the screen's real pixels
    // (devicePixelRatio) so lines stay sharp on high-resolution displays.
    const rect = this.canvas.parentElement.getBoundingClientRect();
    const ratio = window.devicePixelRatio || 1;
    this.canvas.width = Math.round(rect.width * ratio);
    this.canvas.height = Math.round(rect.height * ratio);
    this.canvas.style.width = `${rect.width}px`;
    this.canvas.style.height = `${rect.height}px`;
    if (this.autoFit) this.fitToView();
    else this.draw();
  }

  draw() {
    const ctx = this.ctx;
    const ratio = window.devicePixelRatio || 1;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    if (!this.image) return this.onDraw?.();

    const { scale, x, y } = this.view;
    ctx.imageSmoothingEnabled = scale < 2;   // show sharp pixels when zoomed in far
    ctx.drawImage(this.image, x, y, this.image.width * scale, this.image.height * scale);

    // Proposals first, so the user's own boxes are drawn on top of them.
    this.proposals.forEach((p, i) => {
      if (this.isVisible(i) && i !== this.selectedProposal) this.drawProposal(p, false);
    });
    this.boxes.forEach((box, i) => this.drawBox(box, i === this.selected));
    if (this.selectedProposal >= 0) this.drawProposal(this.proposals[this.selectedProposal], true);

    if (this.action?.type === "draw") {
      const preview = rectFromPoints(this.action.start, this.action.end);
      this.drawBox({ ...preview, class_name: this.currentClass }, false, true);
    }
    if (this.tool === "sam") this.drawSam();
    this.onDraw?.();
  }

  // The smart-select preview: SAM's outline, the prompt box, and the clicks
  // (green: the object, red: not the object).
  drawSam() {
    const ctx = this.ctx;
    const color = this.currentClass ? this.colorFor(this.currentClass) : "#7c3aed";
    const dragging = this.action?.type === "sam-box" ? rectFromPoints(this.action.start, this.action.end) : null;
    const box = dragging ?? this.sam.box;
    if (box) {
      const s = this.toScreen(box);
      ctx.strokeStyle = "#7c3aed";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 4]);
      ctx.strokeRect(s.x, s.y, box.w * this.view.scale, box.h * this.view.scale);
      ctx.setLineDash([]);
    }
    if (this.sam.result) {
      this.tracePolygon(this.sam.result.polygon);
      ctx.fillStyle = withAlpha(color, 0.35);
      ctx.fill();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.5;
      ctx.setLineDash(this.sam.busy ? [5, 4] : []);
      this.traceEdges(this.sam.result.polygon);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    for (const p of this.sam.points) {
      const s = this.toScreen(p);
      ctx.beginPath();
      ctx.arc(s.x, s.y, 5.5, 0, 2 * Math.PI);
      ctx.fillStyle = p.label ? "#059669" : "#dc2626";
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#fff";
      ctx.stroke();
    }
  }

  tracePolygon(polygon) {
    const ctx = this.ctx;
    ctx.beginPath();
    polygon.forEach(([px, py], i) => {
      const s = this.toScreen({ x: px, y: py });
      if (i === 0) ctx.moveTo(s.x, s.y);
      else ctx.lineTo(s.x, s.y);
    });
    ctx.closePath();
  }

  // The outline's edges, without the "bridges" that join several pieces into one polygon
  // (app/geometry.py): a bridge is walked there and back, so its edge appears twice.
  traceEdges(polygon) {
    const ctx = this.ctx;
    const key = ([ax, ay], [bx, by]) => (ax < bx || (ax === bx && ay <= by) ? `${ax},${ay},${bx},${by}` : `${bx},${by},${ax},${ay}`);
    const edges = polygon.map((p, i) => [p, polygon[(i + 1) % polygon.length]]);
    const count = new Map();
    for (const [a, b] of edges) count.set(key(a, b), (count.get(key(a, b)) ?? 0) + 1);
    ctx.beginPath();
    for (const [a, b] of edges) {
      if (count.get(key(a, b)) > 1) continue;
      const s = this.toScreen({ x: a[0], y: a[1] });
      const e = this.toScreen({ x: b[0], y: b[1] });
      ctx.moveTo(s.x, s.y);
      ctx.lineTo(e.x, e.y);
    }
  }

  drawBox(box, isSelected, isPreview = false) {
    const ctx = this.ctx;
    const color = this.colorFor(box.class_name);
    const topLeft = this.toScreen({ x: box.x, y: box.y });
    const w = box.w * this.view.scale;
    const h = box.h * this.view.scale;

    if (box.polygon?.length >= 3) {   // an outline: tinted shape, with a thin box around it
      this.tracePolygon(box.polygon);
      ctx.fillStyle = withAlpha(color, isSelected ? 0.4 : 0.25);
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = color;
      this.traceEdges(box.polygon);
      ctx.stroke();
      ctx.globalAlpha = 0.55;
    }
    ctx.lineWidth = isSelected ? 3 : box.polygon ? 1 : 2;
    ctx.strokeStyle = color;
    ctx.setLineDash(isPreview ? [6, 4] : []);
    ctx.strokeRect(topLeft.x, topLeft.y, w, h);
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;

    if (isSelected) {
      ctx.fillStyle = withAlpha(color, 0.15);
      ctx.fillRect(topLeft.x, topLeft.y, w, h);
      ctx.fillStyle = "#fff";
      for (const corner of Object.values(this.corners(box))) {
        const s = this.toScreen(corner);
        ctx.fillRect(s.x - HANDLE_SIZE / 2, s.y - HANDLE_SIZE / 2, HANDLE_SIZE, HANDLE_SIZE);
        ctx.strokeRect(s.x - HANDLE_SIZE / 2, s.y - HANDLE_SIZE / 2, HANDLE_SIZE, HANDLE_SIZE);
      }
    }

    if (!isPreview) {
      ctx.font = "12px system-ui, sans-serif";
      const label = box.class_name;
      const textWidth = ctx.measureText(label).width + 8;
      const labelY = topLeft.y >= 18 ? topLeft.y - 18 : topLeft.y;
      ctx.fillStyle = color;
      ctx.fillRect(topLeft.x, labelY, textWidth, 18);
      ctx.fillStyle = "#fff";
      ctx.fillText(label, topLeft.x + 4, labelY + 13);
    }
  }

  // Dashed outline and a see-through label with the score: clearly "not yours yet".
  drawProposal(p, isSelected) {
    const ctx = this.ctx;
    const color = this.colorFor(p.class_name);
    // Unticked proposals fade out: they will be dropped when the image is finished.
    ctx.globalAlpha = this.isTicked(p) || isSelected ? 1 : 0.35;
    const topLeft = this.toScreen({ x: p.x, y: p.y });
    const w = p.w * this.view.scale;
    const h = p.h * this.view.scale;

    ctx.lineWidth = isSelected ? 3 : 1.5;
    ctx.strokeStyle = color;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(topLeft.x, topLeft.y, w, h);
    ctx.setLineDash([]);
    if (isSelected) {
      ctx.fillStyle = withAlpha(color, 0.2);
      ctx.fillRect(topLeft.x, topLeft.y, w, h);
    }

    ctx.font = "12px system-ui, sans-serif";
    const label = `${p.class_name} ${Math.round(p.score * 100)}%`;
    const textWidth = ctx.measureText(label).width + 8;
    const labelY = topLeft.y >= 18 ? topLeft.y - 18 : topLeft.y;
    ctx.fillStyle = withAlpha(color, isSelected ? 0.95 : 0.6);
    ctx.fillRect(topLeft.x, labelY, textWidth, 18);
    ctx.fillStyle = "#fff";
    ctx.fillText(label, topLeft.x + 4, labelY + 13);
    ctx.globalAlpha = 1;
  }
}

// ---------- small helpers ----------

// Two corner points in any order -> {x, y, w, h} with positive width and height.
function rectFromPoints(a, b) {
  return {
    x: Math.min(a.x, b.x),
    y: Math.min(a.y, b.y),
    w: Math.abs(a.x - b.x),
    h: Math.abs(a.y - b.y),
  };
}

function proposalToBox(p) {
  return { class_name: p.class_name, x: p.x, y: p.y, w: p.w, h: p.h, polygon: p.polygon ?? null,
           origin: "model", proposal_id: p.id };
}

function emptySam() {
  return { points: [], box: null, result: null, error: null, busy: false, request: 0 };
}

// A resized box stretches its outline with it.
function scalePolygon(polygon, from, to) {
  const sx = to.w / from.w, sy = to.h / from.h;
  return polygon.map(([px, py]) => [to.x + (px - from.x) * sx, to.y + (py - from.y) * sy]);
}

function opposite(corner) {
  return { nw: "se", ne: "sw", sw: "ne", se: "nw" }[corner];
}

function withAlpha(hexColor, alpha) {
  const n = parseInt(hexColor.slice(1), 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
}
