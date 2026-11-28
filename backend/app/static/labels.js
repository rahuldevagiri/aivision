// Label manager: the dialog where users build and edit their project's label set.
// No label is written in the code: every label, colour, prompt and threshold
// comes from here and is stored per project in the database.

export class LabelManager {
  constructor(dialog, { api, onChanged }) {
    this.dialog = dialog;
    this.api = api;
    this.onChanged = onChanged;   // called after the dialog closes, if anything changed
    this.project = null;
    this.changed = false;

    const $ = (id) => dialog.querySelector(`#${id}`);
    this.el = {
      name: $("lm-project-name"), rows: $("lm-rows"), newName: $("lm-new-name"),
      add: $("lm-add"), ignore: $("lm-ignore"), importFile: $("lm-import"),
      exportButton: $("lm-export"), message: $("lm-message"),
    };

    this.el.add.onclick = () => this.addLabel();
    this.el.newName.onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); this.addLabel(); } };
    this.el.name.onchange = () => this.save("PATCH", `/api/projects/${this.project.id}`, { name: this.el.name.value });
    this.el.ignore.onchange = () => this.save("PATCH", `/api/projects/${this.project.id}`,
                                              { ignore_prompts: splitList(this.el.ignore.value) });
    this.el.importFile.onchange = (e) => { this.importLabelSet(e.target.files[0]); e.target.value = ""; };
    this.el.exportButton.onclick = () => this.exportLabelSet();
    dialog.addEventListener("close", () => {
      if (this.changed) this.onChanged();
      this.changed = false;
    });
  }

  async open(projectId) {
    this.changed = false;
    this.message("");
    await this.reload(projectId);
    this.dialog.showModal();
    if (this.project.labels.length === 0) this.el.newName.focus();
  }

  async reload(projectId = this.project.id) {
    const projects = await this.api("GET", "/api/projects");
    this.project = projects.find((p) => p.id === projectId);
    // Thresholds learned from this project's reviewed images, one per label.
    const learned = await this.api("GET", `/api/projects/${projectId}/threshold-suggestions`).catch(() => []);
    this.learned = Object.fromEntries(learned.map((l) => [l.label_id, l]));
    // Thresholds belong to the project's model (a trained model scores much higher than OWLv2).
    this.config = await this.api("GET", `/api/projects/${projectId}/ai-config`).catch(() => null);
    this.render();
  }

  render() {
    const p = this.project;
    this.el.name.value = p.name;
    this.el.ignore.value = p.ignore_prompts.join(", ");
    const trained = this.config?.kind === "trained";
    this.dialog.querySelector("#lm-model-note").textContent = trained
      ? `Thresholds below are for the trained model "${this.config.model}". Prompts and the ignore list are used by OWLv2 only.`
      : "Thresholds below are for OWLv2, the zero-shot model.";
    this.el.rows.innerHTML = "";
    p.labels.forEach((label, i) => this.el.rows.appendChild(this.row(label, i)));
    if (p.labels.length === 0) {
      this.el.rows.innerHTML = `<tr><td colspan="7" class="muted">No labels yet. Add the first one below.</td></tr>`;
    }
  }

  row(label, index) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="key">${index < 9 ? index + 1 : ""}</td>
      <td><input type="color" title="Colour"></td>
      <td><input class="name" maxlength="60" title="Label name"></td>
      <td><input class="prompts" title="What the AI looks for. Several prompts: separate with commas."></td>
      <td><input class="threshold" type="number" min="0.01" max="0.99" step="0.01"
                 title="AI suggestions with a lower score are hidden"></td>
      <td class="learned"></td>
      <td class="row-buttons">
        <button class="up" title="Move up">↑</button><button class="down" title="Move down">↓</button>
        <button class="remove" title="Delete label">✕</button>
      </td>`;
    const [color, name, prompts, threshold] = tr.querySelectorAll("input");
    color.value = label.color;
    name.value = label.name;
    prompts.value = label.prompts.join(", ");
    prompts.placeholder = label.name.toLowerCase();   // what is used when left empty
    threshold.value = this.config?.class_thresholds?.[label.name] ?? label.threshold;
    const url = `/api/labels/${label.id}`;
    color.onchange = () => this.save("PATCH", url, { color: color.value });
    name.onchange = () => this.save("PATCH", url, { name: name.value });
    prompts.onchange = () => this.save("PATCH", url, { prompts: splitList(prompts.value) });
    threshold.onchange = () => this.save("PATCH", url, { threshold: Number(threshold.value) });
    tr.querySelector(".up").onclick = () => this.move(index, -1);
    tr.querySelector(".down").onclick = () => this.move(index, 1);
    tr.querySelector(".remove").onclick = () => this.remove(label);
    this.showLearned(tr.querySelector(".learned"), label);
    tr.querySelector(".up").disabled = index === 0;
    tr.querySelector(".down").disabled = index === this.project.labels.length - 1;
    return tr;
  }

  // The threshold that worked best on the images reviewed so far, with a button to use it.
  showLearned(cell, label) {
    const l = this.learned?.[label.id];
    const pct = (v) => `${Math.round(v * 100)}%`;
    if (!l || !l.enough_history) {
      cell.innerHTML = `<span class="muted small">learning…</span>`;
      cell.title = `Needs more reviewed images with AI suggestions (now ${l?.boxes ?? 0} boxes on ${l?.images ?? 0} images).`;
      return;
    }
    if (l.suggested === null || Math.abs(l.suggested - label.threshold) < 0.005) {
      cell.innerHTML = `<span class="muted small">✓ fits</span>`;
      cell.title = `On ${l.images} reviewed images: ${pct(l.now.precision)} of shown suggestions were right, ${pct(l.now.recall)} of boxes were found.`;
      return;
    }
    cell.innerHTML = `<button class="small-button">Use ${l.suggested.toFixed(2)}</button>`;
    cell.title = `Learned from ${l.images} reviewed images (${l.boxes} boxes).
` +
      `Now ${label.threshold.toFixed(2)}: ${pct(l.now.precision)} right, ${pct(l.now.recall)} found.
` +
      `With ${l.suggested.toFixed(2)}: ${pct(l.then.precision)} right, ${pct(l.then.recall)} found.`;
    cell.querySelector("button").onclick = () => this.save("PATCH", `/api/labels/${label.id}`, { threshold: l.suggested });
  }

  // Every edit is saved at once. If the server refuses it (a duplicate name, say),
  // the message explains why and the table goes back to what is stored.
  async save(method, url, body) {
    try {
      await this.api(method, url, body);
      this.changed = true;
      this.message("Saved.");
    } catch (err) {
      this.message(err.message, true);
    }
    await this.reload();
  }

  async addLabel() {
    const name = this.el.newName.value.trim();
    if (!name) return;
    await this.save("POST", `/api/projects/${this.project.id}/labels`, { name });
    if (this.project.labels.some((l) => l.name.toLowerCase() === name.toLowerCase())) {
      this.el.newName.value = "";
      this.el.newName.focus();
    }
  }

  async move(index, step) {
    const ids = this.project.labels.map((l) => l.id);
    [ids[index], ids[index + step]] = [ids[index + step], ids[index]];
    await this.save("PUT", `/api/projects/${this.project.id}/labels/order`, { label_ids: ids });
  }

  async remove(label) {
    try {
      await this.api("DELETE", `/api/labels/${label.id}`);
    } catch (err) {
      // The server refuses when boxes use the label; deleting them too needs a clear yes.
      const reason = err.message.replace(" (force=true).", ".");   // the page user needs no API terms
      if (!confirm(`${reason}\n\nDelete the label "${label.name}" and its boxes? This cannot be undone.`)) return;
      try {
        await this.api("DELETE", `/api/labels/${label.id}?force=true`);
      } catch (err2) {
        this.message(err2.message, true);
        return;
      }
    }
    this.changed = true;
    this.message(`Deleted "${label.name}".`);
    await this.reload();
  }

  async importLabelSet(file) {
    if (!file) return;
    let labelSet;
    try {
      labelSet = JSON.parse(await file.text());
    } catch {
      this.message(`${file.name} is not a valid JSON file.`, true);
      return;
    }
    await this.save("POST", `/api/projects/${this.project.id}/label-set`,
                    { labels: labelSet.labels ?? [], ignore_prompts: labelSet.ignore_prompts ?? [] });
  }

  async exportLabelSet() {
    const labelSet = await this.api("GET", `/api/projects/${this.project.id}/label-set`);
    const blob = new Blob([JSON.stringify(labelSet, null, 2)], { type: "application/json" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = `${this.project.name.replace(/[^A-Za-z0-9_-]+/g, "_")}_labels.json`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 60000);
  }

  message(text, isError = false) {
    this.el.message.textContent = text;
    this.el.message.classList.toggle("error", isError);
  }
}

function splitList(text) {
  return text.split(",").map((t) => t.trim()).filter(Boolean);
}
