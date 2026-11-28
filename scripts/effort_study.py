"""Effort study: how much labelling work does the AI assistance save?

One person labels two comparable sets of 20 SH17 images:
  set A in Manual mode       - every box drawn by hand, no AI at all
  set B in AI-assisted mode  - auto-label, then review: keep, fix or reject the AI's boxes
The app logs every action with a time stamp. This script compares the two sets:
  effort   active seconds and actions per image, share of final boxes that came from the AI
  quality  the final boxes against SH17's own labels (precision, recall, F1 and IoU at IoU 0.5)

The images are SH17 validation images that are NOT in the 500-image evaluation subset,
because the example label set's thresholds were tuned on that subset.

Commands (from the project root, with the app running on http://127.0.0.1:8000):
    python scripts/effort_study.py setup      # picks the images, creates both projects in the app
    python scripts/effort_study.py analyse    # after labelling: writes results/effort_study/
"""
import argparse
import json
import random
import sqlite3
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import match_predictions  # noqa: E402
from sh17_to_coco import KEEP, build_coco, read_yolo, resize_and_save  # noqa: E402

STUDY_DIR = ROOT / "data/datasets/effort_study"
OUT_DIR = ROOT / "results/effort_study"
SETS = {"A": "manual", "B": "assisted"}
PROJECT_NAMES = {"A": "Effort study A (manual)", "B": "Effort study B (AI-assisted)"}
IDLE_CAP = 60   # a gap longer than this between two actions counts as 60 s (a pause, not work)
EDIT_EVENTS = {
    "box_drawn", "box_moved", "box_resized", "box_deleted", "box_relabelled", "undo",
    "proposal_accepted", "proposal_rejected", "proposal_relabelled", "proposal_ticked",
    "proposals_ticked_all", "proposals_accepted_all", "proposals_accepted_selected",
    "proposals_rejected_selected", "ai_suggested",
}


# ---------- choosing and splitting the images ----------

def choose_study_images(candidates: list[dict], excluded: set[str], n: int, seed: int,
                        min_boxes: int = 2, max_boxes: int = 12) -> list[dict]:
    """n images that were not used for tuning, with a workable number of boxes each
    (a crowd of 40 people would dominate the timing)."""
    usable = [c for c in candidates if Path(c["file_name"]).stem not in excluded
              and min_boxes <= len(c["boxes"]) <= max_boxes]
    usable.sort(key=lambda c: c["file_name"])
    return random.Random(seed).sample(usable, n)


def split_balanced(images: list[dict], seed: int) -> dict[str, list[dict]]:
    """Two sets with the same mix of easy and busy images: sort by box count and deal the
    images out in the pattern A B B A A B B A ..., so neither set gets all the busy ones.
    Then shuffle each set, so the order does not run from easy to hard."""
    ordered = sorted(images, key=lambda c: (len(c["boxes"]), c["file_name"]))
    sets = {"A": [], "B": []}
    for i, image in enumerate(ordered):
        sets["AB"[(i % 4) in (1, 2)]].append(image)
    rng = random.Random(seed)
    for images_of_set in sets.values():
        rng.shuffle(images_of_set)
    return sets


# ---------- measuring effort from the event log ----------

def active_seconds(events: list[dict], idle_cap: float = IDLE_CAP) -> dict[int, float]:
    """Seconds of work per image. events: [{"image_id", "ts" (seconds), "event_type"}] in time order.
    The time between two events counts for the image of the first one; long pauses are capped."""
    seconds = {}
    for current, following in zip(events, events[1:]):
        if current["image_id"] is not None:
            gap = min(max(following["ts"] - current["ts"], 0), idle_cap)
            seconds[current["image_id"]] = seconds.get(current["image_id"], 0) + gap
    return seconds


def count_actions(events: list[dict]) -> dict[int, int]:
    counts = {}
    for e in events:
        if e["image_id"] is not None and e["event_type"] in EDIT_EVENTS:
            counts[e["image_id"]] = counts.get(e["image_id"], 0) + 1
    return counts


# ---------- measuring quality against SH17's own labels ----------

def quality(final_boxes: list[dict], truth: list[dict]) -> dict:
    """final_boxes / truth: [{"image_id", "class_name", "bbox": [x, y, w, h]}].
    A final box is right if it has the right label and IoU >= 0.5 with a true box."""
    tp = n_final = n_truth = 0
    ious = []
    for name in KEEP:
        gts = [t for t in truth if t["class_name"] == name]
        mine = [{**b, "score": 1.0} for b in final_boxes if b["class_name"] == name]
        _, is_tp, matched_iou, n_gt = match_predictions(gts, mine, 0.5)
        tp += int(is_tp.sum())
        ious += matched_iou[is_tp].tolist()
        n_final += len(mine)
        n_truth += n_gt
    precision = tp / n_final if n_final else 0.0
    recall = tp / n_truth if n_truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"boxes_final": n_final, "boxes_truth": n_truth, "correct": tp, "precision": round(precision, 3),
            "recall": round(recall, 3), "f1": round(f1, 3), "mean_iou": round(float(np.mean(ious)), 3) if ious else None}


def bootstrap_ratio(a: list[float], b: list[float], rounds: int = 5000, seed: int = 0) -> tuple[float, float]:
    """95% interval of mean(b) / mean(a), resampling the images of each set."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    ratios = [rng.choice(b, len(b)).mean() / max(rng.choice(a, len(a)).mean(), 1e-9) for _ in range(rounds)]
    return float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))


# ---------- setup ----------

def setup(args) -> None:
    import httpx
    excluded = {Path(img["file_name"]).stem for img in
                json.loads((ROOT / "data/datasets/sh17_subset/annotations.json").read_text())["images"]}
    names = (args.sh17 / "val_files.txt").read_text().split()
    candidates = []
    for name in names:
        with Image.open(args.sh17 / "images" / name) as image:
            width, height = image.size
        boxes = read_yolo(args.sh17 / "labels" / f"{Path(name).stem}.txt", width, height)
        candidates.append({"file_name": name, "width": width, "height": height, "boxes": boxes})
    sets = split_balanced(choose_study_images(candidates, excluded, 40, args.seed), args.seed)

    client = httpx.Client(base_url=args.server, timeout=120)
    template = json.loads((ROOT / "templates/ppe.json").read_text())
    study = {"server": args.server, "sets": {}}
    for set_name, images in sets.items():
        folder = STUDY_DIR / set_name
        records = []
        for i, c in enumerate(images, start=1):
            # The number in front fixes the order in the app's image list: 01..10 first half, 11..20 second.
            out_name = f"{set_name}{i:02d}_{Path(c['file_name']).stem}.jpg"
            scale, width, height = resize_and_save(args.sh17 / "images" / c["file_name"],
                                                   folder / "images" / out_name, 1920)
            records.append({"file_name": out_name, "width": width, "height": height,
                            "boxes": [{**b, "x": b["x"] * scale, "y": b["y"] * scale,
                                       "w": b["w"] * scale, "h": b["h"] * scale} for b in c["boxes"]]})
        (folder / "annotations.json").write_text(json.dumps(build_coco(records), indent=1))

        project = client.post("/api/projects", json={"name": PROJECT_NAMES[set_name]}).json()
        client.post(f"/api/projects/{project['id']}/label-set", json=template)
        uploaded = []
        for r in records:
            with open(folder / "images" / r["file_name"], "rb") as f:
                body = client.post(f"/api/projects/{project['id']}/images",
                                   files=[("files", (r["file_name"], f.read(), "image/jpeg"))]).json()
            uploaded += body["uploaded"]
        study["sets"][set_name] = {"mode": SETS[set_name], "project_id": project["id"],
                                   "images": {u["file_name"]: u["id"] for u in uploaded}}
        boxes = sum(len(r["boxes"]) for r in records)
        print(f"Set {set_name} ({SETS[set_name]}): project {project['id']}, {len(uploaded)} images, {boxes} true boxes")
    (STUDY_DIR / "study.json").write_text(json.dumps(study, indent=2))
    print(f"Saved {STUDY_DIR / 'study.json'}. Follow docs/effort_study.md to label.")


# ---------- analyse ----------

def analyse(args) -> None:
    study = json.loads((STUDY_DIR / "study.json").read_text())
    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    from datetime import datetime
    stamp = lambda text: datetime.fromisoformat(text).timestamp()   # noqa: E731

    all_ids = [i for s in study["sets"].values() for i in s["images"].values()]
    placeholders = ",".join("?" * len(all_ids))
    events = [{"image_id": r["image_id"], "event_type": r["event_type"], "mode": r["mode"], "ts": stamp(r["ts"])}
              for r in conn.execute(f"SELECT * FROM events WHERE image_id IN ({placeholders}) ORDER BY ts, id", all_ids)]
    seconds, actions = active_seconds(events), count_actions(events)

    rows, summary = [], {}
    for set_name, info in study["sets"].items():
        coco = json.loads((STUDY_DIR / set_name / "annotations.json").read_text())
        names = {c["id"]: c["name"] for c in coco["categories"]}
        truth_id = {img["file_name"]: img["id"] for img in coco["images"]}
        truth = [{"image_id": a["image_id"], "class_name": names[a["category_id"]], "bbox": a["bbox"]}
                 for a in coco["annotations"]]
        finished, final_boxes, from_ai = [], [], 0
        wrong_mode = sum(e["mode"] != info["mode"] for e in events if e["image_id"] in set(info["images"].values()))
        for file_name, image_id in info["images"].items():
            status = conn.execute("SELECT status FROM images WHERE id = ?", (image_id,)).fetchone()
            boxes = conn.execute("SELECT * FROM annotations WHERE image_id = ?", (image_id,)).fetchall()
            done = status is not None and status["status"] == "done"
            rows.append({"set": set_name, "mode": info["mode"], "file_name": file_name, "done": done,
                         "seconds": round(seconds.get(image_id, 0.0), 1), "actions": actions.get(image_id, 0),
                         "boxes": len(boxes), "boxes_from_ai": sum(b["origin"] == "model" for b in boxes)})
            if done:
                finished.append(rows[-1])
                from_ai += rows[-1]["boxes_from_ai"]
                final_boxes += [{"image_id": truth_id[file_name], "class_name": b["class_name"],
                                 "bbox": [b["x"], b["y"], b["w"], b["h"]]} for b in boxes]
        done_ids = {truth_id[r["file_name"]] for r in finished}
        decisions = {}
        for r in conn.execute(f"SELECT decision, COUNT(*) n FROM proposals WHERE image_id IN "
                              f"({','.join('?' * len(info['images']))}) GROUP BY decision", list(info["images"].values())):
            decisions[r["decision"]] = r["n"]
        times = [r["seconds"] for r in finished]
        summary[set_name] = {
            "mode": info["mode"], "images_done": len(finished), "images_total": len(info["images"]),
            "seconds_total": round(sum(times), 1),
            "seconds_per_image_mean": round(float(np.mean(times)), 1) if times else None,
            "seconds_per_image_median": round(float(np.median(times)), 1) if times else None,
            "actions_per_image_mean": round(float(np.mean([r["actions"] for r in finished])), 1) if finished else None,
            "seconds_per_true_box": round(sum(times) / max(sum(1 for t in truth if t["image_id"] in done_ids), 1), 2),
            "share_of_boxes_from_ai": round(from_ai / max(len(final_boxes), 1), 3),
            "ai_suggestions_by_decision": decisions,
            "events_logged_in_other_mode": wrong_mode,
            "quality_vs_sh17": quality(final_boxes, [t for t in truth if t["image_id"] in done_ids]),
        }
    a_times = [r["seconds"] for r in rows if r["set"] == "A" and r["done"]]
    b_times = [r["seconds"] for r in rows if r["set"] == "B" and r["done"]]
    if a_times and b_times:
        low, high = bootstrap_ratio(a_times, b_times)
        summary["assisted_time_as_share_of_manual"] = {
            "mean": round(float(np.mean(b_times) / np.mean(a_times)), 3), "ci95": [round(low, 3), round(high, 3)]}

    # Practice effect: people get faster as they go. If all of set A was labelled before
    # set B, B profits from that practice. Compare the halves of each set (images 01-10
    # vs 11-20), and B against the second, already practised half of A only.
    half = lambda r: 1 if int(r["file_name"][1:3]) <= 10 else 2   # noqa: E731
    halves = {s: {h: [r["seconds"] for r in rows if r["set"] == s and r["done"] and half(r) == h] for h in (1, 2)}
              for s in ("A", "B")}
    summary["practice"] = {f"{s}{h}_seconds_mean": round(float(np.mean(v)), 1)
                           for s, hs in halves.items() for h, v in hs.items() if v}
    if halves["A"][2] and b_times:
        low, high = bootstrap_ratio(halves["A"][2], b_times)
        summary["assisted_vs_practised_manual"] = {
            "mean": round(float(np.mean(b_times) / np.mean(halves["A"][2])), 3), "ci95": [round(low, 3), round(high, 3)]}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    with open(OUT_DIR / "per_image.csv", "w", encoding="utf-8") as f:
        f.write("set,mode,file_name,done,seconds,actions,boxes,boxes_from_ai\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in ("set", "mode", "file_name", "done", "seconds",
                                                 "actions", "boxes", "boxes_from_ai")) + "\n")
    (OUT_DIR / "summary.md").write_text(markdown(summary), encoding="utf-8")
    plot(rows, OUT_DIR / "time_per_image.png")
    print(markdown(summary))


def markdown(summary: dict) -> str:
    a, b = summary.get("A", {}), summary.get("B", {})
    line = lambda label, key, fmt="{}": f"| {label} | {fmt.format(a.get(key))} | {fmt.format(b.get(key))} |"  # noqa: E731
    qa, qb = a.get("quality_vs_sh17", {}), b.get("quality_vs_sh17", {})
    lines = ["# Effort study: manual vs AI-assisted labelling", "",
             "| | Set A: manual | Set B: AI-assisted |", "|---|---:|---:|",
             f"| Images finished | {a.get('images_done')}/{a.get('images_total')} | {b.get('images_done')}/{b.get('images_total')} |",
             line("Seconds per image (mean)", "seconds_per_image_mean"),
             line("Seconds per image (median)", "seconds_per_image_median"),
             line("Seconds per true box", "seconds_per_true_box"),
             line("Actions per image (mean)", "actions_per_image_mean"),
             line("Share of final boxes from the AI", "share_of_boxes_from_ai"),
             f"| Precision vs SH17 labels | {qa.get('precision')} | {qb.get('precision')} |",
             f"| Recall vs SH17 labels | {qa.get('recall')} | {qb.get('recall')} |",
             f"| F1 vs SH17 labels | {qa.get('f1')} | {qb.get('f1')} |",
             f"| Mean IoU of correct boxes | {qa.get('mean_iou')} | {qb.get('mean_iou')} |", ""]
    if "assisted_time_as_share_of_manual" in summary:
        r = summary["assisted_time_as_share_of_manual"]
        lines += [f"AI-assisted labelling took **{r['mean'] * 100:.0f}%** of the manual time per image "
                  f"(95% bootstrap interval {r['ci95'][0] * 100:.0f}% to {r['ci95'][1] * 100:.0f}%).", ""]
    if "practice" in summary:
        p = summary["practice"]
        lines += ["Practice effect (mean seconds per image, images 01-10 vs 11-20): "
                  f"set A {p.get('A1_seconds_mean')} -> {p.get('A2_seconds_mean')}, "
                  f"set B {p.get('B1_seconds_mean')} -> {p.get('B2_seconds_mean')}.", ""]
    if "assisted_vs_practised_manual" in summary:
        r = summary["assisted_vs_practised_manual"]
        lines += [f"Against the already practised second half of set A only, AI-assisted labelling took "
                  f"**{r['mean'] * 100:.0f}%** of the manual time (95% interval "
                  f"{r['ci95'][0] * 100:.0f}% to {r['ci95'][1] * 100:.0f}%).", ""]
    lines += [f"AI suggestions in set B by decision: {b.get('ai_suggestions_by_decision')}.",
              "Active time: gaps between logged actions on an image, each capped at "
              f"{IDLE_CAP} s so pauses do not count. Quality: same label and IoU >= 0.5 with SH17's own boxes.", ""]
    for name, s in (("A", a), ("B", b)):
        if s.get("events_logged_in_other_mode"):
            lines.append(f"Warning: set {name} has {s['events_logged_in_other_mode']} events logged in the wrong mode.")
    return "\n".join(lines) + "\n"


def plot(rows: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = [[r["seconds"] for r in rows if r["set"] == s and r["done"]] for s in ("A", "B")]
    if not all(data):
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot(data, tick_labels=["A: manual", "B: AI-assisted"])
    for i, values in enumerate(data, start=1):
        ax.scatter(np.full(len(values), i) + np.linspace(-0.08, 0.08, len(values)), values, s=12, alpha=0.6)
    ax.set_ylabel("Active seconds per image")
    ax.set_title("Labelling time per image")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("setup", help="choose the images and create both projects in the running app")
    s.add_argument("--server", default="http://127.0.0.1:8000")
    s.add_argument("--sh17", type=Path, default=ROOT / "data/datasets/sh17")
    s.add_argument("--seed", type=int, default=2026)
    a = sub.add_parser("analyse", help="compare the two sets after labelling")
    a.add_argument("--db", type=Path, default=ROOT / "data/annotateai.db")
    args = parser.parse_args()
    setup(args) if args.command == "setup" else analyse(args)


if __name__ == "__main__":
    main()
