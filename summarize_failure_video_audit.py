"""Validate manual video observations and publish a local, matched evidence report."""

from collections import Counter, defaultdict
import hashlib
from html import escape
import json
from pathlib import Path


REPO = Path(__file__).resolve().parent
OUTPUT = REPO.parent / "PI_Video_Audit_20261119"
TRACKED = REPO / "results/long/train43_bd/video-audit-20261119"
TEMPLATES = REPO / "templates"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def key(row):
    return row["training_seed"], row["policy_seed"], row["group"], row["task_id"], row["initial_state"]


def table(headers, rows):
    return "\n".join(["| " + " | ".join(map(str, headers)) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |",
                      *["| " + " | ".join(map(str, row)) + " |" for row in rows]])


def html_table(headers, rows):
    return "<table><thead><tr>" + "".join(f"<th>{escape(str(h))}</th>" for h in headers) + "</tr></thead><tbody>" + "".join(
        "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>" for row in rows
    ) + "</tbody></table>"


def main():
    labels = read_json(TEMPLATES / "failure_audit_labels.json")
    catalog = read_json(OUTPUT / "rollout-catalog.json")
    videos = read_json(OUTPUT / "video-index.json")
    evidence = read_json(OUTPUT / "failure-evidence-index.json")
    annotations = read_json(OUTPUT / "failure-annotations.partial.json")
    references = read_json(OUTPUT / "comparison-evidence-index.json")
    reference_notes = read_json(OUTPUT / "reference-annotations.json")
    rows_by_key = {key(row): row for row in catalog}
    video_by_key = {key(row): row for row in videos}
    annotations_by_case = {row["case"]: row for row in annotations}
    assert len(catalog) == len(rows_by_key) == 4000
    assert len(evidence) == len(annotations) == len(annotations_by_case) == 110
    assert set(annotations_by_case) == set(range(110))
    assert {r["case"] for r in reference_notes} == {r["case"] for r in references}
    assert len(reference_notes) == len(references) == 53
    assert Counter(row["group"] for row in evidence) == {"B": 53, "D": 57}
    assert len({key(row) for row in videos}) == len(videos) == 540
    for row in videos:
        path = (OUTPUT / row["video"]).resolve()
        assert path.is_relative_to(OUTPUT.resolve()) and path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]

    category_counts = defaultdict(Counter)
    exclusive_counts = defaultdict(Counter)
    cases = []
    for row in evidence:
        note = annotations_by_case[row["case"]]
        assert row["training_seed"] == 43 and not row["success"]
        assert row["decoded_frames"] == row["steps"] == 520
        assert len(row["review_frames"]) == 53
        assert note["notes"] and note["primary"] in labels["categories"]
        assert note["confidence"] in ("high", "medium")
        assert note["frames"] and all(frame in row["review_frames"] for frame in note["frames"])
        assert (OUTPUT / row["sheet"]).is_file()
        category_counts[note["primary"]][row["group"]] += 1
        partners = []
        for training_seed, group in ((42, "B"), (42, "D"), (43, "B"), (43, "D")):
            target = training_seed, row["policy_seed"], group, row["task_id"], row["initial_state"]
            other = video_by_key[target]
            partners.append({name: other[name] for name in (
                "training_seed", "group", "success", "steps", "video", "sha256")})
        other_group = "D" if row["group"] == "B" else "B"
        other = rows_by_key[(43, row["policy_seed"], other_group, row["task_id"], row["initial_state"])]
        if other["success"]:
            exclusive_counts[row["group"]][note["primary"]] += 1
        cases.append({**{name: row[name] for name in (
            "case", "training_seed", "policy_seed", "group", "task_id", "task", "initial_state",
            "steps", "decoded_frames", "review_frames", "sheet", "video", "sha256")},
            **note, "category": labels["categories"][note["primary"]],
            "recommendation": labels["recommendations"][note["primary"]],
            "counterpart_success": other["success"], "partners": partners})

    task_rows = []
    task_stats = []
    for task_id in range(10):
        counts = {(seed, group): sum(r["success"] for r in catalog if r["training_seed"] == seed
                                  and r["group"] == group and r["task_id"] == task_id)
                  for seed in (42, 43) for group in ("B", "D")}
        old_effect = counts[42, "D"] - counts[42, "B"]
        new_effect = counts[43, "D"] - counts[43, "B"]
        task_rows.append([task_id, labels["tasks"][str(task_id)], *[counts[seed, group]
                          for seed, group in ((42, "B"), (42, "D"), (43, "B"), (43, "D"))],
                          f"{old_effect:+d}", f"{new_effect:+d}", f"{new_effect - old_effect:+d}"])
        task_stats.append({"task_id": task_id, "name": labels["tasks"][str(task_id)],
                           "B42": counts[42, "B"], "D42": counts[42, "D"],
                           "B43": counts[43, "B"], "D43": counts[43, "D"],
                           "effect42_successes": old_effect, "effect43_successes": new_effect,
                           "effect_change_successes": new_effect - old_effect})
    assert sum(row["effect_change_successes"] for row in task_stats) == -19
    assert sum(row["effect_change_successes"] for row in task_stats if row["task_id"] in (3, 6)) == -15

    category_rows = [[labels["categories"][name], count["B"], count["D"], sum(count.values())]
                     for name, count in category_counts.items()]
    group_counts = {group: sum(r["success"] for r in catalog if r["training_seed"] == 43 and r["group"] == group)
                    for group in ("B", "D")}
    assert group_counts == {"B": 947, "D": 943}
    summary = {
        "status": "validated", "date": "2026-11-19", "mode": "offline",
        "current_failure_videos_reviewed": 110, "current_failure_decoded_frames": 57200,
        "review_method": "Manual temporal review of 53 indexed frames per current failure; 53 matched reference videos reviewed using temporal sheets.",
        "continuous_full_frame_playback_claimed": False,
        "reference_videos_reviewed": len(references), "verified_local_video_files": len(videos),
        "category_counts": {name: {"B": count["B"], "D": count["D"], "total": sum(count.values())}
                            for name, count in category_counts.items()},
        "exclusive_failure_counts": {group: dict(counts) for group, counts in exclusive_counts.items()},
        "late_progress_secondary_flag": sum("late_progress" in row.get("secondary", []) for row in cases),
        "task_results": task_stats,
        "termination": {"rule": "520 action steps", "failure_count": 110, "wall_clock_timeout": False},
        "training_seed_effects_pp": {"42": 1.5, "43": -0.4},
        "effect_change_successes": -19, "drawer_and_pudding_change_successes": -15,
        "unconfirmed": ["Exact simulator success subpredicates", "Contact and joint states",
                        "Separate effects of training RNG components", "Isolated PE effect at training seed 43"],
    }
    paired = read_json(REPO / "results/long/train43_bd/paired-training-verification.json")
    assert paired["status"] == "passed" and paired["identical_initial_adapters"] and paired["identical_sample_order"]
    summary["paired_training_verification"] = {name: paired[name] for name in (
        "status", "paired_steps", "identical_initial_adapters", "identical_sample_order", "sample_positions_different_from_seed42")}

    replacements = {
        "@@CATEGORY_TABLE@@": table(labels["category_headers"], category_rows),
        "@@TASK_TABLE@@": table(labels["task_headers"], task_rows),
    }
    report = (TEMPLATES / "failure_audit_report.md").read_text(encoding="utf-8")
    for token, value in replacements.items():
        report = report.replace(token, value)
    assert "@@" not in report

    ledger = [labels["ledger_title"], "", labels["ledger_intro"], ""]
    ledger_rows = []
    cards = []
    for row in cases:
        number = f"{row['case']:03d}"
        model = f"{row['group']}/p{row['policy_seed']}/t{row['task_id']:02d}/i{row['initial_state']:02d}"
        partners = "; ".join(f"{r['group']}{r['training_seed']}: " +
                    (labels["success"] if r["success"] else labels["failure"]) + f" ({r['steps']})" for r in row["partners"])
        ledger_rows.append([number, model, row["category"], ", ".join(map(str, row["frames"])),
                            labels["confidence"][row["confidence"]], row["notes"], row["recommendation"],
                            partners, f"[{labels['video']}]({row['video']}) / [{labels['sheet']}]({row['sheet']})"])
        video_cards = []
        for partner in row["partners"]:
            title = f"{partner['group']} | train{partner['training_seed']} | " + (
                labels["success"] if partner["success"] else labels["failure"]) + f" | {partner['steps']} steps"
            current = partner["training_seed"] == 43 and partner["group"] == row["group"]
            video_cards.append(f'<figure><figcaption>{escape(title)}</figcaption><video controls preload="none" '
                               f'data-current="{str(current).lower()}" src="{escape(partner["video"])}" '
                               f'aria-label="{escape(title)}"></video></figure>')
        buttons = " ".join(f'<button type="button" data-frame="{frame}">f{frame:03d}</button>' for frame in row["frames"])
        cards.append(f'<details data-case="{row["case"]}" data-group="{row["group"]}" data-task="{row["task_id"]}" '
                     f'data-category="{row["primary"]}"><summary>#{number} {escape(model)} | {escape(row["category"])}</summary>'
                     f'<p>{escape(row["task"])}</p><p>{escape(row["notes"])}</p>'
                     f'<p>{escape(labels["confidence_label"])}: {escape(labels["confidence"][row["confidence"]])}</p>'
                     f'<p>{escape(row["recommendation"])}</p><p>{escape(labels["keyframes"])}: {buttons}</p>'
                     f'<div class="videos">{"".join(video_cards)}</div>'
                     f'<p><a href="{escape(row["sheet"])}">{escape(labels["full_sheet"])}</a></p></details>')
    ledger.append(table(labels["ledger_headers"], ledger_rows))
    reference_ledger = [labels["reference_title"], ""]
    note_by_reference = {row["case"]: row for row in reference_notes}
    reference_ledger.append(table(labels["reference_headers"], [[
        row["case"], f"train{row['training_seed']}/{row['group']}/p{row['policy_seed']}/t{row['task_id']}/i{row['initial_state']}",
        labels["success"] if row["success"] else labels["failure"], row["steps"],
        note_by_reference[row["case"]]["notes"],
        f"[{labels['video']}]({row['video']}) / [{labels['sheet']}]({row['sheet']})"
    ] for row in references]))
    page = (TEMPLATES / "failure_audit_viewer.html").read_text(encoding="utf-8")
    page = page.replace("@@CATEGORY_TABLE@@", html_table(labels["category_headers"], category_rows))
    page = page.replace("@@TASK_TABLE@@", html_table(labels["task_headers"], task_rows))
    page = page.replace("@@CASE_CARDS@@", "\n".join(cards))
    page = page.replace("@@CATEGORY_OPTIONS@@", "".join(f'<option value="{name}">{escape(value)}</option>'
                                                        for name, value in labels["categories"].items()))
    page = page.replace("@@TASK_OPTIONS@@", "".join(f'<option value="{name}">{name}: {escape(value)}</option>'
                                                    for name, value in labels["tasks"].items()))
    assert "@@" not in page

    documents = {"REPORT.md": report, "逐条失败分析.md": "\n".join(ledger) + "\n",
                 "配对参考分析.md": "\n".join(reference_ledger) + "\n", "index.html": page,
                 "audit-summary.json": json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                 "failure-analysis.json": json.dumps(cases, ensure_ascii=False, indent=2) + "\n"}
    TRACKED.mkdir(parents=True, exist_ok=True)
    media_prefix = "../../../../../PI_Video_Audit_20261119/"
    for name, content in documents.items():
        (OUTPUT / name).write_text(content, encoding="utf-8")
        if name == "index.html":
            continue
        if name.endswith(".md"):
            for prefix in ("videos/", "frames/"):
                content = content.replace("](" + prefix, "](" + media_prefix + prefix)
            content = content.replace("](index.html)", "](" + media_prefix + "index.html)")
        (TRACKED / name).write_text(content, encoding="utf-8")
    print(json.dumps({"status": "validated", "reviewed_failures": len(cases),
                      "reviewed_references": len(references), "verified_video_sha256": len(videos),
                      "output": str(OUTPUT), "tracked": str(TRACKED)}))


if __name__ == "__main__":
    main()
