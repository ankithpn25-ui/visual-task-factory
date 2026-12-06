import os
import json
from PIL import Image


def recompute_ground_truth(task: dict) -> str:
    data = task["underlying_data"]
    if task["reasoning_type"] == "temporal_delta_comparison":
        drops = {k: v[1] - v[2] for k, v in data.items()}
        best = max(drops, key=drops.get)
        return f"{best}, {drops[best]}"
    elif task["reasoning_type"] == "multi_step_aggregation":
        totals = {k: sum(v) for k, v in data.items()}
        best = max(totals, key=totals.get)
        return f"{best}, {totals[best]}"
    raise ValueError(f"Unknown reasoning_type: {task['reasoning_type']}")


def validate_dataset(output_dir: str = "sample_outputs") -> dict:
    tasks_file = os.path.join(output_dir, "tasks.json")
    with open(tasks_file, "r", encoding="utf-8") as f:
        tasks = json.load(f)

    results = []
    passed = 0
    for t in tasks:
        img_full = os.path.join(output_dir, t["image_path"])
        img_ok = os.path.exists(img_full)
        resolution = None
        if img_ok:
            with Image.open(img_full) as im:
                resolution = im.size
                img_ok = im.size[0] >= 800 and im.size[1] >= 500

        expected = recompute_ground_truth(t)
        math_ok = expected == t["ground_truth_answer"]
        status = "PASS" if (img_ok and math_ok) else "FAIL"
        if status == "PASS":
            passed += 1

        results.append({
            "task_id": t["task_id"],
            "image_exists_and_valid_res": img_ok,
            "resolution": resolution,
            "independent_math_verified": math_ok,
            "status": status,
        })

    report = {
        "total_tasks": len(tasks),
        "passed": passed,
        "failed": len(tasks) - passed,
        "pass_rate": round(passed / max(len(tasks), 1), 4),
        "details": results,
    }
    report_path = os.path.join(output_dir, "validation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Validation complete: {passed}/{len(tasks)} passed -> {report_path}")
    return report


if __name__ == "__main__":
    validate_dataset()
