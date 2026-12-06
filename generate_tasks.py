import os
import json
import random
import numpy as np
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

QUARTERS = ["Q1", "Q2", "Q3", "Q4"]
SERIES_NAMES = ["Alpha Core", "Beta Cloud", "Gamma Edge"]
COLORS = ["#1f77b4", "#d62728", "#2ca02c"]


def generate_task(task_id: int, output_dir: str) -> dict:
    img_dir = os.path.join(output_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    img_filename = f"chart_{task_id:03d}.png"
    img_path = os.path.join(img_dir, img_filename)

    # Generate distinct deterministic integer series (values 20..95)
    data = {}
    for name in SERIES_NAMES:
        vals = np.random.randint(25, 95, size=4).tolist()
        data[name] = vals

    # Alternate between two deterministic visual reasoning question families
    q_type = task_id % 2
    if q_type == 0:
        # Family A: Maximum single-quarter drop (Q2 -> Q3)
        drops = {name: data[name][1] - data[name][2] for name in SERIES_NAMES}
        target_series = max(drops, key=drops.get)
        target_val = drops[target_series]
        question = (
            "Which metric series experienced the largest numerical decrease from Q2 to Q3, "
            "and by how many units did it decrease? Answer as '<Series>, <Units>'."
        )
        answer = f"{target_series}, {target_val}"
        reasoning_type = "temporal_delta_comparison"
    else:
        # Family B: Highest cumulative sum across all 4 quarters
        totals = {name: sum(data[name]) for name in SERIES_NAMES}
        target_series = max(totals, key=totals.get)
        target_val = totals[target_series]
        question = (
            "Which metric series has the highest cumulative total across Q1 through Q4, "
            "and what is that exact sum? Answer as '<Series>, <Sum>'."
        )
        answer = f"{target_series}, {target_val}"
        reasoning_type = "multi_step_aggregation"

    # Render clean, high-contrast chart with direct data labels
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    x = np.arange(len(QUARTERS))
    for idx, name in enumerate(SERIES_NAMES):
        y = data[name]
        ax.plot(x, y, marker="o", linewidth=2.2, color=COLORS[idx], label=name)
        for xi, yi in zip(x, y):
            offset = 2.5 if idx % 2 == 0 else -4.5
            ax.annotate(
                str(yi),
                (xi, yi),
                textcoords="offset points",
                xytext=(0, offset * 2),
                ha="center",
                fontsize=9,
                fontweight="bold",
                color=COLORS[idx],
            )

    ax.set_title(f"Quarterly Telemetry Benchmark #{task_id:03d}", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(QUARTERS, fontsize=10)
    ax.set_ylabel("Normalized Index Units", fontsize=10)
    ax.set_ylim(0, 115)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(img_path)
    plt.close(fig)

    return {
        "task_id": f"vtf_{task_id:03d}",
        "image_path": f"images/{img_filename}",
        "reasoning_type": reasoning_type,
        "question": question,
        "ground_truth_answer": answer,
        "underlying_data": data,
    }


def main(num_tasks: int = 10, output_dir: str = "sample_outputs"):
    os.makedirs(output_dir, exist_ok=True)
    tasks = [generate_task(i + 1, output_dir) for i in range(num_tasks)]
    out_json = os.path.join(output_dir, "tasks.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=2)
    print(f"Generated {len(tasks)} visual tasks in {out_json}")


if __name__ == "__main__":
    main()
