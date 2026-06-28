import json
import statistics
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PATH = "/mnt/c/Users/bansal/Documents/Hackathon/slack_features.json"


def collect_estimated_times(node, out):
    """Recursively walk the nested feature/subtask tree collecting estimated_time."""
    if isinstance(node, dict):
        if "estimated_time" in node and isinstance(node["estimated_time"], (int, float)):
            out.append(node["estimated_time"])
        for v in node.values():
            collect_estimated_times(v, out)
    elif isinstance(node, list):
        for item in node:
            collect_estimated_times(item, out)


with open(PATH) as f:
    data = json.load(f)

raw_times = []
collect_estimated_times(data, raw_times)

# --- Step 1: remove outliers from the ORIGINAL distribution (Tukey/IQR fences) ---
qs = statistics.quantiles(raw_times, n=4, method="inclusive")
q1, q3 = qs[0], qs[2]
iqr = q3 - q1
fence_lo = q1 - 1.5 * iqr
fence_hi = q3 + 1.5 * iqr
clean = [x for x in raw_times if fence_lo <= x <= fence_hi]
removed = len(raw_times) - len(clean)

print(f"raw count  : {len(raw_times)}  (range {min(raw_times)} -> {max(raw_times)})")
print(f"Q1 / Q3    : {q1} / {q3}  (IQR {iqr})")
print(f"keep fences: {fence_lo} -> {fence_hi}")
print(f"outliers   : removed {removed}, kept {len(clean)} (range {min(clean)} -> {max(clean)})")

# --- Step 2: no normalization; keep cleaned raw hours ---
times = clean

print(f"count      : {len(times)}")
print(f"min / max  : {min(times)} / {max(times)}")
print(f"mean       : {statistics.mean(times):.2f}")
print(f"median     : {statistics.median(times)}")
print(f"stdev      : {statistics.pstdev(times):.2f}")
print(f"sum (total): {sum(times)}")

counts = Counter(round(t, 2) for t in times)

# Cleaned raw hours -> 10 equal-width buckets across the data range.
fig, ax = plt.subplots(figsize=(11, 6))
counts_n, bin_edges, _ = ax.hist(times, bins=10, rwidth=0.9,
                                 color="#4A154B", edgecolor="white")

mean_v = statistics.mean(times)
median_v = statistics.median(times)
ax.axvline(mean_v, color="#E01E5A", linestyle="--", linewidth=1.5,
           label=f"mean = {mean_v:.1f}h")
ax.axvline(median_v, color="#2EB67D", linestyle="--", linewidth=1.5,
           label=f"median = {median_v:.0f}h")

ax.set_title(f"Distribution of Estimated Times, outliers removed, 10 buckets (n = {len(times)})", fontsize=13)
ax.set_xlabel("Estimated time (hours)")
ax.set_ylabel("Number of subtasks")
ax.set_xticks([round(e, 1) for e in bin_edges])
ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()
out_path = "/mnt/c/Users/bansal/Documents/Hackathon/estimated_times_clean_10buckets.png"
fig.savefig(out_path, dpi=130)
print(f"\nsaved: {out_path}")

print("\nvalue : count")
for v in sorted(counts):
    print(f"{v:>5} : {counts[v]}")
