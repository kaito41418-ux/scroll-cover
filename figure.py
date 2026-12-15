"""Render the two matched experiments as a standalone SVG."""

import json
from pathlib import Path

lines = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="448" viewBox="0 0 1020 448" role="img" aria-label="Ink coverage at half the crop budget on five papyrus segments">',
    '<rect width="1020" height="448" fill="#fffdf7"/>',
    '<g font-family="Arial,sans-serif" fill="#24383d">',
]


def label(x, y, text, size=15, w=400, anchor="start"):
    lines.append(
        f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" text-anchor="{anchor}">{text}</text>'
    )


def dot(x, y, color):
    lines.append(f'<circle cx="{x:.2f}" cy="{y}" r="5" fill="{color}"/>')


label(26, 38, "Ink reached with half the crops", 24, 700)
label(
    26,
    65,
    "Share of reachable positive pixels inside the central 192 × 192 area of each 256 × 256 crop",
    16,
)
for x, color, name in [
    (34, "#7c8898", "Random · 32 runs"),
    (217, "#c16d24", "Phase"),
    (321, "#006d65", "Greedy cover"),
]:
    dot(x, 94, color)
    label(x + 12, 99, name)
for panel, stem in enumerate(["results", "filtered"]):
    d = json.loads(Path(stem + ".json").read_text())
    x0 = 173 + panel * 430
    label(
        x0,
        144,
        ["Mask only · 11,170 crops", "5% label gate · 5,416 crops"][panel],
        17,
        700,
    )
    for tick in [70, 75, 80, 85, 90]:
        x = x0 + 14 * (tick - 70)
        lines.append(f'<path d="M{x} 164 V375" stroke="#d9dfde"/>')
        label(x, 397, str(tick) + "%", 13, 400, "middle")
    for i, (name, row) in enumerate(d.items()):
        y = 184 + 43 * i
        if panel == 0:
            label(26, y + 5, name)
        vals = [row[k]["positive32"][1] for k in ("random", "phase", "cover")]
        xs = [x0 + 14 * (v - 70) for v in vals]
        lines.append(
            f'<path d="M{xs[0]} {y} H{xs[2]}" stroke="#adb9b7" stroke-width="2"/>'
        )
        for x, color, offset in zip(xs, ["#7c8898", "#c16d24", "#006d65"], [0, -4, 4]):
            dot(x, y + offset, color)
        label(x0 + 316, y + 5, f"+{vals[2] - vals[0]:.1f} pp", 15, 700)
label(
    26,
    430,
    "Differences are relative to random sampling. These are mask measurements, not recognition scores.",
    14,
)
Path("coverage.svg").write_text(
    "\n".join(lines + ["</g></svg>"]) + "\n", encoding="utf8"
)
