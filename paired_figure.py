"""Render the matched half-budget comparison and the reads to 80%."""
import json
from pathlib import Path
from xml.sax.saxutils import escape

data = json.loads(Path("paired.json").read_text())
data.update(json.loads(Path("holdout.json").read_text()))
out = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="508" viewBox="0 0 1040 508" role="img">',
    '<title>Marked ink coverage on six scroll segments with the 5% discovery gate</title>',
    '<rect width="1040" height="508" fill="#fbfaf6"/>',
    '<g font-family="Arial, sans-serif">',
]


def label(x, y, text, size=16, fill="#24383d", weight=400, anchor="start"):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
               f'fill="{fill}" text-anchor="{anchor}">{escape(text)}</text>')


def pos(pct):
    return 183 + 20 * (pct - 70)


old, new = "#93421d", "#006659"
label(32, 44, "How much marked ink reaches a crop interior?", 26, weight=700)
label(32, 75, "5% discovery gate   /   256 × 256 crops   /   192 × 192 interiors", 16)
label(32, 119, "Segment", weight=700)
label(183, 119, "Ink reached with half the crops", weight=700)
label(729, 119, "Crops to reach 80% of ink", weight=700)
label(733, 148, "Greedy", 15, old, 700)
label(828, 148, "Phase first", 15, new, 700)
label(952, 148, "Saved", 15, weight=700)
out.append('<rect x="20" y="402" width="1000" height="54" rx="7" fill="#e1f1ed"/>')
for x in range(70, 91, 5):
    label(pos(x), 148, f"{x}%", 14, anchor="middle")
    out.append(f'<path d="M{pos(x)} 158V448" stroke="#d6d8d3"/>')
for j, (name, row) in enumerate(data.items()):
    y = 184 + 47 * j + (9 if name == "1667" else 0)
    r = row["filtered"]
    a, b = r["greedy"][3], r["hybrid"][3]
    ca, cb = int(r["greedy"][4]), int(r["hybrid"][4])
    label(32, y + 6, {"phercparis4":"Paris 4", "1667":"1667 *"}.get(name, name), 17, weight=700)
    out.append(f'<path d="M{pos(a)} {y} H{pos(b)}" stroke="#a5b9b3" stroke-width="4"/>')
    for value, color, offset, align in [(a, old, -12, "end"), (b, new, 12, "start")]:
        out.append(f'<circle cx="{pos(value)}" cy="{y}" r="6" fill="{color}"/>')
        label(pos(value) + offset, y+5, f"{value:.2f}%", 15, color, 700, align)
    label(761, y+6, f"{ca:,}", 17, old, 700, "middle")
    label(865, y+6, f"{cb:,}", 17, new, 700, "middle")
    label(974, y+6, f"{ca-cb:,}", 17, weight=700, anchor="middle")
label(32, 486, "* Segment 1667 was added after fixing the schedule. Counts measure coverage, not recognition accuracy.", 15)
out.append("</g></svg>")
Path("paired.svg").write_text("\n".join(out) + "\n", encoding="utf8")
