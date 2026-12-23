"""Render the repository banner and the interactive plot from recorded trials."""
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"


def generate():
    report = ROOT / "results/1.0.0/homing/report.html"
    data = json.loads(re.search(r'id="data">(.*?)</script>', report.read_text(encoding="utf8"), re.S)[1])
    trials = data["trials"]
    assert len(data["frames"]) == 192 and len(trials) == 48
    assert all(t["trained"] == t["arrived"] for t in trials)
    ASSETS.mkdir(parents=True, exist_ok=True)
    routes = []
    for t in trials:
        # With empty memory the controller flies straight, so endpoints suffice.
        points = t["path"] if t["trained"] else t["path"][::t["steps"]]
        routes.append([t["trained"], t["start"], t["tangent"], t["steps"],
                       [[round(x, 4), round(y, 4)] for x, y in points]])
    compact = json.dumps(dict(routes=routes, radius=data["nestRadius"]), separators=(",", ":"))
    (ASSETS / "trials.js").write_text("const homing = " + compact + ";\n", encoding="utf8")
    svg = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 320" width="1120" height="320" role="img" aria-labelledby="title desc">
<title id="title">MushroomNet</title>
<desc id="desc">Sparse associative memory for online learning. The lines show 24 recorded homing trajectories approaching the nest.</desc>
<defs><pattern id="dots" width="22" height="22" patternUnits="userSpaceOnUse"><circle cx="1" cy="1" r="1" fill="#3b5751"/></pattern></defs>
<rect width="1120" height="320" rx="18" fill="#102e2b"/>
<rect x="610" width="505" height="320" fill="url(#dots)"/>
<g font-family="Verdana,Arial,sans-serif">
<text x="54" y="67" font-family="monospace" font-size="15" letter-spacing="2.5" fill="#bceca9">C++17  /  PYTHON  /  PYTORCH</text>
<text x="48" y="157" fill="#fffdf3" font-size="72" letter-spacing="-3" font-weight="700">MushroomNet</text>
<text x="54" y="209" fill="#d4e6de" font-size="25">Sparse associative memory for online learning</text>
<circle cx="61" cy="264" r="6" fill="#ffb778"/><text x="80" y="270" font-size="17" fill="#d4e6de">Digits · 146.5 KiB model · 42.5 µs median · 92.13% top-1</text>
</g><g transform="translate(861 160)" fill="none">''']
    for r in (42, 84, 126, 168, 210):
        svg.append(f'<circle r="{r}" stroke="#43635e" stroke-dasharray="3 6"/>')
    for i, (trained, start, _, _, points) in enumerate(routes):
        if not trained:
            continue
        coords = " ".join(f"{x*42:.1f},{y*42:.1f}" for x, y in points)
        color = "#ffb778" if i == 10 else "#a7ebc0"
        svg.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="2.4" opacity=".89"/>')
    for i in range(12):
        a = i * math.tau / 12
        svg.append(f'<circle cx="{126*math.cos(a):.1f}" cy="{126*math.sin(a):.1f}" r="4.5" fill="#fffdf3"/>')
    svg.append('<circle r="18" fill="#ffb778"/><circle r="7" fill="#102e2b"/></g></svg>')
    (ASSETS / "homing.svg").write_text("\n".join(svg)+"\n", encoding="utf8")


if __name__ == "__main__":
    generate()
