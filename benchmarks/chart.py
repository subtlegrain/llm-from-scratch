"""Draw docs/cache.svg from the measured times: uv run python benchmarks/chart.py data/stories"""

import json
import sys
from pathlib import Path

rows = json.loads((Path(sys.argv[1]) / "speed.json").read_text())["cache"]
W, H, LEFT, BOTTOM = 640, 330, 54, 44
top = max(r["no cache"] for r in rows) * 1.08
wide = max(r["tokens"] for r in rows)


def x(tokens: float) -> float:
    return round(LEFT + tokens / wide * (W - LEFT - 120), 1)


def y(seconds: float) -> float:
    return round(H - BOTTOM - seconds / top * (H - BOTTOM - 20), 1)


parts = [
    f'<rect width="{W}" height="{H}" fill="#fff"/>',
    f'<path d="M{LEFT} 14V{H - BOTTOM}H{W - 110}" fill="none" stroke="#999"/>',
    f'<text x="{LEFT}" y="{H - 6}">Tokens written</text><text x="{LEFT + 8}" y="24">Seconds</text>',
]
for r in rows:
    spot = f'x="{x(r["tokens"])}" y="{H - BOTTOM + 20}"'
    parts.append(f'<text {spot} text-anchor="middle">{r["tokens"]}</text>')
for name, word, color in (("no cache", "Without", "#b3193b"), ("cache", "With", "#2f7a50")):
    line = " ".join(f"{x(r['tokens'])},{y(r[name])}" for r in rows)
    parts.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="3"/>')
    end = rows[-1]
    spot = f'x="{x(end["tokens"]) + 10}" y="{y(end[name]) + 5}"'
    parts.append(f'<text {spot} fill="{color}" font-weight="600">{word}: {end[name]:.1f} s</text>')
head = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
head += 'font-family="sans-serif" font-size="14" fill="#333">'
Path("docs/cache.svg").write_text(head + "".join(parts) + "</svg>\n")
