"""Draw the probe that beat an observer told the answer, for the website.

    python tools/site_chart.py     # reads results/summary.json, writes docs/site-probe.svg
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
d = json.loads((ROOT / "results/summary.json").read_text())["sizes"]["5m"]["xray"]["decisions"]["vanish"]
probe, told, model, D = d["read_first"], d["ideal_first"], d["head_first"], d["D"]
assert all(p > t for p, t in zip(probe, told)) and len(D) == 11

W, H, L, R, T, B = 640, 500, 70, 24, 58, 66
fx = lambda v: L + (W - L - R) * v / 50
fy = lambda v: H - B - (H - T - B) * (v - 0.4) / 0.45
out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
       'aria-label="Share of pairs judged correctly on the first frame that differs, by frames hidden" '
       'font-family="Georgia, \'Times New Roman\', serif" fill="#1a1a1a" font-size="21">', f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
       '<text x="24" y="30" font-size="22">Share of clip pairs judged correctly</text>']
for v in (0.4, 0.5, 0.6, 0.7, 0.8):
    out.append(f'<path d="M{L} {fy(v):.1f} H{W - R}" stroke="{"#8a8a8a" if v == 0.5 else "#dddddd"}" stroke-width="{2 if v == 0.5 else 1}"/>'
               f'<text x="{L - 10}" y="{fy(v) + 7:.1f}" text-anchor="end">{v}</text>')
for v in (10, 20, 30, 40, 50):
    out.append(f'<text x="{fx(v):.1f}" y="{H - B + 28}" text-anchor="{"end" if v == 50 else "middle"}">{v}</text>')
out.append(f'<text x="{(L + W - R) / 2}" y="{H - 8}" text-anchor="middle">frames the ball was hidden</text>')
for ys, colour, shape in ((model, "#0072B2", "circle"), (told, "#1a1a1a", "square"), (probe, "#D55E00", "cross")):
    out.append('<path d="M' + " L".join(f"{fx(x):.1f} {fy(y):.1f}" for x, y in zip(D, ys)) + f'" fill="none" stroke="{colour}" stroke-width="3"/>')
    for x, y in zip(D, ys):
        x, y = fx(x), fy(y)
        out.append({"circle": f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="#ffffff" stroke="{colour}" stroke-width="3"/>',
                    "square": f'<rect x="{x - 6:.1f}" y="{y - 6:.1f}" width="12" height="12" fill="{colour}"/>',
                    "cross": f'<path d="M{x - 7:.1f} {y - 7:.1f} l14 14 m0 -14 l-14 14" stroke="{colour}" stroke-width="4"/>'}[shape])
out += [f'<text x="{fx(16):.0f}" y="{fy(0.775):.0f}" fill="#D55E00">my probe of its state</text>',
        f'<text x="{fx(29.5):.0f}" y="{fy(0.655):.0f}">told the answer</text>',
        f'<text x="{fx(3):.0f}" y="{fy(0.535):.0f}" fill="#0072B2">the model</text>',
        f'<text x="{fx(3):.0f}" y="{fy(0.475):.0f}" fill="#666666">chance</text>', "</svg>"]
(ROOT / "docs/site-probe.svg").write_text("\n".join(out) + "\n")
