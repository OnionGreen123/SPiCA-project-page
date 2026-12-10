"""Render website figures from the recorded counts and original saved PNGs.

Run with Python, NumPy and Pillow. Both scales use the paper's RGB RMS metric
and palette. The narrower scale reveals structure within the bottle example.
"""
from pathlib import Path
import hashlib
import json
import math

import numpy as np
from PIL import Image

ASSETS = Path(__file__).resolve().parents[1] / "docs" / "assets"
PALETTE = np.array([[0, 0, 4], [81, 18, 124], [183, 55, 121],
                    [251, 136, 97], [252, 253, 191]], dtype=float)
VMAX = 100.0
DETAIL_MAX = 2.0


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_heatmap(heat, limit, path):
    stops = np.linspace(0, limit, len(PALETTE))
    colors = np.stack([np.interp(heat, stops, channel) for channel in PALETTE.T], axis=-1)
    Image.fromarray(colors.round().astype(np.uint8)).save(path)


def main():
    content = json.loads((ASSETS / "content-provenance.json").read_text("utf-8"))
    inputs = content["input_comparison"]
    images = []
    for role in ("clean", "spica"):
        path = ASSETS / inputs[role]["file"]
        if sha256(path) != inputs[role]["sha256"]:
            raise ValueError(f"Unexpected source PNG: {path.name}")
        images.append(np.asarray(Image.open(path).convert("RGB"), dtype=np.float64))
    if images[0].shape != images[1].shape:
        raise ValueError("Input dimensions differ")
    delta = (images[1] - images[0]) / 255.0
    heat = 100 * np.sqrt(np.mean(delta ** 2, axis=2))
    # No per-image contrast normalization, smoothing, resizing or alignment.
    heatmap_path = ASSETS / "observation-heatmap.png"
    detail_path = ASSETS / "observation-heatmap-detail.png"
    save_heatmap(heat, VMAX, heatmap_path)
    save_heatmap(heat, DETAIL_MAX, detail_path)
    heatmap = {
        "case_id": inputs["case_id"],
        "inputs": {role: inputs[role] for role in ("clean", "spica")},
        "formula": "100 * sqrt(mean_channels(((spica - clean) / 255) ** 2))",
        "units": "percent of full RGB range",
        "scale": {"kind": "linear", "min": 0, "max": VMAX,
                  "rgb_anchors": PALETTE.astype(int).tolist()},
        "processing": "Original saved PNG pixels; no alignment, resizing or smoothing.",
        "global_rms_percent": float(100 * np.sqrt(np.mean(delta ** 2))),
        "max_pixel_rms_percent": float(heat.max()),
        "pixels_above_scale": int(np.count_nonzero(heat > VMAX)),
        "width": images[0].shape[1], "height": images[0].shape[0],
        "output": {"file": heatmap_path.name, "sha256": sha256(heatmap_path)},
        "detail_view": {
            "linear_range_percent": [0, DETAIL_MAX],
            "pixels_above_scale": int(np.count_nonzero(heat > DETAIL_MAX)),
            "output": {"file": detail_path.name, "sha256": sha256(detail_path)},
        },
    }
    (ASSETS / "observation-heatmap.json").write_text(
        json.dumps(heatmap, indent=2) + "\n", encoding="utf-8")

    cohort = content["benchmark"]["manipulation"]
    categories = [("item_selection", "Item selection", "#2459ce"),
                  ("arm_swap", "Arm swap", "#527fcc"),
                  ("minor_operation", "Minor operation", "#5e728f")]
    total = sum(cohort[key] for key, _, _ in categories)
    if total != cohort["scenes"]:
        raise ValueError("Category counts do not add up to the cohort")
    description = ", ".join(f"{cohort[key]} {label.lower()}" for key, label, _ in categories)
    pieces = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 240" role="img" aria-labelledby="title desc">',
              '<title id="title">Robotic manipulation categories</title>',
              f'<desc id="desc">{description}; {total} scenes total.</desc>']
    start = -math.pi / 2
    for key, label, color in categories:
        count = cohort[key]
        percent = f"{100 * count / total:.1f}%"
        end = start + 2 * math.pi * count / total
        x1, y1 = 120 + 112 * math.cos(start), 120 + 112 * math.sin(start)
        x2, y2 = 120 + 112 * math.cos(end), 120 + 112 * math.sin(end)
        mid = (start + end) / 2
        tx, ty = 120 + 64 * math.cos(mid), 120 + 64 * math.sin(mid)
        pieces.append(f'<path d="M120 120 L{x1:.6f} {y1:.6f} A112 112 0 {int(end-start > math.pi)} 1 {x2:.6f} {y2:.6f} Z" fill="{color}"><title>{label}: {count} ({percent})</title></path>')
        pieces.append(f'<text x="{tx:.3f}" y="{ty:.3f}" dy=".35em" text-anchor="middle" fill="white" font-family="Arial,sans-serif" font-size="21" font-weight="700">{percent}</text>')
        start = end
    pieces.append('</svg>')
    (ASSETS / "manipulation-pie.svg").write_text("\n".join(pieces) + "\n", encoding="utf-8")
    print(json.dumps({"heatmap": heatmap, "pie_total": total}, indent=2))


if __name__ == "__main__":
    main()
