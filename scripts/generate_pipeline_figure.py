"""Generate a clean paper-style FedVGA pipeline architecture figure.

The layout uses straight orthogonal arrows and compact modules so it reads like
a journal architecture schematic rather than a decorative illustration.

Outputs:
    figures/fedvga_pipeline.pdf
    figures/fedvga_pipeline.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches
from PIL import Image, ImageDraw, ImageEnhance


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
FIGURE_DIR = PROJECT_ROOT / "figures"
IEEE_TWO_COLUMN_WIDTH_IN = 7.16
PNG_DPI = 600

COLORS = {
    "ink": "#24313a",
    "muted": "#65717a",
    "line": "#6f7f89",
    "light_line": "#cfd8df",
    "blue": "#4f83a8",
    "blue_light": "#edf5fb",
    "gold": "#9b8350",
    "gold_light": "#fbf6e6",
    "green": "#5f9a6e",
    "green_light": "#edf7ef",
    "rose": "#9d6680",
    "rose_light": "#f8eef3",
    "gray": "#888888",
    "gray_light": "#f5f5f5",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
})


def ensure_output_dir() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def first_image_under(folder: Path) -> Path | None:
    images: list[Path] = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff"):
        images.extend(folder.rglob(ext))
    return sorted(images)[0] if images else None


def fundus_placeholder(seed: int, size: int = 256) -> Image.Image:
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (size, size), (20, 18, 20))
    draw = ImageDraw.Draw(img)
    cx, cy = size // 2, size // 2
    r = int(size * 0.42)
    for i in range(r, 0, -1):
        t = i / r
        draw.ellipse((cx - i, cy - i, cx + i, cy + i), fill=(int(90 + 80 * t), int(35 + 32 * t), int(24 + 16 * t)))
    ox, oy = cx + int(r * 0.35), cy - int(r * 0.05)
    draw.ellipse((ox - 16, oy - 16, ox + 16, oy + 16), fill=(230, 166, 88))
    for ang in np.linspace(-1.5, 1.6, 8):
        draw.line((ox, oy, ox - int(np.cos(ang) * r * 0.75), oy + int(np.sin(ang) * r * 0.65)), fill=(105, 25, 35), width=3)
    for _ in range(6):
        px = int(rng.integers(cx - r // 2, cx + r // 2))
        py = int(rng.integers(cy - r // 2, cy + r // 2))
        draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=(235, 185, 80))
    return img


def load_thumbnail(dataset: str, seed: int) -> Image.Image:
    path = first_image_under(DATA_DIR / dataset)
    if path is None:
        return fundus_placeholder(seed)
    img = Image.open(path).convert("RGB")
    w, h = img.size
    side = min(w, h)
    img = img.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2))
    img = img.resize((256, 256), Image.Resampling.LANCZOS)
    img = ImageEnhance.Contrast(img).enhance(1.08)
    img = ImageEnhance.Color(img).enhance(1.04)
    return img


def text(ax, x, y, s, *, size=6.0, weight="normal", color=None, ha="center", va="center", linespacing=1.12):
    ax.text(x, y, s, fontsize=size, fontweight=weight, color=color or COLORS["ink"], ha=ha, va=va, linespacing=linespacing)


def box(ax, x, y, w, h, s="", *, fc="white", ec=None, lw=0.75, size=5.6, weight="normal", radius=0.025):
    patch = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.006,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec or COLORS["light_line"],
        linewidth=lw,
    )
    ax.add_patch(patch)
    if s:
        text(ax, x + w / 2, y + h / 2, s, size=size, weight=weight)
    return patch


def elbow_arrow(ax, points, *, color=None, lw=0.72, ls="-", scale=7.5, zorder=2):
    color = color or COLORS["line"]
    xs, ys = zip(*points)
    ax.plot(xs[:-1], ys[:-1], color=color, linewidth=lw, linestyle=ls, zorder=zorder)
    arr = patches.FancyArrowPatch(
        points[-2],
        points[-1],
        arrowstyle="-|>",
        mutation_scale=scale,
        linewidth=lw,
        linestyle=ls,
        color=color,
        shrinkA=0,
        shrinkB=1,
        zorder=zorder,
    )
    ax.add_patch(arr)


def draw_thumbnail(ax, img: Image.Image, x: float, y: float, r: float, edge: str):
    im = ax.imshow(np.asarray(img), extent=(x - r, x + r, y - r, y + r), zorder=4)
    clip = patches.Circle((x, y), r, transform=ax.transData)
    im.set_clip_path(clip)
    ax.add_patch(patches.Circle((x, y), r, facecolor="none", edgecolor=edge, linewidth=0.85, zorder=5))
    ax.add_patch(patches.Circle((x, y), r * 1.08, facecolor="none", edgecolor="#e1e7eb", linewidth=0.45, zorder=3))


def draw_neural_icon(ax, x: float, y: float, w: float, h: float, color: str):
    layers = [2, 3, 2]
    xs = np.linspace(x, x + w, len(layers))
    node_positions = []
    for lx, n in zip(xs, layers):
        ys = np.linspace(y + 0.12 * h, y + 0.88 * h, n)
        node_positions.append([(lx, yy) for yy in ys])
    for a, b in zip(node_positions[:-1], node_positions[1:]):
        for p1 in a:
            for p2 in b:
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, linewidth=0.45, alpha=0.55, zorder=2)
    for layer in node_positions:
        for px, py in layer:
            ax.add_patch(patches.Circle((px, py), 0.035, facecolor="white", edgecolor=color, linewidth=0.7, zorder=3))


def draw_client(ax, x: float, y: float, name: str, folder: str, n_label: str, seed: int):
    draw_thumbnail(ax, load_thumbnail(folder, seed), x, y, 0.22, COLORS["blue"])
    text(ax, x + 0.36, y + 0.08, name, size=5.8, weight="bold", ha="left")
    text(ax, x + 0.36, y - 0.10, n_label, size=5.2, color=COLORS["muted"], ha="left")
    draw_neural_icon(ax, x + 1.58, y - 0.15, 0.42, 0.30, COLORS["blue"])


def generate_pipeline_figure() -> None:
    ensure_output_dir()

    fig, ax = plt.subplots(figsize=(IEEE_TWO_COLUMN_WIDTH_IN, 2.55), dpi=PNG_DPI)
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 3.75)
    ax.axis("off")

    # Section titles.
    text(ax, 0.14, 3.48, "(a) Seen clients", size=6.2, weight="bold", ha="left")
    text(ax, 3.20, 3.48, "(b) Federated training", size=6.2, weight="bold", ha="left")
    text(ax, 7.45, 3.48, "(c) Evaluation protocol", size=6.2, weight="bold", ha="left")

    # Seen client blocks.
    client_rows = [
        (0.55, 2.90, "APTOS 2019", "APTOS", r"$n_1$"),
        (0.55, 1.95, "DDR", "DDR", r"$n_2$"),
        (0.55, 1.00, "MESSIDOR-2", "messidor-2", r"$n_3$"),
    ]
    for idx, row in enumerate(client_rows):
        draw_client(ax, *row, seed=idx)

    box(ax, 1.92, 0.47, 0.86, 0.34, "ConvNeXt-B", fc=COLORS["blue_light"], ec="#c5dae8", lw=0.65, size=5.1)

    # Training/update path.
    box(ax, 3.35, 2.77, 1.18, 0.38, r"global model $\theta^t$", fc="white", ec="#d8c89d", lw=0.75, size=5.5, weight="bold")
    box(ax, 3.25, 1.70, 1.38, 0.58, "client updates\nlocal metrics", fc="white", ec="#ccd6dd", lw=0.75, size=5.2)

    # Orthogonal broadcast and upload lines.
    for y in [2.90, 1.95, 1.00]:
        elbow_arrow(ax, [(3.35, 2.95), (2.95, 2.95), (2.95, y), (2.55, y)], color="#7c8f9e", lw=0.68)
        elbow_arrow(ax, [(2.55, y - 0.10), (3.02, y - 0.10), (3.02, 1.99), (3.25, 1.99)], color="#7c8f9e", lw=0.68)

    # FedVGA aggregation module.
    box(ax, 5.25, 1.35, 1.85, 1.62, "", fc=COLORS["gold_light"], ec=COLORS["gold"], lw=0.85, radius=0.04)
    text(ax, 6.18, 2.55, "FedVGA", size=8.2, weight="bold")
    text(ax, 6.18, 2.30, "validation-guided\nweights", size=5.4, color=COLORS["muted"])
    text(ax, 6.18, 1.70, r"$\alpha_k \propto n_k s_k$", size=6.2)
    for i, (px, py, c, lab) in enumerate([
        (5.68, 2.02, "#87aeca", "A"),
        (6.18, 2.02, "#9bc39f", "D"),
        (6.68, 2.02, "#d5b976", "M"),
    ]):
        ax.add_patch(patches.Circle((px, py), 0.12, facecolor="white", edgecolor=COLORS["gold"], linewidth=0.65))
        ax.add_patch(patches.Wedge((px, py), 0.12, 90, 90 + [110, 160, 90][i], facecolor=c, edgecolor="none"))
        text(ax, px, py - 0.24, lab, size=4.5, color=COLORS["muted"])

    elbow_arrow(ax, [(4.63, 1.99), (5.25, 1.99)], color=COLORS["gold"], lw=0.78)
    elbow_arrow(ax, [(6.18, 2.97), (6.18, 3.08), (4.53, 3.08)], color=COLORS["gold"], lw=0.72)

    # Selection and seen validation.
    box(ax, 7.65, 2.65, 1.28, 0.46, "seen validation", fc=COLORS["green_light"], ec=COLORS["green"], lw=0.75, size=5.5, weight="bold")
    box(ax, 9.15, 2.65, 0.62, 0.46, "select", fc="white", ec=COLORS["green"], lw=0.7, size=5.0)
    box(ax, 7.78, 1.70, 1.16, 0.48, "checkpoint", fc="white", ec=COLORS["green"], lw=0.75, size=5.4)
    box(ax, 9.20, 1.70, 0.62, 0.48, "QWK", fc=COLORS["rose_light"], ec=COLORS["rose"], lw=0.7, size=5.2)

    elbow_arrow(ax, [(7.10, 2.42), (7.45, 2.42), (7.45, 2.88), (7.65, 2.88)], color=COLORS["green"], lw=0.78)
    elbow_arrow(ax, [(8.29, 2.65), (8.29, 2.18)], color=COLORS["green"], lw=0.72)
    elbow_arrow(ax, [(8.94, 1.94), (9.20, 1.94)], color=COLORS["rose"], lw=0.72)

    # External unseen client, separate dashed branch.
    draw_thumbnail(ax, load_thumbnail("IDRiD", 9), 7.66, 0.74, 0.22, COLORS["gray"])
    box(ax, 8.05, 0.48, 1.10, 0.52, "IDRiD\nexternal", fc=COLORS["gray_light"], ec=COLORS["gray"], lw=0.72, size=5.2, weight="bold")
    box(ax, 9.52, 0.52, 0.72, 0.42, "post-hoc", fc="white", ec=COLORS["gray"], lw=0.68, size=5.0)
    elbow_arrow(ax, [(8.36, 1.70), (8.36, 1.20), (8.60, 1.20), (8.60, 1.00)], color=COLORS["gray"], lw=0.72, ls=(0, (3, 2)))
    elbow_arrow(ax, [(9.15, 0.74), (9.52, 0.74)], color=COLORS["gray"], lw=0.72, ls=(0, (3, 2)))
    text(ax, 8.06, 0.25, "external analysis only", size=4.8, color=COLORS["muted"], ha="left")

    fig.subplots_adjust(left=0.008, right=0.995, bottom=0.045, top=0.965)
    out_pdf = FIGURE_DIR / "fedvga_pipeline.pdf"
    out_png = FIGURE_DIR / "fedvga_pipeline.png"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_png, bbox_inches="tight", pad_inches=0.02, dpi=PNG_DPI)
    plt.close(fig)

    print(f"Saved {out_pdf}")
    print(f"Saved {out_png}")


if __name__ == "__main__":
    generate_pipeline_figure()
