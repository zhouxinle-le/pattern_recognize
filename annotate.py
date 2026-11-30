import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from features import read_image, write_png


ROOT = Path(__file__).resolve().parent
FIGURES = ("Fig1", "Fig2", "Fig3", "Fig4")


def polygon_mask(shape, polygons):
    mask = Image.new("L", shape[::-1])
    draw = ImageDraw.Draw(mask)
    for polygon in polygons:
        points = np.asarray(polygon["points"], dtype=np.int32)
        if polygon["label"] not in (0, 1) or points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
            raise ValueError(f"Invalid water or non-water polygon: {polygon}")
        if np.any(points < 0) or np.any(points >= np.array(shape[::-1])):
            raise ValueError("Polygon points lie outside the image")
        draw.polygon([tuple(point) for point in points.tolist()], fill=255 * polygon["label"])
    return np.asarray(mask)


def edit(image, saved_polygons):
    import tkinter as tk
    from PIL import ImageTk

    polygons = saved_polygons.copy()
    pending = []
    result = None
    window = tk.Tk()
    window.title("Water mask editor")
    height, width = image.shape[:2]
    scale = min(1, (window.winfo_screenheight() - 130) / height,
                (window.winfo_screenwidth() - 80) / width)
    preview = (max(1, round(width * scale)), max(1, round(height * scale)))
    canvas = tk.Canvas(window, width=preview[0], height=preview[1], highlightthickness=0)
    canvas.pack()
    status = tk.StringVar()
    tk.Label(window, textvariable=status).pack(padx=8, pady=8)
    background = canvas.create_image(0, 0, anchor=tk.NW)

    def refresh():
        mask = polygon_mask(image.shape[:2], polygons).astype(bool)
        display = image.copy()
        display[mask] = (0.65 * image[mask] + 0.35 * np.array([0, 205, 255])).astype(np.uint8)
        canvas.photo = ImageTk.PhotoImage(Image.fromarray(display).resize(preview, Image.Resampling.LANCZOS))
        canvas.itemconfigure(background, image=canvas.photo)
        canvas.delete("vertex")
        view_points = [(x * preview[0] / width, y * preview[1] / height) for x, y in pending]
        if len(view_points) >= 2:
            canvas.create_line(*view_points, fill="yellow", width=2, tags="vertex")
        for x, y in view_points:
            canvas.create_oval(x-3, y-3, x+3, y+3, fill="yellow", tags="vertex")
        status.set(f"{len(pending)} vertices | W water · L subtract · U undo · R clear · S save · Esc cancel")

    def click(event):
        if 0 <= event.x < preview[0] and 0 <= event.y < preview[1]:
            pending.append([int(event.x * width / preview[0]), int(event.y * height / preview[1])])
            refresh()

    def drop_point(_event):
        if pending:
            pending.pop()
            refresh()

    def keypress(event):
        nonlocal result
        key = event.keysym.lower()
        if key == "escape":
            window.destroy()
            return
        if key in ("w", "l") and len(pending) >= 3:
            polygons.append({"label": int(key == "w"), "points": pending.copy()})
            pending.clear()
        elif key == "u":
            if pending:
                pending.pop()
            elif polygons:
                polygons.pop()
        elif key == "r":
            pending.clear()
            polygons.clear()
        elif key == "s" and not pending:
            result = polygons
            window.destroy()
            return
        refresh()

    canvas.bind("<Button-1>", click)
    canvas.bind("<Button-3>", drop_point)
    window.bind("<Key>", keypress)
    refresh()
    window.mainloop()
    return result


def build_masks(image_dir, polygon_path, mask_dir, figure=None):
    annotations = json.loads(polygon_path.read_text(encoding="utf-8"))
    for name in (FIGURES if figure is None else (figure,)):
        image = read_image(image_dir / f"{name}.jpg")
        mask = polygon_mask(image.shape[:2], annotations[name])
        write_png(mask_dir / f"{name}_mask.png", mask)


def save_previews(image_dir, polygon_path, output):
    """Render current annotation geometry without modifying images or masks."""
    from scipy.ndimage import binary_erosion

    annotations = json.loads(polygon_path.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    side, gap, heading, footer = 600, 16, 36, 44
    overview = Image.new("RGB", (2 * side + 3 * gap, 2 * (side + heading) + 3 * gap + footer), "white")
    draw_overview = ImageDraw.Draw(overview)
    font = ImageFont.load_default(size=19)
    water_color, boundary_color, exclusion_color = (0, 205, 255), (0, 255, 100), (255, 55, 65)
    for index, name in enumerate(FIGURES):
        image = read_image(image_dir / f"{name}.jpg")
        polygons = annotations[name]
        mask = polygon_mask(image.shape[:2], polygons) != 0
        overlay = image.copy()
        overlay[mask] = (0.72 * image[mask] + 0.28 * np.asarray(water_color)).astype(np.uint8)
        # Detailed views show source polygons. Keep the final-mask boundary in
        # the clean overlay only, so exclusion holes do not get red/green rings.
        detailed = Image.fromarray(overlay.copy())
        boundary = mask & ~binary_erosion(mask, iterations=2, border_value=0)
        overlay[boundary] = boundary_color
        write_png(output / f"{name}_overlay.png", overlay)

        draw = ImageDraw.Draw(detailed)
        for polygon in polygons:
            points = [tuple(point) for point in polygon["points"]]
            color = boundary_color if polygon["label"] else exclusion_color
            draw.line(points + points[:1], fill=color, width=2)
            for x, y in points:
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)
        detailed.save(output / f"{name}_polygons.png")
        x = gap + (index % 2) * (side + gap)
        y = gap + (index // 2) * (side + heading + gap)
        draw_overview.text((x, y + 5), f"{name}  |  Annotated water: {mask.mean():.2%}", fill="black", font=font)
        overview.paste(detailed.resize((side, side), Image.Resampling.LANCZOS), (x, y + heading))
    legend_y = overview.height - footer + 10
    text_offset = 28
    legend = (
        (water_color, "Water mask"),
        (boundary_color, "Water polygon / vertices"),
        (exclusion_color, "Non-water polygon"),
    )
    widths = [text_offset + draw_overview.textbbox((0, 0), label, font=font)[2]
              for _, label in legend]
    positions = (gap, (overview.width - widths[1]) // 2, overview.width - gap - widths[2])
    for x, (color, label) in zip(positions, legend):
        draw_overview.rectangle((x, legend_y + 2, x + 20, legend_y + 20), fill=color)
        draw_overview.text((x + text_offset, legend_y), label, fill="black", font=font)
    overview.save(output / "overview.png")
    print(f"Annotation previews: {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="Rasterize or edit water polygons.")
    parser.add_argument("--images", type=Path, default=ROOT / "picture")
    parser.add_argument("--polygons", type=Path, default=ROOT / "annotations.json")
    parser.add_argument("--masks", type=Path, default=ROOT / "masks")
    parser.add_argument("--edit", choices=FIGURES, metavar="FIGURE", help="Interactively edit Fig1 through Fig4")
    parser.add_argument("--preview", action="store_true", help="Export annotation overlays without opening the editor")
    parser.add_argument("--preview-output", type=Path, default=ROOT / "annotation_preview")
    args = parser.parse_args()
    if args.edit:
        annotations = json.loads(args.polygons.read_text(encoding="utf-8"))
        image = read_image(args.images / f"{args.edit}.jpg")
        polygons = edit(image, annotations.get(args.edit, []))
        if polygons is None:
            return
        annotations[args.edit] = polygons
        args.polygons.write_text(json.dumps(annotations, indent=2) + "\n", encoding="utf-8")
    if args.edit or not args.preview:
        build_masks(args.images, args.polygons, args.masks, args.edit)
    if args.preview:
        save_previews(args.images, args.polygons, args.preview_output)


if __name__ == "__main__":
    main()
