import io
import csv
import numpy as np
import matplotlib.pyplot as plt


def rgb_to_hex(rgb):
    """Convert an (R, G, B) tuple or array to a HEX color string (e.g., #FF5733)."""
    r, g, b = [int(round(c)) for c in rgb]
    return f"#{r:02X}{g:02X}{b:02X}"


def create_palette_bar(colors, percentages, width=800, height=150):
    bar = np.zeros((height, width, 3), dtype=np.uint8)
    start_x = 0

    for color, pct in zip(colors, percentages):
        end_x = start_x + int(round((pct / 100.0) * width))
        bar[:, start_x:min(end_x, width)] = [int(round(c)) for c in color]
        start_x = end_x

    if start_x < width and len(colors) > 0:
        bar[:, start_x:width] = [int(round(c)) for c in colors[-1]]

    return bar


def generate_palette_png_bytes(colors, percentages, title="Extracted Color Palette"):
    fig, ax = plt.subplots(figsize=(10, 2.8))
    bar = create_palette_bar(colors, percentages)
    ax.imshow(bar)
    ax.axis("off")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=10)

    legend_text = "   |   ".join(
        f"{rgb_to_hex(c)} ({p:.1f}%)" for c, p in zip(colors, percentages)
    )
    fig.text(0.5, 0.05, legend_text, ha="center", fontsize=9, family="monospace")

    buf = io.BytesIO()
    plt.tight_layout(rect=[0, 0.12, 1, 1])
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def generate_palette_csv(colors, percentages):
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Rank", "HEX", "R", "G", "B", "Percentage (%)"])

    for idx, (color, pct) in enumerate(zip(colors, percentages), start=1):
        r, g, b = [int(round(c)) for c in color]
        writer.writerow([idx, rgb_to_hex(color), r, g, b, f"{pct:.2f}"])

    return output.getvalue()
