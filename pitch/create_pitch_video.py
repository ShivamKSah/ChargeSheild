from pathlib import Path
import subprocess
import textwrap

from PIL import Image, ImageDraw, ImageFont
from imageio_ffmpeg import get_ffmpeg_exe


ROOT = Path(__file__).resolve().parent
RENDERED = ROOT / "rendered"
WIDTH, HEIGHT = 1280, 720
FPS = 30

SCENES = [
    (35, "THE MONEY LEAK", "Fraud slips through.\nChargebacks arrive late.\nEvidence is scattered.", "A risk decision layer for the moment before money is lost."),
    (50, "THE OPERATIONS GAP", "Every payment needs:\n• a calibrated decision\n• a defensible reason\n• a human review path\n• evidence when disputed", "ChargeShield makes the tradeoffs visible."),
    (55, "ONE SCORING PATH", "TRANSACTION  →  SCORE  →  EXPLAIN\n\nALLOW       REVIEW       BLOCK\n\nProbability + SHAP signals + reason codes\nReview cases + evidence packets + audit log", "Built as a working FastAPI risk operations console."),
    (65, "PROOF, NOT PROMISES", "98.9%  precision\n96.9%  recall\n97.9%  F1\n0.9998  ROC-AUC", "Held-out test set: 12,500 transactions | threshold tuned for F1"),
    (65, "THE LIVE DEMO", "OVERVIEW       live economics\nSIMULATOR      realistic transaction stream\nSCORE          per-transaction explanation\nEVIDENCE       chargeback packet\nCASES          review and resolution", "Every screen calls the same real scoring and audit paths."),
    (30, "THE NEXT STEP", "Connect the score endpoint\nto a payment webhook.\n\nReplace synthetic labels\nwith governed production data.", "The foundation is ready.\nChargeShield helps merchants lose less money."),
]


def font(size: int, bold: bool = False):
    candidates = [
        Path("C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def draw_wrapped(draw, text, xy, width, typeface, fill, line_gap=12):
    lines = []
    for paragraph in text.split("\n"):
        if not paragraph:
            lines.append("")
            continue
        lines.extend(textwrap.wrap(paragraph, width=width, replace_whitespace=False))
    x, y = xy
    for line in lines:
        draw.text((x, y), line, font=typeface, fill=fill)
        y += typeface.size + line_gap
    return y


def render_scene(index, title, body, footer):
    image = Image.new("RGB", (WIDTH, HEIGHT), "#0b0f18")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 18, HEIGHT), fill="#37d98b")
    draw.rectangle((18, 0, WIDTH, 10), fill="#233047")
    draw.text((76, 64), "CHARGESHIELD / RISK OPS CONSOLE", font=font(18), fill="#7e8da8")
    draw.text((76, 116), title, font=font(54, True), fill="#f3f6fb")
    draw_wrapped(draw, body, (76, 230), 38, font(32, True), "#37d98b", line_gap=18)
    draw.line((76, 592, 1204, 592), fill="#233047", width=2)
    draw_wrapped(draw, footer, (76, 622), 82, font(20), "#aebbd0", line_gap=8)
    draw.text((1145, 64), f"0{index + 1}/06", font=font(18, True), fill="#f2b84b")
    return image


def main():
    RENDERED.mkdir(exist_ok=True)
    slides = []
    for index, scene in enumerate(SCENES):
        path = RENDERED / f"scene_{index:02d}.png"
        duration, title, body, footer = scene
        render_scene(index, title, body, footer).save(path)
        slides.append((path, scene[0]))

    concat = RENDERED / "slides.txt"
    lines = []
    for path, duration in slides:
        lines.append(f"file '{path.as_posix()}'")
        lines.append(f"duration {duration}")
    lines.append(f"file '{slides[-1][0].as_posix()}'")
    concat.write_text("\n".join(lines), encoding="utf-8")

    output = RENDERED / "ChargeShield_5min_pitch.mp4"
    subprocess.run([
        get_ffmpeg_exe(), "-y", "-f", "concat", "-safe", "0", "-i", str(concat),
        "-vf", f"scale={WIDTH}:{HEIGHT},format=yuv420p", "-r", str(FPS),
        "-t", "300", "-movflags", "+faststart", str(output),
    ], check=True)
    print(output)


if __name__ == "__main__":
    main()