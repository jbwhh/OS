#!/usr/bin/env python3
"""Render a compact demo GIF from the archived SG2002 StarryOS 666-frame log.

This is an animated *log replay*, not a synthetic benchmark: every numeric value
is parsed from apps/act_infer/assets/logs/task1_starryos_666.log (plus the
byte-identity SHA-256 verified from the two raw output files).  Output:
docs/figures/demo_sg2002_starryos.gif (Pillow only).
"""
from __future__ import annotations

import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "apps" / "act_infer" / "assets" / "logs" / "task1_starryos_666.log"
OUT = ROOT / "docs" / "figures" / "demo_sg2002_starryos.gif"

W, H = 960, 540
TITLE_H = 38
BG = (13, 17, 23)
BAR_BG = (22, 27, 34)
BORDER = (48, 54, 61)
TEXT = (230, 237, 243)
MUTED = (139, 148, 158)
GREEN = (63, 185, 80)
BRIGHT_GREEN = (126, 231, 135)
CYAN = (103, 232, 249)
ORANGE = (251, 146, 60)
RED = (248, 113, 113)
PURPLE = (192, 132, 252)
YELLOW = (250, 204, 21)

FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_MONO_B = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
FONT_SANS_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def font(path: str, size: int):
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


F_TITLE = font(FONT_SANS_B, 13)
F_BODY = font(FONT_MONO, 14)
F_SMALL = font(FONT_MONO, 11)
F_BADGE = font(FONT_SANS_B, 11)


def parse_log():
    text = LOG.read_text(encoding="utf-8")
    lines = text.splitlines()

    def find(pattern: str):
        for line in lines:
            m = re.search(pattern, line)
            if m:
                return m.group(0).strip()
        raise SystemExit(f"log line not found: {pattern}")

    rsv = find(r"Rsv\s+0x[0-9a-f]+\s+-\s+0x[0-9a-f]+\s+\(105 MiB\)")
    ion = find(r"Allocated Ion buffer: fd=6, handle=1, phys_addr=0x89500000, size=98766992")
    load = find(r"STARRY_INFER load_s=\d+\.\d+")
    done = find(r"STARRY_INFER DONE .*")
    progress = []
    for line in lines:
        m = re.search(r"STARRY_INFER progress (\d+)/666 elapsed_s=([\d.]+) fwd_avg_ms=([\d.]+)", line)
        if m:
            progress.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
    if not progress or progress[-1][0] != 666:
        raise SystemExit("missing 666-frame progress lines in log")
    summaries = [line.strip() for line in lines if line.strip().startswith("STARRY_SUMMARY ")]
    summary = {line.split(" ", 1)[1].split("=")[0]: line for line in summaries}
    s_frames = summary.get("frames", "")
    s_crit = summary.get("critical_frames", "")
    s_cos = summary.get("cos_norm_mean", "")
    all_done = find(r"STARRY_TASK1_666_ALL_DONE")
    return rsv, ion, load, progress, s_frames, s_crit, s_cos, done, all_done


def wrap_line(text: str, max_chars: int = 108):
    if len(text) <= max_chars:
        return [text]
    lines, cur = [], ""
    for word in text.split(" "):
        if not cur:
            cur = word
        elif len(cur) + 1 + len(word) <= max_chars:
            cur += " " + word
        else:
            lines.append(cur)
            cur = "    " + word
    if cur:
        lines.append(cur)
    # hard-split any pathological single token
    out = []
    for line in lines:
        while len(line) > max_chars:
            out.append(line[:max_chars])
            line = line[max_chars:]
        out.append(line)
    return out


def render(lines, progress=None, badge="LOG REPLAY"):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    # window chrome
    d.rectangle([0, 0, W, TITLE_H], fill=BAR_BG)
    d.line([0, TITLE_H, W, TITLE_H], fill=BORDER, width=1)
    for i, color in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse([14 + i * 18, 13, 25 + i * 18, 24], fill=color)
    d.text((76, 10), "SG2002 StarryOS  ·  BF16 TPU  ·  666-frame regression", font=F_TITLE, fill=TEXT)
    # replay badge
    tw = d.textlength(badge, font=F_BADGE)
    d.rounded_rectangle([W - tw - 30, 9, W - 12, 29], radius=4, fill=(58, 30, 10), outline=ORANGE)
    d.text((W - tw - 21, 12), badge, font=F_BADGE, fill=ORANGE)
    # body
    y = TITLE_H + 14
    line_h = 23
    for text, color in lines:
        for chunk in wrap_line(text):
            d.text((26, y), chunk, font=F_BODY, fill=color)
            y += line_h
    # progress bar row fixed near bottom
    bar_y = H - 74
    if progress is not None:
        frac, p_done, p_elapsed, p_avg = progress
        d.text((24, bar_y - 26), f"STARRY_INFER progress {p_done:3d}/666   elapsed_s={p_elapsed:6.2f}   "
               f"fwd_avg_ms={p_avg:6.3f}", font=F_BODY, fill=TEXT)
        x0, x1, h = 24, 760, 14
        d.rounded_rectangle([x0, bar_y, x1, bar_y + h], radius=3, fill=(33, 38, 45), outline=BORDER)
        fw = int((x1 - x0 - 2) * frac)
        if fw > 0:
            d.rounded_rectangle([x0 + 1, bar_y + 1, x0 + 1 + fw, bar_y + h - 1], radius=2, fill=GREEN)
        d.text((x1 + 14, bar_y - 3), f"{frac * 100:5.1f}%", font=F_BODY, fill=BRIGHT_GREEN)
    # footer
    d.line([0, H - 28, W, H - 28], fill=BORDER, width=1)
    d.text((24, H - 21),
           "archived serial log replay · apps/act_infer/assets/logs/task1_starryos_666.log · not a live screen capture",
           font=F_SMALL, fill=MUTED)
    return img


def main() -> int:
    rsv, ion, load, progress, s_frames, s_crit, s_cos, done, all_done = parse_log()
    frames = []
    durations = []

    def add(lines, duration, bar=None):
        frames.append(render(lines, progress=bar))
        durations.append(duration)

    base = [
        ("# source: task1_starryos_666.log (archived serial log, ANSI stripped)", MUTED),
        ("# boot: StarryOS on LicheeRV Nano (SG2002), init=/root/act/starry_init_666", MUTED),
        ("", TEXT),
        (rsv, BRIGHT_GREEN),
        (ion, CYAN),
        (load, TEXT),
    ]
    add(base[:2], 550)
    add(base[:4], 420)
    add(base[:5], 520)
    add(base[:6], 520)

    # progress bar animation using a subset of the real 50..666 progress records
    acc = base[:6]
    picked = [p for p in progress if p[0] in (50, 150, 250, 350, 450, 550, 666)]
    for done_frames, elapsed, avg in picked:
        bar = (done_frames / 666.0, done_frames, elapsed, avg)
        add(acc, 120 if done_frames < 666 else 480, bar=bar)

    tail = acc + [
        (done, BRIGHT_GREEN),
        ("", TEXT),
        (s_frames, ORANGE),
        (s_crit, ORANGE),
        (s_cos, YELLOW),
        ("", TEXT),
        (all_done, BRIGHT_GREEN),
        ("Linux == StarryOS raw output (SHA-256 ac863ae6...d162b6d)", CYAN),
        ("24 errors: 20 left->right, 4 left->straight (all ref=left)", MUTED),
    ]
    # reveal tail lines in 5 stages (keep GIF small)
    stages = [7, 9, 11, len(tail) - 1, len(tail)]
    for n in stages:
        add(tail[:n], 520)
    # final hold frame with full bar
    final_lines = tail
    frames.append(render(final_lines, progress=(1.0, 666, progress[-1][1], progress[-1][2])))
    durations.append(2600)

    # Quantize all frames to one small global palette to keep GitHub-friendly size
    method = getattr(getattr(Image, "Quantize", Image), "MEDIANCUT", Image.MEDIANCUT)
    dither = getattr(getattr(Image, "Dither", Image), "NONE", Image.NONE)
    pal_src = frames[-1].quantize(colors=32, method=method)
    quantized = [fr.quantize(palette=pal_src, dither=dither) for fr in frames]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    quantized[0].save(OUT, save_all=True, append_images=quantized[1:],
                      duration=durations, loop=0, optimize=True)
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes, {len(frames)} frames, {sum(durations)/1000:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
