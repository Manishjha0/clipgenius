"""
Studio-grade word-by-word animated caption renderer (OpusClip / Submagic style).
Renders transparent RGBA PNG overlays per word-event using Pillow and produces
an ffmpeg concat demuxer script for ultra-fast compositing via ffmpeg's overlay filter.
"""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    # macOS
    "/System/Library/Fonts/Supplemental/Arial Black.ttf",
    "/System/Library/Fonts/Supplemental/Impact.ttf",
    "/System/Library/Fonts/Avenir Next.ttc",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
    # Linux / Docker
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
]

CAPTION_STYLES = {
    "hormozi": {
        "uppercase": True,
        "base_color": (255, 255, 255, 255),
        "active_color": (255, 230, 0, 255),      # Electric yellow
        "stroke_color": (10, 10, 14, 255),
        "stroke_width": 6,
        "shadow_offset": (0, 6),
        "pill_active": None,
        "bg_box": None,
        "words_per_chunk": 3,
    },
    "neon": {
        "uppercase": True,
        "base_color": (245, 243, 255, 255),
        "active_color": (255, 255, 255, 255),
        "stroke_color": (15, 10, 28, 255),
        "stroke_width": 4,
        "shadow_offset": (0, 5),
        "pill_active": (139, 92, 246, 245),      # ClipGenius purple pill
        "bg_box": None,
        "words_per_chunk": 4,
    },
    "clean": {
        "uppercase": False,
        "base_color": (245, 245, 250, 255),
        "active_color": (74, 222, 128, 255),     # Mint green highlight
        "stroke_color": (0, 0, 0, 180),
        "stroke_width": 2,
        "shadow_offset": None,
        "pill_active": None,
        "bg_box": (12, 12, 20, 195),             # Translucent dark glass pill
        "words_per_chunk": 5,
    },
}


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def extract_clip_words(
    transcript_segments: list[dict],
    clip_start: float,
    clip_end: float,
) -> list[dict]:
    """
    Extract word-level timings relative to [0, clip_end - clip_start].
    Uses Whisper's exact word timestamps if available, or distributes words evenly
    across each segment as a fallback for older transcripts.
    """
    clip_duration = max(0.0, clip_end - clip_start)
    words: list[dict] = []

    for seg in transcript_segments:
        seg_start = float(seg.get("start", 0.0))
        seg_end = float(seg.get("end", 0.0))
        if seg_end <= clip_start or seg_start >= clip_end:
            continue

        seg_words = seg.get("words")
        if seg_words and isinstance(seg_words, list):
            for w in seg_words:
                w_text = str(w.get("word", "")).strip()
                if not w_text:
                    continue
                ws = float(w.get("start", seg_start))
                we = float(w.get("end", seg_end))
                if we <= clip_start or ws >= clip_end:
                    continue
                rel_s = max(0.0, ws - clip_start)
                rel_e = min(clip_duration, max(rel_s + 0.08, we - clip_start))
                words.append({"word": w_text, "start": rel_s, "end": rel_e})
        else:
            raw_tokens = str(seg.get("text", "")).strip().split()
            if not raw_tokens:
                continue
            ov_start = max(seg_start, clip_start)
            ov_end = min(seg_end, clip_end)
            seg_dur = max(0.1, ov_end - ov_start)
            step = seg_dur / len(raw_tokens)
            for idx, token in enumerate(raw_tokens):
                rel_s = max(0.0, (ov_start - clip_start) + idx * step)
                rel_e = min(clip_duration, rel_s + step)
                words.append({"word": token, "start": rel_s, "end": rel_e})

    return words


def _chunk_words(words: list[dict], max_words: int) -> list[list[dict]]:
    chunks: list[list[dict]] = []
    current: list[dict] = []

    for w in words:
        if current:
            gap = w["start"] - current[-1]["end"]
            prev_ends_sentence = current[-1]["word"].endswith((".", "?", "!"))
            if len(current) >= max_words or gap > 0.75 or prev_ends_sentence:
                chunks.append(current)
                current = []
        current.append(w)

    if current:
        chunks.append(current)

    return chunks


def _render_caption_frame(
    canvas_size: tuple[int, int],
    chunk: list[dict],
    active_index: int,
    style_name: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> Image.Image:
    width, height = canvas_size
    style = CAPTION_STYLES.get(style_name, CAPTION_STYLES["hormozi"])
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    tokens = [
        (w["word"].upper() if style["uppercase"] else w["word"])
        for w in chunk
    ]

    # Measure each word and wrap into at most 2 centered lines within 84% width
    max_line_width = int(width * 0.84)
    space_w = int(draw.textlength(" ", font=font))
    word_metrics = []
    for tok in tokens:
        bbox = draw.textbbox((0, 0), tok, font=font, stroke_width=style["stroke_width"])
        word_metrics.append((tok, bbox[2] - bbox[0], bbox[3] - bbox[1]))

    lines: list[list[tuple[int, str, int, int]]] = []
    current_line: list[tuple[int, str, int, int]] = []
    current_w = 0

    for idx, (tok, tw, th) in enumerate(word_metrics):
        extra = (space_w if current_line else 0) + tw
        if current_line and (current_w + extra) > max_line_width:
            lines.append(current_line)
            current_line = [(idx, tok, tw, th)]
            current_w = tw
        else:
            current_line.append((idx, tok, tw, th))
            current_w += extra
    if current_line:
        lines.append(current_line)

    line_heights = [max(item[3] for item in line) for line in lines]
    line_gap = int(height * 0.012)
    total_h = sum(line_heights) + line_gap * max(0, len(lines) - 1)

    # Safe zone: ~72% down for vertical 9:16, ~82% down for 16:9 / 1:1
    anchor_ratio = 0.72 if height > width else 0.82
    start_y = int(height * anchor_ratio) - total_h // 2

    # Optional translucent background box (clean preset)
    if style["bg_box"]:
        max_lw = max(
            sum(item[2] for item in line) + space_w * max(0, len(line) - 1)
            for line in lines
        )
        pad_x, pad_y = 28, 18
        bx0 = (width - max_lw) // 2 - pad_x
        by0 = start_y - pad_y
        bx1 = (width + max_lw) // 2 + pad_x
        by1 = start_y + total_h + pad_y
        draw.rounded_rectangle([bx0, by0, bx1, by1], radius=22, fill=style["bg_box"])

    cur_y = start_y
    for line_idx, line in enumerate(lines):
        line_w = sum(item[2] for item in line) + space_w * max(0, len(line) - 1)
        cur_x = (width - line_w) // 2

        for word_idx, tok, tw, th in line:
            is_active = word_idx == active_index
            color = style["active_color"] if is_active else style["base_color"]

            # Active rounded highlight pill (neon preset)
            if is_active and style["pill_active"]:
                px, py = 14, 8
                draw.rounded_rectangle(
                    [cur_x - px, cur_y - py, cur_x + tw + px, cur_y + th + py],
                    radius=16,
                    fill=style["pill_active"],
                )

            # Soft drop shadow
            if style["shadow_offset"]:
                sx, sy = style["shadow_offset"]
                draw.text(
                    (cur_x + sx, cur_y + sy),
                    tok,
                    font=font,
                    fill=(0, 0, 0, 175),
                    stroke_width=style["stroke_width"],
                    stroke_fill=(0, 0, 0, 175),
                )

            draw.text(
                (cur_x, cur_y),
                tok,
                font=font,
                fill=color,
                stroke_width=style["stroke_width"],
                stroke_fill=style["stroke_color"],
            )
            cur_x += tw + space_w

        cur_y += line_heights[line_idx] + line_gap

    return img


def build_caption_concat(
    transcript_segments: list[dict],
    clip_start: float,
    clip_end: float,
    canvas_size: tuple[int, int],
    style_name: str,
    work_dir: Path,
) -> Path | None:
    """
    Generate transparent caption PNGs and an ffmpeg concat demuxer file.
    Returns path to the concat file, or None if there are no words to render.
    """
    if style_name == "none" or style_name not in CAPTION_STYLES:
        return None

    clip_duration = max(0.0, clip_end - clip_start)
    words = extract_clip_words(transcript_segments, clip_start, clip_end)
    if not words:
        return None

    work_dir.mkdir(parents=True, exist_ok=True)
    style = CAPTION_STYLES[style_name]
    width, height = canvas_size

    # Scale font nicely to canvas width
    font_size = int(width * (0.068 if style_name == "hormozi" else 0.058 if style_name == "neon" else 0.048))
    font = _load_font(max(32, font_size))

    # Blank transparent frame for silence gaps
    blank_path = work_dir / "blank.png"
    Image.new("RGBA", (width, height), (0, 0, 0, 0)).save(blank_path, format="PNG")

    chunks = _chunk_words(words, style["words_per_chunk"])

    # Build timeline events: (image_path, duration)
    events: list[tuple[Path, float]] = []
    cursor = 0.0
    frame_counter = 0

    for chunk in chunks:
        for w_idx, w in enumerate(chunk):
            w_start = max(cursor, w["start"])
            # Gap before this word
            if w_start - cursor > 0.04:
                events.append((blank_path, w_start - cursor))
                cursor = w_start

            # Determine how long this word highlight stays active
            if w_idx + 1 < len(chunk):
                next_s = chunk[w_idx + 1]["start"]
                w_end = max(w["end"], min(next_s, w["end"] + 0.25))
            else:
                w_end = min(clip_duration, w["end"] + 0.15)

            dur = max(0.06, w_end - cursor)
            if cursor + dur > clip_duration:
                dur = max(0.04, clip_duration - cursor)

            frame_img = _render_caption_frame(canvas_size, chunk, w_idx, style_name, font)
            frame_path = work_dir / f"cap_{frame_counter:04d}.png"
            frame_img.save(frame_path, format="PNG")
            frame_counter += 1

            events.append((frame_path, dur))
            cursor += dur
            if cursor >= clip_duration:
                break
        if cursor >= clip_duration:
            break

    if cursor < clip_duration:
        events.append((blank_path, max(0.05, clip_duration - cursor)))

    if not events:
        return None

    concat_path = work_dir / "captions.txt"
    lines = ["ffconcat version 1.0"]
    for img_path, dur in events:
        escaped = str(img_path.resolve()).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
        lines.append(f"duration {dur:.4f}")
    # Repeat last file per ffmpeg concat demuxer spec
    last_escaped = str(events[-1][0].resolve()).replace("'", "'\\''")
    lines.append(f"file '{last_escaped}'")

    concat_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return concat_path
