"""True 30 FPS 2D Storytelling Animation Engine (v5 — Real Activities, Props, Room Staging & Acting).

Bimo (Kota) & Pak Slamet (Desa) actually DO things inside the world:
- Sitting at a study desk typing on a glowing laptop with steaming noodles & desk lamp
- Checking glowing smartphone on the kos bed
- Opening the wooden room door and peeking out into a flickering hallway
- Physically walking across the room carrying a sapu ijuk (broom) or flashlight
- Visible shockwave ripples vibrating off the window glass during knocks
- Pulling open curtains to reveal the animated upside-down orange cat
- Side-by-side interactive twist reaction (dropping the broom & facepalming while staring at the cat!)
"""

from __future__ import annotations

import math
import subprocess
import wave
from pathlib import Path
from typing import Any

import cv2
import numpy as np

W, H = 1080, 1920
FPS = 30
INK = (20, 18, 26)  # Deep comic ink outline (BGR)


def _load_audio_envelope(wav_path: Path, fps: int = FPS) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    dtype = np.int16 if sw == 2 else np.uint8
    samples = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    if ch > 1:
        samples = samples.reshape(-1, ch).mean(axis=1)
    samples = np.abs(samples) / (32768.0 if sw == 2 else 128.0)

    hop = max(1, int(sr / fps))
    n_frames = max(1, int(len(samples) / hop) + 1)
    env = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = samples[i * hop : (i + 1) * hop]
        if len(seg):
            env[i] = float(np.sqrt(np.mean(seg * seg)))
    p95 = float(np.percentile(env, 95)) if len(env) else 1.0
    if p95 > 1e-4:
        env = np.clip(env / (p95 * 1.15), 0.0, 1.0)
    kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)
    return np.convolve(env, kernel, mode="same")


def _poly(img: np.ndarray, pts: list[tuple[float, float]], fill: tuple[int, int, int], outline: int = 5) -> None:
    arr = np.array([[int(round(x)), int(round(y))] for x, y in pts], dtype=np.int32)
    cv2.fillPoly(img, [arr], fill, lineType=cv2.LINE_AA)
    if outline > 0:
        cv2.polylines(img, [arr], True, INK, outline, lineType=cv2.LINE_AA)


def _circle(img: np.ndarray, c: tuple[float, float], r: float, fill: tuple[int, int, int], outline: int = 5) -> None:
    pt = (int(round(c[0])), int(round(c[1])))
    ir = max(1, int(round(r)))
    cv2.circle(img, pt, ir, fill, -1, lineType=cv2.LINE_AA)
    if outline > 0:
        cv2.circle(img, pt, ir, INK, outline, lineType=cv2.LINE_AA)


def _ellipse(
    img: np.ndarray,
    c: tuple[float, float],
    axes: tuple[float, float],
    angle: float,
    fill: tuple[int, int, int],
    outline: int = 5,
) -> None:
    pt = (int(round(c[0])), int(round(c[1])))
    ax = (max(1, int(round(axes[0]))), max(1, int(round(axes[1]))))
    cv2.ellipse(img, pt, ax, angle, 0, 360, fill, -1, lineType=cv2.LINE_AA)
    if outline > 0:
        cv2.ellipse(img, pt, ax, angle, 0, 360, INK, outline, lineType=cv2.LINE_AA)


def _capsule_limb(
    img: np.ndarray,
    p1: tuple[float, float],
    p2: tuple[float, float],
    thickness: int,
    fill: tuple[int, int, int],
    outline: int = 6,
) -> None:
    a = (int(round(p1[0])), int(round(p1[1])))
    b = (int(round(p2[0])), int(round(p2[1])))
    cv2.line(img, a, b, INK, thickness + outline * 2, lineType=cv2.LINE_AA)
    cv2.line(img, a, b, fill, thickness, lineType=cv2.LINE_AA)


def _rot(ox: float, oy: float, length: float, deg: float) -> tuple[float, float]:
    rad = math.radians(deg)
    return (ox + math.cos(rad) * length, oy + math.sin(rad) * length)


# =============================================================================
# ATMOSPHERIC VFX & PROPS
# =============================================================================

def _draw_rain(img: np.ndarray, t: float, intensity: float) -> None:
    if intensity <= 0.05:
        return
    count = int(60 * intensity)
    overlay = img.copy()
    for i in range(count):
        seed = (i * 2654435761) & 0xFFFFFFFF
        x0 = ((seed % W) + int(t * (220 + (i % 7) * 28))) % (W + 200) - 100
        y0 = (((seed >> 10) % H) + int(t * (1180 + (i % 5) * 140))) % (H + 200) - 100
        length = 34 + (i % 4) * 12
        cv2.line(overlay, (x0, y0), (x0 - int(length * 0.22), y0 + length), (210, 200, 185), 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.34 * min(1.0, intensity), img, 1.0 - 0.34 * min(1.0, intensity), 0, img)


def _draw_knock_ripples(img: np.ndarray, cx: int, cy: int, t: float) -> None:
    """Visible comic shockwave rings vibrating off the window glass during knocks!"""
    cycle = (t * 2.2) % 1.0
    if cycle < 0.75:
        for ring in range(3):
            r = int(35 + (cycle * 190) + ring * 38)
            cv2.circle(img, (cx, cy), r, (235, 240, 250), 5 - ring, cv2.LINE_AA)
        # Sharp comic impact ticks
        for ang in range(0, 360, 45):
            p1 = _rot(cx, cy, 48 + cycle * 40, ang)
            p2 = _rot(cx, cy, 78 + cycle * 55, ang)
            cv2.line(img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (245, 245, 255), 4, cv2.LINE_AA)


def _draw_shadow_entity_at_window(img: np.ndarray, wx: int, wy: int, ww: int, wh: int, t: float) -> None:
    sway = math.sin(t * 2.1) * 14
    cx = int(wx + ww * 0.56 + sway)
    cy = int(wy + wh * 0.52)
    sil = img.copy()
    cv2.ellipse(sil, (cx, cy - 55), (68, 82), 0, 0, 360, (10, 8, 14), -1, cv2.LINE_AA)
    cv2.ellipse(sil, (cx, cy + 120), (140, 145), 0, 0, 360, (10, 8, 14), -1, cv2.LINE_AA)
    tap = int(abs(math.sin(t * 8.0)) * 12)
    hx, hy = cx - 95, cy + 35 - tap
    cv2.ellipse(sil, (hx, hy), (22, 28), -15, 0, 360, (24, 22, 32), -1, cv2.LINE_AA)
    for fi in range(-2, 3):
        cv2.line(sil, (hx + fi * 8, hy - 18), (hx + fi * 10, hy - 50), (24, 22, 32), 6, cv2.LINE_AA)
    cv2.addWeighted(sil, 0.85, img, 0.15, 0, img)
    if math.sin(t * 2.3) > -0.7:
        cv2.circle(img, (cx - 22, cy - 60), 7, (220, 235, 250), -1, cv2.LINE_AA)
        cv2.circle(img, (cx + 18, cy - 60), 7, (220, 235, 250), -1, cv2.LINE_AA)


def _draw_kost_window(
    img: np.ndarray,
    wx: int,
    wy: int,
    ww: int,
    wh: int,
    t: float,
    has_shadow: bool,
    curtain_open: float,
    knock_ripple: bool = False,
) -> None:
    cv2.rectangle(img, (wx, wy), (wx + ww, wy + wh), (48, 30, 22), -1)
    cv2.rectangle(img, (wx, wy + wh // 2), (wx + ww, wy + wh), (32, 22, 18), -1)
    mx, my = wx + int(ww * 0.25), wy + int(wh * 0.22)
    cv2.circle(img, (mx, my), 56, (210, 225, 235), -1, cv2.LINE_AA)
    clx = wx + int(((t * 18) % (ww + 160)) - 80)
    cv2.ellipse(img, (clx, my + 24), (85, 22), 0, 0, 360, (68, 52, 46), -1, cv2.LINE_AA)
    _poly(img, [(wx, wy + wh), (wx, wy + wh - 110), (wx + ww * 0.35, wy + wh - 155), (wx + ww * 0.65, wy + wh - 95), (wx + ww, wy + wh - 140), (wx + ww, wy + wh)], (20, 16, 18), outline=3)
    for i in range(20):
        rx = wx + 20 + (i * 73) % max(1, ww - 40)
        ry = wy + int(((i * 97 + t * (160 + (i % 4) * 35)) % max(1, wh - 30)))
        cv2.line(img, (rx, ry), (rx - 4, ry + 26), (170, 160, 145), 2, cv2.LINE_AA)
    if has_shadow:
        _draw_shadow_entity_at_window(img, wx, wy, ww, wh, t)
    cv2.rectangle(img, (wx, wy), (wx + ww, wy + wh), (38, 32, 40), 14)
    cv2.line(img, (wx + ww // 2, wy), (wx + ww // 2, wy + wh), (38, 32, 40), 10)
    cv2.line(img, (wx, wy + wh // 2), (wx + ww, wy + wh // 2), (38, 32, 40), 10)
    cv2.rectangle(img, (wx, wy), (wx + ww, wy + wh), INK, 6)
    cw = int(ww * (0.48 - 0.42 * curtain_open))
    sway = int(math.sin(t * 2.6) * 8)
    _poly(img, [(wx - 18, wy - 14), (wx + cw, wy - 14), (wx + cw + sway, wy + wh + 35), (wx - 22, wy + wh + 35)], (72, 62, 78), outline=5)
    _poly(img, [(wx + ww - cw, wy - 14), (wx + ww + 18, wy - 14), (wx + ww + 22, wy + wh + 35), (wx + ww - cw - sway, wy + wh + 35)], (65, 55, 70), outline=5)
    if knock_ripple:
        _draw_knock_ripples(img, wx + ww // 2, wy + wh // 2, t)


def _draw_tangled_orange_cat(img: np.ndarray, cat_x: int, cat_y: int, t: float, scale: float = 1.0) -> None:
    """Animated chubby orange cat tangled upside-down in clothesline clutching polka-dot boxers."""
    sway = math.sin(t * 4.5) * 14 * scale
    cy = int(cat_y + sway)
    # Clothesline rope
    cv2.line(img, (int(cat_x - 500 * scale), int(cat_y - 230 * scale)), (cat_x, int(cy - 175 * scale)), INK, max(4, int(7 * scale)), cv2.LINE_AA)
    cv2.line(img, (cat_x, int(cy - 175 * scale)), (int(cat_x + 500 * scale), int(cat_y - 230 * scale)), INK, max(4, int(7 * scale)), cv2.LINE_AA)
    # Swishing tail
    tail_x = cat_x + int((150 + math.sin(t * 7.2) * 55) * scale)
    tail_y = cy - int((160 - math.cos(t * 7.2) * 25) * scale)
    _capsule_limb(img, (cat_x + 80 * scale, cy - 80 * scale), (tail_x, tail_y), int(34 * scale), (45, 138, 235), outline=max(3, int(6 * scale)))
    # Chubby body
    _ellipse(img, (cat_x, cy), (145 * scale, 165 * scale), 0, (48, 142, 238), outline=max(3, int(6 * scale)))
    _ellipse(img, (cat_x, cy + 15 * scale), (92 * scale, 110 * scale), 0, (135, 195, 248), outline=0)
    for sy in (-65, -20, 25):
        cv2.line(img, (int(cat_x - 130 * scale), int(cy + sy * scale)), (int(cat_x - 75 * scale), int(cy + (sy + 10) * scale)), (24, 82, 168), max(4, int(11 * scale)), cv2.LINE_AA)
        cv2.line(img, (int(cat_x + 75 * scale), int(cy + (sy + 10) * scale)), (int(cat_x + 130 * scale), int(cy + sy * scale)), (24, 82, 168), max(4, int(11 * scale)), cv2.LINE_AA)
    # Polka-dot boxers held in paws
    _poly(img, [
        (cat_x - 110 * scale, cy - 55 * scale), (cat_x + 110 * scale, cy - 55 * scale),
        (cat_x + 125 * scale, cy + 75 * scale), (cat_x + 12 * scale, cy + 75 * scale),
        (cat_x, cy + 35 * scale), (cat_x - 12 * scale, cy + 75 * scale),
        (cat_x - 125 * scale, cy + 75 * scale),
    ], (242, 242, 246), outline=max(3, int(6 * scale)))
    for px, py, pcol in [(-65, -15, (60, 60, 230)), (55, -10, (220, 140, 40)), (-40, 40, (60, 190, 90)), (48, 38, (60, 60, 230)), (5, -20, (50, 185, 235))]:
        cv2.circle(img, (int(cat_x + px * scale), int(cy + py * scale)), max(4, int(15 * scale)), pcol, -1, cv2.LINE_AA)
    # Upside-down annoyed head
    hx, hy = cat_x, int(cy + 185 * scale)
    _poly(img, [(hx - 85 * scale, hy + 45 * scale), (hx - 115 * scale, hy + 130 * scale), (hx - 25 * scale, hy + 75 * scale)], (48, 142, 238), outline=max(3, int(6 * scale)))
    _poly(img, [(hx + 85 * scale, hy + 45 * scale), (hx + 115 * scale, hy + 130 * scale), (hx + 25 * scale, hy + 75 * scale)], (48, 142, 238), outline=max(3, int(6 * scale)))
    _ellipse(img, (hx, hy), (112 * scale, 92 * scale), 0, (48, 142, 238), outline=max(3, int(6 * scale)))
    blink = (t % 2.4) > 2.25
    for ex in (hx - 44 * scale, hx + 44 * scale):
        if blink:
            cv2.line(img, (int(ex - 26 * scale), int(hy + 10 * scale)), (int(ex + 26 * scale), int(hy + 10 * scale)), INK, max(3, int(6 * scale)), cv2.LINE_AA)
        else:
            _circle(img, (ex, hy + 10 * scale), 28 * scale, (90, 228, 250), outline=max(3, int(5 * scale)))
            cv2.circle(img, (int(ex), int(hy + 10 * scale)), max(3, int(10 * scale)), INK, -1, cv2.LINE_AA)
            _poly(img, [(ex - 30 * scale, hy - 20 * scale), (ex + 30 * scale, hy - 20 * scale), (ex + 30 * scale, hy + 2 * scale), (ex - 30 * scale, hy + 2 * scale)], (48, 142, 238), outline=max(2, int(4 * scale)))
    _poly(img, [(hx - 12 * scale, hy - 25 * scale), (hx + 12 * scale, hy - 25 * scale), (hx, hy - 12 * scale)], (145, 130, 235), outline=3)
    cv2.line(img, (int(hx - 22 * scale), int(hy - 42 * scale)), (int(hx + 22 * scale), int(hy - 42 * scale)), INK, max(3, int(5 * scale)), cv2.LINE_AA)


# =============================================================================
# RICH MULTI-LAYER SCENES (WITH FOREGROUND PROPS FOR REAL ACTIVITIES!)
# =============================================================================

def _render_scene_background(
    scene_id: str,
    t: float,
    has_shadow: bool,
    rain_intensity: float,
    curtain_open: float,
    knock_ripple: bool,
) -> np.ndarray:
    img = np.zeros((H, W, 3), dtype=np.uint8)

    if scene_id == "kost_desk_studying":
        # Cozy-eerie late-night kost room behind Bimo's study desk!
        img[:] = (46, 36, 34)
        # Wall clock showing 02:14 + wall shelf with books
        _circle(img, (175, 310), 62, (182, 180, 174), outline=5)
        cv2.line(img, (175, 310), (206, 294), INK, 5, cv2.LINE_AA)
        cv2.line(img, (175, 310), (175, 265), (45, 45, 165), 4, cv2.LINE_AA)
        # Window right behind Bimo's shoulder (with knock ripples when it knocks!)
        _draw_kost_window(img, 540, 220, 460, 620, t, has_shadow=has_shadow, curtain_open=0.22, knock_ripple=knock_ripple)
        # Warm desk lamp glow cone on left
        cone = img.copy()
        _poly(cone, [(130, 740), (240, 740), (620, 1400), (20, 1400)], (110, 168, 215), outline=0)
        cv2.addWeighted(cone, 0.24, img, 0.76, 0, img)

    elif scene_id == "kost_bed_phone":
        # Dark bedroom corner with bed headboard & wall poster
        img[:] = (40, 32, 34)
        _draw_kost_window(img, 580, 210, 420, 560, t, has_shadow=has_shadow, curtain_open=0.18, knock_ripple=knock_ripple)
        # Bed headboard & pillow behind Bimo
        _poly(img, [(40, 880), (740, 880), (740, 1520), (40, 1520)], (58, 44, 42), outline=6)
        _ellipse(img, (400, 1040), (220, 85), -4, (148, 146, 156), outline=5)

    elif scene_id == "kost_door_corridor":
        # Split view: dark kost room left, CRACKED-OPEN DOOR revealing flickering long hallway right!
        img[:] = (36, 30, 32)
        vx, vy = 690, 780
        # Hallway depth on right half
        _poly(img, [(360, 160), (W, 160), (W, 1560), (360, 1560)], (28, 24, 28), outline=5)
        _poly(img, [(360, 160), (W, 160), (vx + 110, vy - 170), (vx - 110, vy - 170)], (20, 18, 22), outline=4)
        _poly(img, [(360, 1560), (W, 1560), (vx + 110, vy + 210), (vx - 110, vy + 210)], (44, 38, 42), outline=4)
        # Empty neighbor doors along corridor
        _poly(img, [(840, 460), (995, 360), (995, 1320), (840, 1180)], (52, 42, 40), outline=5)
        # Flickering corridor fluorescent bulb!
        on = (int(t * 15) % 9) not in (0, 1, 4)
        col = (225, 240, 245) if on else (45, 45, 50)
        _poly(img, [(605, 250), (785, 250), (765, 282), (625, 282)], col, outline=4)
        if on:
            glow = img.copy()
            _poly(glow, [(610, 282), (780, 282), (960, 1400), (440, 1400)], (145, 165, 180), outline=0)
            cv2.addWeighted(glow, 0.16, img, 0.84, 0, img)
        # Wooden door frame on left edge (swung open!)
        _poly(img, [(0, 140), (370, 140), (370, 1620), (0, 1620)], (48, 36, 36), outline=6)
        _poly(img, [(330, 160), (435, 230), (435, 1540), (330, 1600)], (76, 56, 46), outline=6)
        _circle(img, (415, 920), 16, (180, 170, 120), outline=4)  # Doorknob!

    elif scene_id == "kost_bedroom_dark":
        img[:] = (48, 38, 34)
        _poly(img, [(0, 1360), (W, 1360), (W, H), (0, H)], (34, 26, 26), outline=5)
        for fx in range(0, W, 180):
            cv2.line(img, (fx, 1360), (fx - 90, H), (24, 18, 20), 3)
        _draw_kost_window(img, 450, 250, 520, 680, t, has_shadow=has_shadow, curtain_open=curtain_open, knock_ripple=knock_ripple)
        _poly(img, [(0, 1180), (430, 1180), (400, 1460), (0, 1460)], (64, 52, 68), outline=5)
        swing = math.sin(t * 2.1) * 24
        bx, by = int(540 + swing), 175
        cv2.line(img, (540, 0), (bx, by), INK, 5, cv2.LINE_AA)
        flicker = 0.25 if (int(t * 14) % 19 == 0) else 1.0
        if flicker > 0.5:
            cone = img.copy()
            _poly(cone, [(bx - 22, by + 18), (bx + 22, by + 18), (bx + 430, 1500), (bx - 430, 1500)], (115, 130, 145), outline=0)
            cv2.addWeighted(cone, 0.20, img, 0.80, 0, img)
        _circle(img, (bx, by + 14), 24, (195, 225, 240) if flicker > 0.5 else (65, 65, 70), outline=4)

    elif scene_id in ("kost_window_closeup", "kost_curtain_reveal"):
        img[:] = (34, 26, 26)
        _draw_kost_window(img, 90, 210, 900, 1280, t, has_shadow=has_shadow, curtain_open=curtain_open, knock_ripple=knock_ripple)
        _draw_rain(img, t, max(0.55, rain_intensity))

    elif scene_id == "kost_exterior_rain":
        img[:] = (42, 26, 20)
        _circle(img, (210, 280), 92, (200, 215, 228), outline=0)
        _poly(img, [(320, 260), (W, 200), (W, H), (360, H)], (58, 52, 54), outline=6)
        for fl, wy in enumerate([390, 820, 1250]):
            fill = (105, 135, 155) if fl == 0 else (26, 22, 24)
            _poly(img, [(520, wy), (860, wy - 20), (860, wy + 250), (520, wy + 265)], fill, outline=6)
            if fl == 0 and knock_ripple:
                _draw_knock_ripples(img, 690, wy + 120, t)
        cv2.line(img, (0, 620), (360, 740), INK, 4, cv2.LINE_AA)
        cv2.line(img, (0, 670), (360, 810), INK, 3, cv2.LINE_AA)
        _draw_rain(img, t, max(0.8, rain_intensity))

    elif scene_id in ("village_banana_grove", "village_porch_night", "village_pos_ronda"):
        img[:] = (40, 30, 24)
        _circle(img, (810, 260), 86, (212, 224, 235), outline=0)
        _poly(img, [(0, 1280), (W, 1280), (W, H), (0, H)], (28, 36, 26), outline=5)
        _poly(img, [(380, 1280), (700, 1280), (920, H), (160, H)], (44, 48, 42), outline=4)
        sway = math.sin(t * 2.2) * 26
        for side, tx in [(-1, 140), (1, 930)]:
            _poly(img, [(tx - 32, 1340), (tx + 32, 1340), (tx + 18 + sway * 0.4, 520), (tx - 18 + sway * 0.4, 520)], (30, 48, 32), outline=5)
            for ang in (-35, 10, 55):
                lx, ly = _rot(tx + sway * 0.4, 560, 290, ang if side < 0 else 180 - ang)
                _poly(img, [(tx + sway * 0.4, 550), (lx, ly - 35), (lx + side * 40, ly + 15), (tx + sway * 0.4, 600)], (26, 58, 34), outline=5)
        _draw_rain(img, t, rain_intensity)

    elif scene_id == "twist_cat_clothesline":
        img[:] = (110, 150, 185)
        cx, cy = W // 2, 860
        for r_idx in range(12):
            a1 = r_idx * 30 + t * 25
            _poly(img, [(cx, cy), _rot(cx, cy, 1400, a1), _rot(cx, cy, 1400, a1 + 14)], (145, 195, 235), outline=0)
        cv2.rectangle(img, (40, 160), (W - 40, 1580), (48, 42, 50), 22)
        _draw_tangled_orange_cat(img, W // 2, 860, t, scale=1.0)

    else:  # twist_bimo_cat_reaction — side-by-side interactive comedy staging!
        img[:] = (102, 138, 168)
        # Warm interior room on left + open window with the tangled orange cat visible outside on right!
        _poly(img, [(0, 0), (540, 0), (540, H), (0, H)], (74, 88, 102), outline=0)
        _poly(img, [(520, 220), (1040, 220), (1040, 1340), (520, 1340)], (132, 182, 220), outline=10)
        _draw_tangled_orange_cat(img, 785, 760, t, scale=0.62)

    return img


def _draw_foreground_activity_props(img: np.ndarray, scene_id: str, t: float) -> None:
    """Draw foreground furniture/props IN FRONT of the character so they sit AT the desk or IN bed!"""
    if scene_id == "kost_desk_studying":
        # Wooden study desk surface in foreground
        _poly(img, [(0, 1210), (W, 1210), (W, 1560), (0, 1560)], (64, 52, 74), outline=6)
        _poly(img, [(0, 1210), (W, 1210), (W, 1255), (0, 1255)], (86, 70, 96), outline=5)
        # Open glowing laptop on desk!
        _poly(img, [(260, 1140), (630, 1140), (660, 1245), (230, 1245)], (135, 138, 148), outline=5)
        _poly(img, [(285, 965), (605, 965), (628, 1140), (262, 1140)], (175, 220, 245), outline=6)
        # Screen typing code/essay lines
        for row in range(4):
            w_line = 120 + ((int(t * 10) + row * 37) % 140)
            cv2.line(img, (310, 1005 + row * 28), (310 + w_line, 1005 + row * 28), (95, 135, 160), 6, cv2.LINE_AA)
        # Steaming cup noodle on right of desk!
        _poly(img, [(730, 1110), (855, 1110), (835, 1245), (750, 1245)], (72, 135, 235), outline=5)
        for st_i in range(3):
            sx = 770 + st_i * 22 + int(math.sin(t * 4 + st_i) * 8)
            sy = 1095 - int(((t * 35 + st_i * 20) % 60))
            cv2.circle(img, (sx, sy), 10, (215, 215, 220), 2, cv2.LINE_AA)
        # Desk lamp stand on far left
        _capsule_limb(img, (110, 1240), (140, 820), 16, (90, 95, 105), outline=4)
        _poly(img, [(95, 760), (230, 740), (255, 825), (120, 835)], (75, 125, 175), outline=5)

    elif scene_id == "kost_bed_phone":
        # Rumpled blanket pulled up to chest level in foreground
        _poly(img, [(0, 1220), (W, 1185), (W, H), (0, H)], (78, 62, 86), outline=6)
        cv2.line(img, (120, 1290), (880, 1265), (56, 44, 64), 5, cv2.LINE_AA)


# =============================================================================
# ARTICULATED 2D CHARACTER RIGS WITH REAL WORLD ACTIONS & PROPS
# =============================================================================

def _draw_broomstick(img: np.ndarray, hand_pt: tuple[float, float], angle_deg: float, scale: float) -> None:
    """Draw iconic Indonesian sapu ijuk (broomstick) held by Bimo!"""
    p_bot = _rot(hand_pt[0], hand_pt[1], 190 * scale, angle_deg + 180)
    p_top = _rot(hand_pt[0], hand_pt[1], 290 * scale, angle_deg)
    _capsule_limb(img, p_bot, p_top, int(18 * scale), (96, 132, 175), outline=4)
    # Bristle fan at top
    b1 = _rot(p_top[0], p_top[1], 95 * scale, angle_deg - 28)
    b2 = _rot(p_top[0], p_top[1], 105 * scale, angle_deg)
    b3 = _rot(p_top[0], p_top[1], 95 * scale, angle_deg + 28)
    _poly(img, [p_top, b1, b2, b3], (52, 46, 44), outline=5)


def _draw_character_rig(
    img: np.ndarray,
    protagonist_id: str,
    action: str,
    phase: str,
    t: float,
    local_t: float,
    mouth_open: float,
    cx: float,
    cy: float,
    scale: float = 1.0,
) -> None:
    is_slamet = protagonist_id == "pak_slamet"
    skin = (100, 142, 204) if is_slamet else (114, 156, 218)
    shirt = (138, 174, 200) if is_slamet else (88, 80, 46)
    shirt_shadow = (106, 142, 168) if is_slamet else (62, 56, 32)

    panic_speed = 9.0 if action in ("tremble_sweat", "recoil_terrified", "yank_curtain", "hold_broom_ready") else 3.2
    breath_y = math.sin(t * panic_speed) * (9.0 if phase == "horror" else 5.0) * scale
    walk_bob = abs(math.sin(t * 7.8)) * 20.0 * scale if action == "walk_across_room" else 0.0
    recoil_x = -50.0 * min(1.0, local_t * 3.0) * scale if action == "recoil_terrified" else 0.0
    tremble_x = math.sin(t * 46.0) * 6.0 * scale if action in ("tremble_sweat", "recoil_terrified") else 0.0
    droop_y = 22.0 * min(1.0, local_t * 2.2) * scale if action in ("deadpan_facepalm", "drop_broom_deadpan") else 0.0

    bx = cx + recoil_x + tremble_x
    by = cy + breath_y - walk_bob + droop_y

    # --- LEGS (hidden naturally when seated at desk or in bed) ---
    if action not in ("typing_laptop", "freeze_at_desk", "scroll_phone_bed"):
        hip_y = by + 235 * scale
        leg_swing = math.sin(t * 7.8) * 38 * scale if action == "walk_across_room" else 0.0
        _capsule_limb(img, (bx - 52 * scale, hip_y), (bx - 58 * scale + leg_swing, hip_y + 270 * scale), int(58 * scale), (56, 46, 42))
        _capsule_limb(img, (bx + 52 * scale, hip_y), (bx + 58 * scale - leg_swing, hip_y + 270 * scale), int(58 * scale), (48, 38, 36))

    # --- TORSO ---
    _poly(img, [
        (bx - 128 * scale, by - 45 * scale), (bx + 128 * scale, by - 45 * scale),
        (bx + 146 * scale, by + 255 * scale), (bx - 146 * scale, by + 255 * scale),
    ], shirt, outline=max(3, int(6 * scale)))
    _poly(img, [
        (bx + 42 * scale, by - 42 * scale), (bx + 126 * scale, by - 42 * scale),
        (bx + 142 * scale, by + 252 * scale), (bx + 55 * scale, by + 252 * scale),
    ], shirt_shadow, outline=0)

    if is_slamet:
        _poly(img, [
            (bx - 122 * scale, by - 50 * scale), (bx - 42 * scale, by - 48 * scale),
            (bx + 92 * scale, by + 252 * scale), (bx + 18 * scale, by + 252 * scale),
        ], (46, 56, 138), outline=max(3, int(5 * scale)))
        for by_btn in (15, 75, 135):
            cv2.circle(img, (int(bx), int(by + by_btn * scale)), max(3, int(6 * scale)), INK, -1)
    else:
        _ellipse(img, (bx, by - 42 * scale), (96 * scale, 34 * scale), 0, shirt_shadow, outline=max(3, int(5 * scale)))
        sw = math.sin(t * 5.0) * 6 * scale
        cv2.line(img, (int(bx - 32 * scale), int(by - 20 * scale)), (int(bx - 36 * scale + sw), int(by + 115 * scale)), (242, 242, 246), max(3, int(8 * scale)), cv2.LINE_AA)
        cv2.line(img, (int(bx + 32 * scale), int(by - 20 * scale)), (int(bx + 36 * scale + sw), int(by + 115 * scale)), (242, 242, 246), max(3, int(8 * scale)), cv2.LINE_AA)
        _poly(img, [(bx - 92 * scale, by + 135 * scale), (bx + 92 * scale, by + 135 * scale), (bx + 108 * scale, by + 225 * scale), (bx - 108 * scale, by + 225 * scale)], shirt_shadow, outline=max(3, int(4 * scale)))

    # --- ARTICULATED ARMS & HANDS PER REAL-WORLD ACTIVITY ---
    l_sh = (bx - 126 * scale, by - 12 * scale)
    r_sh = (bx + 126 * scale, by - 12 * scale)
    arm_w = max(16, int(44 * scale))

    if action == "typing_laptop":
        # Hands actively typing up & down on keyboard!
        tap_l = math.sin(t * 22.0) * 14 * scale
        tap_r = math.cos(t * 22.0) * 14 * scale
        l_elb = (bx - 165 * scale, by + 105 * scale)
        l_hand = (bx - 70 * scale, by + 175 * scale + tap_l)
        r_elb = (bx + 165 * scale, by + 105 * scale)
        r_hand = (bx + 70 * scale, by + 175 * scale + tap_r)
    elif action == "freeze_at_desk":
        # Hands frozen stiff hovering over keyboard!
        l_elb = (bx - 160 * scale, by + 95 * scale)
        l_hand = (bx - 75 * scale, by + 135 * scale)
        r_elb = (bx + 160 * scale, by + 95 * scale)
        r_hand = (bx + 75 * scale, by + 135 * scale)
    elif action == "scroll_phone_bed":
        # Holding glowing smartphone in front of chest!
        l_elb = (bx - 145 * scale, by + 95 * scale)
        l_hand = (bx - 24 * scale, by + 115 * scale)
        r_elb = (bx + 145 * scale, by + 95 * scale)
        r_hand = (bx + 36 * scale, by + 115 * scale + math.sin(t * 5.0) * 8 * scale)
    elif action == "peek_open_door":
        # Right hand gripping door edge, body leaning into corridor!
        l_elb = _rot(l_sh[0], l_sh[1], 125 * scale, 120)
        l_hand = _rot(l_elb[0], l_elb[1], 105 * scale, 85)
        r_elb = (bx + 150 * scale, by + 25 * scale)
        r_hand = (bx + 205 * scale, by - 15 * scale)
    elif action in ("walk_across_room", "hold_broom_ready"):
        # Carrying sapu ijuk raised ready like a weapon!
        bob = math.sin(t * 7.8) * 12 * scale if action == "walk_across_room" else math.sin(t * 20) * 4 * scale
        l_elb = (bx - 120 * scale, by + 85 * scale)
        l_hand = (bx + 25 * scale, by + 65 * scale + bob)
        r_elb = (bx + 155 * scale, by + 45 * scale)
        r_hand = (bx + 115 * scale, by - 25 * scale + bob)
    elif action == "shine_flashlight":
        l_elb = _rot(l_sh[0], l_sh[1], 125 * scale, 122)
        l_hand = _rot(l_elb[0], l_elb[1], 110 * scale, 55)
        sweep = math.sin(t * 2.4) * 22
        r_elb = _rot(r_sh[0], r_sh[1], 125 * scale, 28 + sweep * 0.5)
        r_hand = _rot(r_elb[0], r_elb[1], 125 * scale, -18 + sweep)
    elif action in ("reach_curtain", "yank_curtain"):
        pull = min(1.0, local_t * 2.4) if action == "yank_curtain" else min(1.0, local_t * 1.1)
        l_elb = _rot(l_sh[0], l_sh[1], 120 * scale, 125)
        l_hand = _rot(l_elb[0], l_elb[1], 105 * scale, 70)
        r_elb = _rot(r_sh[0], r_sh[1], 130 * scale, 15 - pull * 45)
        r_hand = _rot(r_elb[0], r_elb[1], 130 * scale, -25 - pull * 65)
    elif action == "recoil_terrified":
        l_elb = _rot(l_sh[0], l_sh[1], 125 * scale, -155 + math.sin(t * 30) * 6)
        l_hand = _rot(l_elb[0], l_elb[1], 115 * scale, -110)
        r_elb = _rot(r_sh[0], r_sh[1], 125 * scale, -25 + math.sin(t * 30) * 6)
        r_hand = _rot(r_elb[0], r_elb[1], 115 * scale, -70)
    elif action in ("deadpan_facepalm", "drop_broom_deadpan"):
        raise_p = min(1.0, local_t * 2.5)
        l_elb = _rot(l_sh[0], l_sh[1], 125 * scale, 118)
        l_hand = _rot(l_elb[0], l_elb[1], 115 * scale, 92)
        r_elb = (bx + 150 * scale, by + (60 - 90 * raise_p) * scale)
        r_hand = (bx + (115 - 125 * raise_p) * scale, by + (140 - 335 * raise_p) * scale)
    else:  # tremble_sweat
        jit = math.sin(t * 36.0) * 8
        l_elb = _rot(l_sh[0], l_sh[1], 120 * scale, 138 + jit)
        l_hand = _rot(l_elb[0], l_elb[1], 110 * scale, -35 + jit)
        r_elb = _rot(r_sh[0], r_sh[1], 120 * scale, 42 - jit)
        r_hand = _rot(r_elb[0], r_elb[1], 110 * scale, -145 - jit)

    # Draw held props BEHIND hands when appropriate
    if action in ("walk_across_room", "hold_broom_ready"):
        _draw_broomstick(img, r_hand, -62 + math.sin(t * 6) * 4, scale)
    elif action == "drop_broom_deadpan":
        # Broom slowly lowering in left hand as Bimo gives up!
        drop_ang = -60 + min(1.0, local_t * 1.8) * 140
        _draw_broomstick(img, l_hand, drop_ang, scale)

    _capsule_limb(img, l_sh, l_elb, arm_w, shirt)
    _capsule_limb(img, l_elb, l_hand, int(arm_w * 0.9), shirt)
    _circle(img, l_hand, 30 * scale, skin, outline=max(3, int(5 * scale)))

    if action not in ("deadpan_facepalm", "drop_broom_deadpan"):
        _capsule_limb(img, r_sh, r_elb, arm_w, shirt)
        _capsule_limb(img, r_elb, r_hand, int(arm_w * 0.9), shirt)
        _circle(img, r_hand, 30 * scale, skin, outline=max(3, int(5 * scale)))
        if action == "scroll_phone_bed":
            # Glowing blue smartphone illuminating Bimo's face!
            px, py = int(bx + 6 * scale), int(by + 78 * scale)
            _poly(img, [(px - 32 * scale, py - 52 * scale), (px + 32 * scale, py - 52 * scale), (px + 32 * scale, py + 52 * scale), (px - 32 * scale, py + 52 * scale)], (220, 240, 255), outline=5)
            glow = img.copy()
            cv2.circle(glow, (px, py - 140), int(210 * scale), (200, 170, 120), -1)
            cv2.addWeighted(glow, 0.14, img, 0.86, 0, img)
        elif action == "shine_flashlight":
            fx, fy = r_hand
            aim = math.degrees(math.atan2(r_hand[1] - r_elb[1], r_hand[0] - r_elb[0]))
            tip = _rot(fx, fy, 68 * scale, aim)
            cone = img.copy()
            _poly(cone, [tip, _rot(tip[0], tip[1], 680 * scale, aim - 22), _rot(tip[0], tip[1], 680 * scale, aim + 22)], (165, 225, 250), outline=0)
            cv2.addWeighted(cone, 0.28, img, 0.72, 0, img)
            _capsule_limb(img, (fx, fy), tip, int(24 * scale), (135, 138, 145), outline=4)

    # --- NECK & HEAD ---
    head_nod = math.sin(t * 4.5) * 6 * scale + mouth_open * 6 * scale
    head_turn = (
        18 * scale if action in ("freeze_at_desk", "peek_open_door")
        else (math.sin(t * 2.5) * 14 * scale if action == "tremble_sweat" else 0.0)
    )
    hx = bx + head_turn
    hy = by - 188 * scale + head_nod

    _capsule_limb(img, (bx, by - 45 * scale), (hx, hy + 110 * scale), int(46 * scale), skin, outline=max(3, int(5 * scale)))
    _circle(img, (hx - 146 * scale, hy + 8 * scale), 32 * scale, skin, outline=max(3, int(5 * scale)))
    _circle(img, (hx + 146 * scale, hy + 8 * scale), 32 * scale, skin, outline=max(3, int(5 * scale)))
    _ellipse(img, (hx, hy), (152 * scale, 162 * scale), 0, skin, outline=max(3, int(6 * scale)))

    # --- HAIR / PECI ---
    if is_slamet:
        pop = -22 * scale if action == "recoil_terrified" else 0.0
        _poly(img, [
            (hx - 132 * scale, hy - 78 * scale + pop), (hx - 118 * scale, hy - 210 * scale + pop),
            (hx + 118 * scale, hy - 210 * scale + pop), (hx + 132 * scale, hy - 78 * scale + pop),
        ], (28, 26, 34), outline=max(3, int(6 * scale)))
    else:
        _poly(img, [
            (hx - 152 * scale, hy - 35 * scale), (hx - 165 * scale, hy - 115 * scale),
            (hx - 108 * scale, hy - 165 * scale), (hx - 60 * scale, hy - 218 * scale),
            (hx - 12 * scale, hy - 180 * scale), (hx + 45 * scale, hy - 222 * scale),
            (hx + 88 * scale, hy - 172 * scale), (hx + 158 * scale, hy - 128 * scale),
            (hx + 152 * scale, hy - 35 * scale), (hx + 110 * scale, hy - 82 * scale),
            (hx + 30 * scale, hy - 112 * scale), (hx - 48 * scale, hy - 90 * scale),
            (hx - 115 * scale, hy - 76 * scale),
        ], (26, 24, 30), outline=max(3, int(6 * scale)))

    # --- EYES (LOOKING AT LAPTOP / PHONE / WINDOW / CAT!) ---
    blink = (t % 3.0) > 2.86 and action not in ("recoil_terrified", "freeze_at_desk")
    pupil_dx = 15 * scale if action in ("freeze_at_desk", "peek_open_door", "reach_curtain", "drop_broom_deadpan") else (0.0 if action == "typing_laptop" else math.sin(t * 2.5) * 9 * scale)
    pupil_dy = 12 * scale if action in ("typing_laptop", "scroll_phone_bed") else 0.0
    pupil_r = 10 * scale if action in ("recoil_terrified", "tremble_sweat", "freeze_at_desk") else 17 * scale

    for side, ex in [(-1, hx - 56 * scale), (1, hx + 56 * scale)]:
        ey = hy - 12 * scale
        if blink:
            cv2.line(img, (int(ex - 30 * scale), int(ey)), (int(ex + 30 * scale), int(ey)), INK, max(3, int(6 * scale)), cv2.LINE_AA)
        else:
            _ellipse(img, (ex, ey), (36 * scale, 42 * scale), 0, (246, 246, 250), outline=max(3, int(5 * scale)))
            _circle(img, (ex + pupil_dx, ey + pupil_dy), pupil_r, INK, outline=0)
            cv2.circle(img, (int(ex + pupil_dx - 5 * scale), int(ey + pupil_dy - 5 * scale)), max(2, int(5 * scale)), (255, 255, 255), -1, cv2.LINE_AA)
            if action in ("deadpan_facepalm", "drop_broom_deadpan") or phase == "comedy":
                _poly(img, [(ex - 38 * scale, ey - 45 * scale), (ex + 38 * scale, ey - 45 * scale), (ex + 38 * scale, ey - 2 * scale), (ex - 38 * scale, ey - 2 * scale)], skin, outline=max(2, int(4 * scale)))

        brow_y = ey - 56 * scale
        if action in ("deadpan_facepalm", "drop_broom_deadpan") or phase == "comedy":
            cv2.line(img, (int(ex - 34 * scale), int(brow_y + 12 * scale)), (int(ex + 34 * scale), int(brow_y + 12 * scale)), INK, max(4, int(9 * scale)), cv2.LINE_AA)
        elif action == "typing_laptop":
            cv2.line(img, (int(ex - 28 * scale), int(brow_y + 4 * scale)), (int(ex + 28 * scale), int(brow_y + 4 * scale)), INK, max(4, int(8 * scale)), cv2.LINE_AA)
        else:
            cv2.line(img, (int(ex - 32 * scale), int(brow_y + side * 12 * scale)), (int(ex + 32 * scale), int(brow_y - side * 14 * scale)), INK, max(4, int(9 * scale)), cv2.LINE_AA)

    cv2.line(img, (int(hx), int(hy + 12 * scale)), (int(hx + 10 * scale), int(hy + 38 * scale)), INK, max(3, int(5 * scale)), cv2.LINE_AA)
    cv2.line(img, (int(hx + 10 * scale), int(hy + 38 * scale)), (int(hx - 4 * scale), int(hy + 44 * scale)), INK, max(3, int(5 * scale)), cv2.LINE_AA)

    if is_slamet:
        _poly(img, [(hx - 48 * scale, hy + 68 * scale), (hx - 15 * scale, hy + 52 * scale), (hx + 15 * scale, hy + 52 * scale), (hx + 48 * scale, hy + 68 * scale), (hx + 34 * scale, hy + 76 * scale), (hx - 34 * scale, hy + 76 * scale)], (48, 46, 52), outline=3)

    # --- AUDIO-DRIVEN LIP-SYNC MOUTH ---
    my = hy + (96 if is_slamet else 84) * scale
    if action == "recoil_terrified":
        _ellipse(img, (hx, my), (36 * scale, (36 + mouth_open * 24) * scale), 0, (42, 32, 115), outline=max(3, int(5 * scale)))
    elif mouth_open > 0.14:
        mh = (10 + mouth_open * 38) * scale
        mw = (28 + mouth_open * 16) * scale
        _ellipse(img, (hx, my), (mw, mh), 0, (46, 36, 118), outline=max(3, int(5 * scale)))
        if mh > 18 * scale:
            _ellipse(img, (hx, my + mh * 0.45), (mw * 0.65, mh * 0.38), 0, (112, 92, 195), outline=0)
        _poly(img, [(hx - mw * 0.7, my - mh * 0.72), (hx + mw * 0.7, my - mh * 0.72), (hx + mw * 0.55, my - mh * 0.25), (hx - mw * 0.55, my - mh * 0.25)], (245, 245, 248), outline=0)
    else:
        if phase == "horror" and action != "typing_laptop":
            cv2.ellipse(img, (int(hx), int(my + 12 * scale)), (int(28 * scale), int(12 * scale)), 0, 195, 345, INK, max(3, int(6 * scale)), cv2.LINE_AA)
        else:
            cv2.line(img, (int(hx - 32 * scale), int(my)), (int(hx + 32 * scale), int(my - 4 * scale)), INK, max(3, int(6 * scale)), cv2.LINE_AA)

    if phase == "horror" and action in ("tremble_sweat", "recoil_terrified", "freeze_at_desk", "reach_curtain", "hold_broom_ready"):
        drop_y = hy - 75 * scale + ((t * 68) % 115) * scale
        drop_x = hx + 112 * scale
        _poly(img, [(drop_x, drop_y - 24 * scale), (drop_x + 14 * scale, drop_y + 8 * scale), (drop_x, drop_y + 20 * scale), (drop_x - 14 * scale, drop_y + 8 * scale)], (245, 215, 130), outline=3)

    if action in ("deadpan_facepalm", "drop_broom_deadpan"):
        _capsule_limb(img, r_sh, r_elb, arm_w, shirt)
        _capsule_limb(img, r_elb, r_hand, int(arm_w * 0.9), shirt)
        _ellipse(img, r_hand, (44 * scale, 54 * scale), -18, skin, outline=max(3, int(5 * scale)))


# =============================================================================
# DYNAMIC CINEMATOGRAPHY & STREAMING RENDER
# =============================================================================

def _apply_camera_framing(frame: np.ndarray, camera_angle: str, phase: str, t: float, progress: float, lightning: bool) -> np.ndarray:
    zoom = 1.02
    tx, ty = 0.0, 0.0
    rot_deg = 0.0

    if camera_angle == "wide_establishing":
        zoom = 1.00 + 0.05 * progress
    elif camera_angle == "medium_shot":
        zoom = 1.06 + 0.07 * progress
    elif camera_angle == "closeup_face":
        zoom = 1.38 + 0.12 * progress
        ty = -110
    elif camera_angle == "dutch_tilt_tension":
        zoom = 1.15 + 0.10 * progress
        rot_deg = -6.0 + math.sin(t * 2.5) * 1.5
    elif camera_angle == "low_angle_dread":
        zoom = 1.18 + 0.10 * progress
        ty = 70
    elif camera_angle == "over_the_shoulder":
        zoom = 1.16 + 0.08 * progress
        tx = 45 * (progress - 0.5)
    elif camera_angle == "reveal_snap_zoom":
        zoom = 1.24 - 0.20 * min(1.0, progress * 3.5)

    if phase == "horror":
        tx += math.sin(t * 3.5) * 7.0
        ty += math.cos(t * 4.1) * 6.0

    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), rot_deg, zoom)
    M[0, 2] += tx
    M[1, 2] += ty
    out = cv2.warpAffine(frame, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    if lightning and (0.28 < progress < 0.34 or 0.38 < progress < 0.42):
        out = cv2.convertScaleAbs(out, alpha=1.55, beta=68)

    if phase == "horror":
        yy, xx = np.ogrid[:H, :W]
        dist = ((xx - W / 2.0) / (W * 0.64)) ** 2 + ((yy - H / 2.0) / (H * 0.64)) ** 2
        mask = np.clip(1.0 - 0.55 * dist, 0.36, 1.0).astype(np.float32)
        out = (out.astype(np.float32) * mask[:, :, None]).astype(np.uint8)

    return out


def render_animated_episode(
    storyboard: dict[str, Any],
    vo_full_path: Path,
    out_raw_mp4: Path,
    ffmpeg_bin: str = "ffmpeg",
) -> dict[str, Any]:
    env = _load_audio_envelope(vo_full_path, fps=FPS)
    protagonist_id = storyboard["protagonist_id"]

    out_raw_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin, "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}",
        "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "fast",
        "-crf", "19",
        str(out_raw_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    global_frame = 0
    total_shots = len(storyboard["shots"])
    distinct_scenes: set[str] = set()

    for idx, shot in enumerate(storyboard["shots"], start=1):
        dur = max(2.2, float(shot.get("duration_sec", 4.5)))
        n_frames = max(45, int(round(dur * FPS)))
        scene_id = shot.get("scene_id", "kost_bedroom_dark")
        action = shot.get("character_action", "typing_laptop")
        camera = shot.get("camera_angle", "medium_shot")
        phase = shot.get("phase", "horror")
        has_shadow = bool(shot.get("has_shadow_entity", False))
        knock_ripple = bool(shot.get("knock_ripple", False))
        lightning = bool(shot.get("lightning_flash", False))
        rain = float(shot.get("rain_intensity", 0.5))
        char_visible = bool(shot.get("character_visible", True)) and scene_id not in (
            "twist_cat_clothesline",
            "kost_exterior_rain",
            "kost_window_closeup",
        )
        distinct_scenes.add(f"{scene_id}:{action}")

        for f in range(n_frames):
            local_t = f / float(FPS)
            progress = f / float(max(1, n_frames - 1))
            t = global_frame / float(FPS)
            mouth = float(env[min(global_frame, len(env) - 1)])

            curtain_open = 1.0 if phase == "comedy" else (min(1.0, progress * 2.5) if action == "yank_curtain" else 0.16)
            frame = _render_scene_background(scene_id, t, has_shadow, rain, curtain_open, knock_ripple)

            if char_visible:
                # Real spatial staging inside the room!
                if scene_id == "kost_desk_studying":
                    char_x, char_y, char_scale = W * 0.42, H * 0.57, 0.96
                elif scene_id == "kost_bed_phone":
                    char_x, char_y, char_scale = W * 0.38, H * 0.60, 0.98
                elif scene_id == "kost_door_corridor":
                    char_x, char_y, char_scale = W * (0.28 + 0.08 * min(1.0, progress * 2.0)), H * 0.56, 0.94
                elif action == "walk_across_room":
                    # Physically walks from left side of room across to right toward window!
                    char_x, char_y, char_scale = W * (0.24 + 0.44 * progress), H * 0.56, 0.92
                elif scene_id == "twist_bimo_cat_reaction":
                    # Stands on left half interacting directly with the orange cat visible on right!
                    char_x, char_y, char_scale = W * 0.29, H * 0.58, 0.88
                else:
                    char_x, char_y, char_scale = W * 0.48, H * 0.56, 0.96

                _draw_character_rig(
                    frame,
                    protagonist_id=protagonist_id,
                    action=action,
                    phase=phase,
                    t=t,
                    local_t=local_t,
                    mouth_open=mouth,
                    cx=char_x,
                    cy=char_y,
                    scale=char_scale,
                )

            # Draw foreground desk / laptop / noodles / bed blanket IN FRONT of character!
            _draw_foreground_activity_props(frame, scene_id, t)

            framed = _apply_camera_framing(frame, camera, phase, t, progress, lightning)
            proc.stdin.write(framed.tobytes())
            global_frame += 1

        print(f"[rig_engine_2d] Rendered Shot {idx}/{total_shots} ({scene_id} | {action} | {camera})", flush=True)

    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg encoding failed with code {proc.returncode}")

    return {
        "engine": "rig_engine_2d_v5_30fps",
        "total_shots": total_shots,
        "total_frames": global_frame,
        "distinct_compositions": len(distinct_scenes),
    }
