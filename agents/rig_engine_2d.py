"""True 30 FPS 2D Articulated Puppet Rig & Multi-Location Cinematic Animation Engine.

100% GPU-free, 100% consistent character IP (Bimo for Kota, Pak Slamet for Desa),
audio-driven lip-sync mouth, moving hands/arms/torso/head/eyes/sweat, dynamic
volumetric flashlight, animated rain/fog/flickering lamps/lightning, and animated
comedy twist rigs.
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
    """Compute normalized 0..1 per-frame voice loudness envelope for real-time lip-sync."""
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
    # Smooth slightly for natural jaw inertia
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
# MULTI-LAYER ILLUSTRATED INDONESIAN SCENES (WITH LIVE WEATHER & LIGHTING)
# =============================================================================

def _draw_rain(img: np.ndarray, t: float, intensity: float) -> None:
    if intensity <= 0.05:
        return
    count = int(55 * intensity)
    overlay = img.copy()
    for i in range(count):
        seed = (i * 2654435761) & 0xFFFFFFFF
        x0 = ((seed % W) + int(t * (220 + (i % 7) * 28))) % (W + 200) - 100
        y0 = (((seed >> 10) % H) + int(t * (1150 + (i % 5) * 140))) % (H + 200) - 100
        length = 34 + (i % 4) * 12
        cv2.line(overlay, (x0, y0), (x0 - int(length * 0.22), y0 + length), (205, 195, 175), 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.32 * min(1.0, intensity), img, 1.0 - 0.32 * min(1.0, intensity), 0, img)


def _draw_drifting_fog(img: np.ndarray, t: float, alpha: float = 0.24) -> None:
    fog = np.zeros_like(img)
    for k in range(5):
        cx = int(((k * 310 + t * (28 + k * 9)) % (W + 500)) - 250)
        cy = int(H * (0.68 + 0.07 * (k % 3)))
        cv2.ellipse(fog, (cx, cy), (380, 110), 0, 0, 360, (185, 175, 160), -1, cv2.LINE_AA)
    fog = cv2.GaussianBlur(fog, (91, 91), 0)
    cv2.addWeighted(fog, alpha, img, 1.0, 0, img)


def _draw_shadow_entity_at_window(img: np.ndarray, wx: int, wy: int, ww: int, wh: int, t: float) -> None:
    """Creepy dark silhouette with faint pale eyes & tapping fingers behind window glass."""
    sway = math.sin(t * 1.9) * 12
    cx = int(wx + ww * 0.56 + sway)
    cy = int(wy + wh * 0.52)
    sil = img.copy()
    # Hunched dark head + shoulders
    cv2.ellipse(sil, (cx, cy - 55), (68, 82), 0, 0, 360, (12, 10, 16), -1, cv2.LINE_AA)
    cv2.ellipse(sil, (cx, cy + 120), (140, 145), 0, 0, 360, (12, 10, 16), -1, cv2.LINE_AA)
    # Tapping claw hand against the glass
    tap = int(abs(math.sin(t * 7.5)) * 10)
    hx, hy = cx - 95, cy + 35 - tap
    cv2.ellipse(sil, (hx, hy), (22, 28), -15, 0, 360, (24, 22, 32), -1, cv2.LINE_AA)
    for fi in range(-2, 3):
        cv2.line(sil, (hx + fi * 8, hy - 18), (hx + fi * 10, hy - 48), (24, 22, 32), 6, cv2.LINE_AA)
    cv2.addWeighted(sil, 0.82, img, 0.18, 0, img)
    # Faint pale eerie eyes peering in
    if math.sin(t * 2.3) > -0.7:
        cv2.circle(img, (cx - 22, cy - 60), 6, (215, 225, 235), -1, cv2.LINE_AA)
        cv2.circle(img, (cx + 18, cy - 60), 6, (215, 225, 235), -1, cv2.LINE_AA)


def _draw_kost_window(img: np.ndarray, wx: int, wy: int, ww: int, wh: int, t: float, has_shadow: bool, curtain_open: float) -> None:
    # Night sky gradient inside window
    cv2.rectangle(img, (wx, wy), (wx + ww, wy + wh), (48, 30, 22), -1)
    cv2.rectangle(img, (wx, wy + wh // 2), (wx + ww, wy + wh), (32, 22, 18), -1)
    # Pale full moon
    mx, my = wx + int(ww * 0.25), wy + int(wh * 0.22)
    cv2.circle(img, (mx, my), 56, (210, 225, 235), -1, cv2.LINE_AA)
    cv2.circle(img, (mx + 14, my - 10), 14, (185, 200, 212), -1, cv2.LINE_AA)
    # Drifting cloud
    clx = wx + int(((t * 18) % (ww + 160)) - 80)
    cv2.ellipse(img, (clx, my + 24), (85, 22), 0, 0, 360, (68, 52, 46), -1, cv2.LINE_AA)
    # Distant Indonesian rooftops
    _poly(img, [(wx, wy + wh), (wx, wy + wh - 110), (wx + ww * 0.35, wy + wh - 155), (wx + ww * 0.65, wy + wh - 95), (wx + ww, wy + wh - 140), (wx + ww, wy + wh)], (20, 16, 18), outline=3)
    # Animated rain droplets sliding down glass
    for i in range(18):
        rx = wx + 20 + (i * 73) % max(1, ww - 40)
        ry = wy + int(((i * 97 + t * (160 + (i % 4) * 35)) % max(1, wh - 30)))
        cv2.line(img, (rx, ry), (rx - 4, ry + 26), (170, 160, 145), 2, cv2.LINE_AA)
    if has_shadow:
        _draw_shadow_entity_at_window(img, wx, wy, ww, wh, t)
    # Window wooden grid bars
    cv2.rectangle(img, (wx, wy), (wx + ww, wy + wh), (38, 32, 40), 14)
    cv2.line(img, (wx + ww // 2, wy), (wx + ww // 2, wy + wh), (38, 32, 40), 10)
    cv2.line(img, (wx, wy + wh // 2), (wx + ww, wy + wh // 2), (38, 32, 40), 10)
    cv2.rectangle(img, (wx, wy), (wx + ww, wy + wh), INK, 6)
    # Curtains (curtain_open: 0.0 closed -> 1.0 wide open)
    cw = int(ww * (0.48 - 0.36 * curtain_open))
    sway = int(math.sin(t * 2.6) * 8)
    _poly(img, [(wx - 18, wy - 14), (wx + cw, wy - 14), (wx + cw + sway, wy + wh + 35), (wx - 22, wy + wh + 35)], (72, 62, 78), outline=5)
    _poly(img, [(wx + ww - cw, wy - 14), (wx + ww + 18, wy - 14), (wx + ww + 22, wy + wh + 35), (wx + ww - cw - sway, wy + wh + 35)], (65, 55, 70), outline=5)


def _render_scene_background(
    scene_id: str,
    t: float,
    phase: str,
    has_shadow: bool,
    rain_intensity: float,
    curtain_open: float,
) -> np.ndarray:
    img = np.zeros((H, W, 3), dtype=np.uint8)

    if scene_id == "kost_bedroom_dark":
        # Cold indigo night kost bedroom
        img[:] = (52, 40, 36)
        # Floor
        _poly(img, [(0, 1340), (W, 1340), (W, H), (0, H)], (36, 28, 28), outline=5)
        for fx in range(0, W, 180):
            cv2.line(img, (fx, 1340), (fx - 90, H), (26, 20, 22), 3)
        # Wall poster & clock showing 02:17
        _circle(img, (185, 340), 66, (180, 178, 170), outline=5)
        cv2.line(img, (185, 340), (218, 322), INK, 5, cv2.LINE_AA)
        cv2.line(img, (185, 340), (185, 290), (45, 45, 160), 4, cv2.LINE_AA)
        # Window on back-right
        _draw_kost_window(img, 420, 260, 520, 690, t, has_shadow=has_shadow, curtain_open=curtain_open)
        # Kost bed on left
        _poly(img, [(0, 1180), (470, 1180), (440, 1460), (0, 1460)], (64, 52, 68), outline=5)
        _ellipse(img, (165, 1185), (125, 42), -5, (155, 152, 160), outline=5)
        # Study desk + desk fan on right
        _poly(img, [(730, 1130), (W, 1130), (W, 1460), (760, 1460)], (48, 42, 58), outline=5)
        # Swinging ceiling bulb with flicker light cone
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
        _draw_kost_window(img, 90, 210, 900, 1280, t, has_shadow=has_shadow, curtain_open=curtain_open)
        _draw_rain(img, t, max(0.5, rain_intensity))

    elif scene_id == "kost_exterior_rain":
        # Deep stormy night sky
        img[:] = (42, 26, 20)
        _circle(img, (210, 280), 92, (200, 215, 228), outline=0)
        # 3-story Indonesian kost building facade on right (zero balcony!)
        _poly(img, [(320, 260), (W, 200), (W, H), (360, H)], (58, 52, 54), outline=6)
        # 3 floors of windows (top floor lit dimly!)
        for fl, wy in enumerate([390, 820, 1250]):
            fill = (105, 135, 155) if fl == 0 else (26, 22, 24)
            _poly(img, [(520, wy), (860, wy - 20), (860, wy + 250), (520, wy + 265)], fill, outline=6)
            if fl == 0 and has_shadow:
                _draw_shadow_entity_at_window(img, 520, wy, 340, 260, t)
        # Distant roofs & power wires
        cv2.line(img, (0, 620), (360, 740), INK, 4, cv2.LINE_AA)
        cv2.line(img, (0, 670), (360, 810), INK, 3, cv2.LINE_AA)
        _draw_rain(img, t, max(0.75, rain_intensity))
        _draw_drifting_fog(img, t, 0.22)

    elif scene_id == "kost_corridor_flicker":
        # 1-point perspective creepy boarding house hallway
        img[:] = (36, 30, 32)
        vx, vy = W // 2, 760
        _poly(img, [(0, 0), (W, 0), (vx + 180, vy - 200), (vx - 180, vy - 200)], (26, 22, 26), outline=5)
        _poly(img, [(0, H), (W, H), (vx + 180, vy + 240), (vx - 180, vy + 240)], (44, 38, 42), outline=5)
        # Far door
        _poly(img, [(vx - 130, vy - 180), (vx + 130, vy - 180), (vx + 130, vy + 240), (vx - 130, vy + 240)], (22, 18, 22), outline=6)
        # Side doors
        _poly(img, [(55, 420), (260, 560), (260, 1280), (55, 1500)], (52, 42, 40), outline=5)
        _poly(img, [(W - 260, 560), (W - 55, 420), (W - 55, 1500), (W - 260, 1280)], (52, 42, 40), outline=5)
        # Flickering ceiling fluorescent bar
        on = (int(t * 16) % 11) not in (0, 1, 5)
        col = (220, 235, 240) if on else (50, 50, 55)
        _poly(img, [(410, 175), (670, 175), (645, 210), (435, 210)], col, outline=4)
        if has_shadow:
            _circle(img, (vx, vy - 20), 48, (10, 8, 12), outline=0)
            _ellipse(img, (vx, vy + 120), (70, 110), 0, (10, 8, 12), outline=0)
            cv2.circle(img, (vx - 16, vy - 24), 5, (215, 225, 235), -1)
            cv2.circle(img, (vx + 16, vy - 24), 5, (215, 225, 235), -1)

    elif scene_id in ("village_banana_grove", "village_porch_night", "village_well_backyard", "village_pos_ronda"):
        # Eerie moonlit Indonesian village night
        img[:] = (40, 30, 24)
        _circle(img, (810, 260), 86, (212, 224, 235), outline=0)
        # Ground path
        _poly(img, [(0, 1280), (W, 1280), (W, H), (0, H)], (28, 36, 26), outline=5)
        _poly(img, [(380, 1280), (700, 1280), (920, H), (160, H)], (44, 48, 42), outline=4)
        # Swaying banana trees left & right
        sway = math.sin(t * 2.2) * 26
        for side, tx in [(-1, 140), (1, 930)]:
            _poly(img, [(tx - 32, 1340), (tx + 32, 1340), (tx + 18 + sway * 0.4, 520), (tx - 18 + sway * 0.4, 520)], (30, 48, 32), outline=5)
            for ang in (-35, 10, 55):
                lx, ly = _rot(tx + sway * 0.4, 560, 290, ang if side < 0 else 180 - ang)
                _poly(img, [(tx + sway * 0.4, 550), (lx, ly - 35), (lx + side * 40, ly + 15), (tx + sway * 0.4, 600)], (26, 58, 34), outline=5)
        if has_shadow:
            # Tall white swaying silhouette behind banana leaves
            sx = int(580 + math.sin(t * 1.7) * 18)
            _ellipse(img, (sx, 960), (54, 185), 0, (195, 200, 205), outline=4)
            _circle(img, (sx, 775), 42, (205, 210, 215), outline=4)
        _draw_drifting_fog(img, t, 0.32)
        _draw_rain(img, t, rain_intensity)

    elif scene_id == "twist_cat_clothesline":
        # SUDDEN WARM BRIGHT COMEDY REVEAL!
        img[:] = (110, 150, 185)  # Warm glowing golden-amber backdrop (BGR)
        # Radial comedic spotlight rays
        cx, cy = W // 2, 860
        for r_idx in range(12):
            a1 = r_idx * 30 + t * 25
            a2 = a1 + 14
            p1 = _rot(cx, cy, 1400, a1)
            p2 = _rot(cx, cy, 1400, a2)
            _poly(img, [(cx, cy), p1, p2], (145, 195, 235), outline=0)
        # Window frame border
        cv2.rectangle(img, (40, 160), (W - 40, 1580), (48, 42, 50), 22)
        # Swaying clothesline rope
        sway = math.sin(t * 4.5) * 16
        cv2.line(img, (40, 620), (W // 2, int(680 + sway)), INK, 7, cv2.LINE_AA)
        cv2.line(img, (W // 2, int(680 + sway)), (W - 40, 620), INK, 7, cv2.LINE_AA)
        # ANIMATED CHUBBY ORANGE CAT TANGLED UPSIDE DOWN!
        cat_x, cat_y = W // 2, int(860 + sway)
        # Swishing tail!
        tail_x = cat_x + 150 + int(math.sin(t * 7.0) * 55)
        tail_y = cat_y - 160 + int(math.cos(t * 7.0) * 25)
        _capsule_limb(img, (cat_x + 80, cat_y - 80), (tail_x, tail_y), 34, (45, 138, 235), outline=6)
        # Chubby striped orange body
        _ellipse(img, (cat_x, cat_y), (145, 165), 0, (48, 142, 238), outline=6)
        # Belly & stripes
        _ellipse(img, (cat_x, cat_y + 15), (92, 110), 0, (135, 195, 248), outline=0)
        for sy in (-65, -20, 25):
            cv2.line(img, (cat_x - 130, cat_y + sy), (cat_x - 75, cat_y + sy + 10), (24, 82, 168), 12, cv2.LINE_AA)
            cv2.line(img, (cat_x + 75, cat_y + sy + 10), (cat_x + 130, cat_y + sy), (24, 82, 168), 12, cv2.LINE_AA)
        # Polka-dot boxer shorts held by paws!
        _poly(img, [(cat_x - 110, cat_y - 55), (cat_x + 110, cat_y - 55), (cat_x + 125, cat_y + 75), (cat_x + 12, cat_y + 75), (cat_x, cat_y + 35), (cat_x - 12, cat_y + 75), (cat_x - 125, cat_y + 75)], (242, 242, 246), outline=6)
        for px, py, pcol in [(-65, -15, (60, 60, 230)), (55, -10, (220, 140, 40)), (-40, 40, (60, 190, 90)), (48, 38, (60, 60, 230)), (5, -20, (50, 185, 235))]:
            cv2.circle(img, (cat_x + px, cat_y + py), 15, pcol, -1, cv2.LINE_AA)
        # Upside-down cat head with annoyed blinking eyes!
        hx, hy = cat_x, cat_y + 185
        _poly(img, [(hx - 85, hy + 45), (hx - 115, hy + 130), (hx - 25, hy + 75)], (48, 142, 238), outline=6)
        _poly(img, [(hx + 85, hy + 45), (hx + 115, hy + 130), (hx + 25, hy + 75)], (48, 142, 238), outline=6)
        _ellipse(img, (hx, hy), (112, 92), 0, (48, 142, 238), outline=6)
        blink = (t % 2.6) > 2.45
        for ex in (hx - 44, hx + 44):
            if blink:
                cv2.line(img, (ex - 26, hy + 10), (ex + 26, hy + 10), INK, 6, cv2.LINE_AA)
            else:
                _circle(img, (ex, hy + 10), 28, (90, 228, 250), outline=5)
                cv2.circle(img, (ex, hy + 10), 10, INK, -1, cv2.LINE_AA)
                # Annoyed flat half-eyelid
                _poly(img, [(ex - 30, hy - 20), (ex + 30, hy - 20), (ex + 30, hy + 2), (ex - 30, hy + 2)], (48, 142, 238), outline=4)
        # Tiny pink nose & grumpy mouth
        _poly(img, [(hx - 12, hy - 25), (hx + 12, hy - 25), (hx, hy - 12)], (145, 130, 235), outline=3)
        cv2.line(img, (hx - 22, hy - 42), (hx + 22, hy - 42), INK, 5, cv2.LINE_AA)

    else:  # twist_bright_reveal
        img[:] = (140, 185, 225)
        cx, cy = W // 2, 920
        for r_idx in range(10):
            a1 = r_idx * 36 + t * 22
            p1 = _rot(cx, cy, 1300, a1)
            p2 = _rot(cx, cy, 1300, a1 + 16)
            _poly(img, [(cx, cy), p1, p2], (175, 215, 245), outline=0)

    return img


# =============================================================================
# ARTICULATED 2D CHARACTER RIGS (BIMO FOR KOTA, PAK SLAMET FOR DESA)
# =============================================================================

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
    """Render articulated 30fps 2D cartoon rig with moving torso, arms, hands, head, eyes, and lip-synced mouth."""
    is_slamet = protagonist_id == "pak_slamet"
    skin = (100, 142, 204) if is_slamet else (114, 156, 218)  # Warm Indonesian tan (BGR)
    shirt = (138, 174, 200) if is_slamet else (88, 80, 46)    # Batik cream vs dark teal hoodie
    shirt_shadow = (106, 142, 168) if is_slamet else (62, 56, 32)

    # Breathing & body motion physics
    panic_speed = 9.0 if action in ("tremble_sweat", "recoil_terrified", "yank_curtain") else 3.2
    breath_y = math.sin(t * panic_speed) * (10.0 if phase == "horror" else 5.0) * scale
    walk_bob = abs(math.sin(t * 7.5)) * 18.0 * scale if action == "walk_cautious" else 0.0
    recoil_x = -55.0 * min(1.0, local_t * 3.0) * scale if action == "recoil_terrified" else 0.0
    tremble_x = math.sin(t * 48.0) * 6.0 * scale if action in ("tremble_sweat", "recoil_terrified") else 0.0
    droop_y = 24.0 * min(1.0, local_t * 2.2) * scale if action in ("deadpan_facepalm", "sigh_relieved") else 0.0

    bx = cx + recoil_x + tremble_x
    by = cy + breath_y - walk_bob + droop_y

    # --- LEGS ---
    hip_y = by + 235 * scale
    leg_swing = math.sin(t * 7.5) * 32 * scale if action == "walk_cautious" else 0.0
    _capsule_limb(img, (bx - 52 * scale, hip_y), (bx - 58 * scale + leg_swing, hip_y + 270 * scale), int(58 * scale), (56, 46, 42))
    _capsule_limb(img, (bx + 52 * scale, hip_y), (bx + 58 * scale - leg_swing, hip_y + 270 * scale), int(58 * scale), (48, 38, 36))

    # --- TORSO ---
    torso_pts = [
        (bx - 128 * scale, by - 45 * scale),
        (bx + 128 * scale, by - 45 * scale),
        (bx + 146 * scale, by + 255 * scale),
        (bx - 146 * scale, by + 255 * scale),
    ]
    _poly(img, torso_pts, shirt, outline=max(3, int(6 * scale)))
    # Cel-shaded torso right shadow
    _poly(
        img,
        [
            (bx + 42 * scale, by - 42 * scale),
            (bx + 126 * scale, by - 42 * scale),
            (bx + 142 * scale, by + 252 * scale),
            (bx + 55 * scale, by + 252 * scale),
        ],
        shirt_shadow,
        outline=0,
    )

    if is_slamet:
        # Pak Slamet's iconic red-brown checkered sarung draped over left shoulder!
        _poly(
            img,
            [
                (bx - 122 * scale, by - 50 * scale),
                (bx - 42 * scale, by - 48 * scale),
                (bx + 92 * scale, by + 252 * scale),
                (bx + 18 * scale, by + 252 * scale),
            ],
            (46, 56, 138),
            outline=max(3, int(5 * scale)),
        )
        # Shirt collar & buttons
        for by_btn in (15, 75, 135):
            cv2.circle(img, (int(bx), int(by + by_btn * scale)), max(3, int(6 * scale)), INK, -1)
    else:
        # Bimo's iconic hoodie collar, white drawstrings & kangaroo pocket!
        _ellipse(img, (bx, by - 42 * scale), (96 * scale, 34 * scale), 0, shirt_shadow, outline=max(3, int(5 * scale)))
        sw = math.sin(t * 5.0) * 6 * scale
        cv2.line(img, (int(bx - 32 * scale), int(by - 20 * scale)), (int(bx - 36 * scale + sw), int(by + 115 * scale)), (242, 242, 246), max(3, int(8 * scale)), cv2.LINE_AA)
        cv2.line(img, (int(bx + 32 * scale), int(by - 20 * scale)), (int(bx + 36 * scale + sw), int(by + 115 * scale)), (242, 242, 246), max(3, int(8 * scale)), cv2.LINE_AA)
        _poly(img, [(bx - 92 * scale, by + 135 * scale), (bx + 92 * scale, by + 135 * scale), (bx + 108 * scale, by + 225 * scale), (bx - 108 * scale, by + 225 * scale)], shirt_shadow, outline=max(3, int(4 * scale)))

    # --- ARTICULATED ARMS & HANDS (LEFT + RIGHT) ---
    l_sh = (bx - 126 * scale, by - 12 * scale)
    r_sh = (bx + 126 * scale, by - 12 * scale)

    # Compute dynamic shoulder & elbow angles per action!
    if action == "walk_cautious":
        l_elb = _rot(l_sh[0], l_sh[1], 130 * scale, 110 + math.sin(t * 7.5) * 24)
        l_hand = _rot(l_elb[0], l_elb[1], 115 * scale, 95 + math.sin(t * 7.5) * 18)
        r_elb = _rot(r_sh[0], r_sh[1], 130 * scale, 55 - math.sin(t * 7.5) * 20)
        r_hand = _rot(r_elb[0], r_elb[1], 120 * scale, 12)
    elif action == "shine_flashlight":
        l_elb = _rot(l_sh[0], l_sh[1], 125 * scale, 122)
        l_hand = _rot(l_elb[0], l_elb[1], 110 * scale, 55)
        sweep = math.sin(t * 2.4) * 22
        r_elb = _rot(r_sh[0], r_sh[1], 125 * scale, 28 + sweep * 0.5)
        r_hand = _rot(r_elb[0], r_elb[1], 125 * scale, -18 + sweep)
    elif action in ("tremble_sweat", "look_around_scared"):
        jit = math.sin(t * 36.0) * 8
        l_elb = _rot(l_sh[0], l_sh[1], 120 * scale, 138 + jit)
        l_hand = _rot(l_elb[0], l_elb[1], 110 * scale, -35 + jit)
        r_elb = _rot(r_sh[0], r_sh[1], 120 * scale, 42 - jit)
        r_hand = _rot(r_elb[0], r_elb[1], 110 * scale, -145 - jit)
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
    elif action == "deadpan_facepalm":
        raise_p = min(1.0, local_t * 2.8)
        l_elb = _rot(l_sh[0], l_sh[1], 125 * scale, 118)
        l_hand = _rot(l_elb[0], l_elb[1], 115 * scale, 92)
        r_elb = (bx + 150 * scale, by + (60 - 90 * raise_p) * scale)
        r_hand = (bx + (115 - 125 * raise_p) * scale, by + (140 - 335 * raise_p) * scale)
    else:  # idle_nervous / stare_frozen / sigh_relieved
        sway = math.sin(t * 3.0) * 8
        l_elb = _rot(l_sh[0], l_sh[1], 125 * scale, 116 + sway)
        l_hand = _rot(l_elb[0], l_elb[1], 110 * scale, 82 + sway)
        r_elb = _rot(r_sh[0], r_sh[1], 125 * scale, 64 - sway)
        r_hand = _rot(r_elb[0], r_elb[1], 110 * scale, 98 - sway)

    arm_w = max(16, int(44 * scale))
    _capsule_limb(img, l_sh, l_elb, arm_w, shirt)
    _capsule_limb(img, l_elb, l_hand, int(arm_w * 0.9), shirt)
    _circle(img, l_hand, 30 * scale, skin, outline=max(3, int(5 * scale)))

    # Draw right arm behind face UNLESS facepalm (drawn in front of face!)
    if action != "deadpan_facepalm":
        _capsule_limb(img, r_sh, r_elb, arm_w, shirt)
        _capsule_limb(img, r_elb, r_hand, int(arm_w * 0.9), shirt)
        _circle(img, r_hand, 30 * scale, skin, outline=max(3, int(5 * scale)))
        if action == "shine_flashlight":
            # Draw metal flashlight + REAL volumetric light beam!
            fx, fy = r_hand
            aim = math.degrees(math.atan2(r_hand[1] - r_elb[1], r_hand[0] - r_elb[0]))
            tip = _rot(fx, fy, 68 * scale, aim)
            beam1 = _rot(tip[0], tip[1], 680 * scale, aim - 22)
            beam2 = _rot(tip[0], tip[1], 680 * scale, aim + 22)
            cone = img.copy()
            _poly(cone, [tip, beam1, beam2], (165, 225, 250), outline=0)
            cv2.addWeighted(cone, 0.28, img, 0.72, 0, img)
            _capsule_limb(img, (fx, fy), tip, int(24 * scale), (135, 138, 145), outline=4)

    # --- NECK & HEAD ---
    head_nod = math.sin(t * 4.5) * 6 * scale + mouth_open * 6 * scale
    head_look = math.sin(t * 2.2) * 16 * scale if action == "look_around_scared" else 0.0
    hx = bx + head_look
    hy = by - 188 * scale + head_nod

    # Neck
    _capsule_limb(img, (bx, by - 45 * scale), (hx, hy + 110 * scale), int(46 * scale), skin, outline=max(3, int(5 * scale)))
    # Ears
    _circle(img, (hx - 146 * scale, hy + 8 * scale), 32 * scale, skin, outline=max(3, int(5 * scale)))
    _circle(img, (hx + 146 * scale, hy + 8 * scale), 32 * scale, skin, outline=max(3, int(5 * scale)))
    # Head oval (bold outline 2D cartoon proportions like KnoxClips!)
    _ellipse(img, (hx, hy), (152 * scale, 162 * scale), 0, skin, outline=max(3, int(6 * scale)))

    # --- HAIR / PECI ---
    if is_slamet:
        # Classic black Indonesian Peci (pops up slightly when terrified!)
        pop = -22 * scale if action == "recoil_terrified" else 0.0
        _poly(
            img,
            [
                (hx - 132 * scale, hy - 78 * scale + pop),
                (hx - 118 * scale, hy - 210 * scale + pop),
                (hx + 118 * scale, hy - 210 * scale + pop),
                (hx + 132 * scale, hy - 78 * scale + pop),
            ],
            (28, 26, 34),
            outline=max(3, int(6 * scale)),
        )
        # Side gray hair tufts
        _ellipse(img, (hx - 135 * scale, hy - 42 * scale), (24 * scale, 36 * scale), 0, (145, 145, 150), outline=4)
        _ellipse(img, (hx + 135 * scale, hy - 42 * scale), (24 * scale, 36 * scale), 0, (145, 145, 150), outline=4)
    else:
        # Bimo's messy black spiky hair
        hair_pts = [
            (hx - 152 * scale, hy - 35 * scale),
            (hx - 165 * scale, hy - 115 * scale),
            (hx - 108 * scale, hy - 165 * scale),
            (hx - 60 * scale, hy - 218 * scale),
            (hx - 12 * scale, hy - 180 * scale),
            (hx + 45 * scale, hy - 222 * scale),
            (hx + 88 * scale, hy - 172 * scale),
            (hx + 158 * scale, hy - 128 * scale),
            (hx + 152 * scale, hy - 35 * scale),
            (hx + 110 * scale, hy - 82 * scale),
            (hx + 30 * scale, hy - 112 * scale),
            (hx - 48 * scale, hy - 90 * scale),
            (hx - 115 * scale, hy - 76 * scale),
        ]
        _poly(img, hair_pts, (26, 24, 30), outline=max(3, int(6 * scale)))

    # --- EXPRESSIVE EYES (BLINKING + DARTING PUPILS) ---
    blink = (t % 3.1) > 2.96 and action not in ("recoil_terrified", "stare_frozen")
    pupil_dx = math.sin(t * 2.8) * 10 * scale if action in ("look_around_scared", "idle_nervous") else (12 * scale if action in ("reach_curtain", "shine_flashlight") else 0.0)
    pupil_r = 10 * scale if action in ("recoil_terrified", "tremble_sweat", "stare_frozen") else 17 * scale

    for side, ex in [(-1, hx - 56 * scale), (1, hx + 56 * scale)]:
        ey = hy - 12 * scale
        if blink:
            cv2.line(img, (int(ex - 30 * scale), int(ey)), (int(ex + 30 * scale), int(ey)), INK, max(3, int(6 * scale)), cv2.LINE_AA)
        else:
            _ellipse(img, (ex, ey), (36 * scale, 42 * scale), 0, (246, 246, 250), outline=max(3, int(5 * scale)))
            _circle(img, (ex + pupil_dx, ey + 2 * scale), pupil_r, INK, outline=0)
            cv2.circle(img, (int(ex + pupil_dx - 5 * scale), int(ey - 5 * scale)), max(2, int(5 * scale)), (255, 255, 255), -1, cv2.LINE_AA)
            # Deadpan half-closed eyelids in comedy punchline!
            if action in ("deadpan_facepalm", "sigh_relieved") or phase == "comedy":
                _poly(img, [(ex - 38 * scale, ey - 45 * scale), (ex + 38 * scale, ey - 45 * scale), (ex + 38 * scale, ey - 2 * scale), (ex - 38 * scale, ey - 2 * scale)], skin, outline=max(2, int(4 * scale)))

        # Eyebrows
        brow_y = ey - 56 * scale
        if action in ("recoil_terrified", "tremble_sweat", "stare_frozen"):
            cv2.line(img, (int(ex - 32 * scale), int(brow_y + side * 12 * scale)), (int(ex + 32 * scale), int(brow_y - side * 14 * scale)), INK, max(4, int(9 * scale)), cv2.LINE_AA)
        elif action in ("deadpan_facepalm", "sigh_relieved") or phase == "comedy":
            cv2.line(img, (int(ex - 34 * scale), int(brow_y + 12 * scale)), (int(ex + 34 * scale), int(brow_y + 12 * scale)), INK, max(4, int(9 * scale)), cv2.LINE_AA)
        else:
            cv2.line(img, (int(ex - 30 * scale), int(brow_y + side * 6 * scale)), (int(ex + 30 * scale), int(brow_y - side * 8 * scale)), INK, max(4, int(9 * scale)), cv2.LINE_AA)

    # Nose
    cv2.line(img, (int(hx), int(hy + 12 * scale)), (int(hx + 10 * scale), int(hy + 38 * scale)), INK, max(3, int(5 * scale)), cv2.LINE_AA)
    cv2.line(img, (int(hx + 10 * scale), int(hy + 38 * scale)), (int(hx - 4 * scale), int(hy + 44 * scale)), INK, max(3, int(5 * scale)), cv2.LINE_AA)

    # Pak Slamet's mustache
    if is_slamet:
        _poly(img, [(hx - 48 * scale, hy + 68 * scale), (hx - 15 * scale, hy + 52 * scale), (hx + 15 * scale, hy + 52 * scale), (hx + 48 * scale, hy + 68 * scale), (hx + 34 * scale, hy + 76 * scale), (hx - 34 * scale, hy + 76 * scale)], (48, 46, 52), outline=3)

    # --- AUDIO-DRIVEN LIP-SYNC MOUTH ---
    my = hy + (96 if is_slamet else 84) * scale
    if action == "recoil_terrified":
        # Wide screaming/gasping O-mouth
        _ellipse(img, (hx, my), (36 * scale, (36 + mouth_open * 24) * scale), 0, (42, 32, 115), outline=max(3, int(5 * scale)))
    elif mouth_open > 0.14:
        # LIVE LIP-SYNC TALKING MOUTH driven by real audio waveform!
        mh = (10 + mouth_open * 38) * scale
        mw = (28 + mouth_open * 16) * scale
        _ellipse(img, (hx, my), (mw, mh), 0, (46, 36, 118), outline=max(3, int(5 * scale)))
        # Tongue inside open mouth
        if mh > 18 * scale:
            _ellipse(img, (hx, my + mh * 0.45), (mw * 0.65, mh * 0.38), 0, (112, 92, 195), outline=0)
        # Upper teeth strip
        _poly(img, [(hx - mw * 0.7, my - mh * 0.72), (hx + mw * 0.7, my - mh * 0.72), (hx + mw * 0.55, my - mh * 0.25), (hx - mw * 0.55, my - mh * 0.25)], (245, 245, 248), outline=0)
    else:
        # Closed expressive mouth (tense horror frown vs deadpan line)
        if phase == "horror":
            cv2.ellipse(img, (int(hx), int(my + 12 * scale)), (int(28 * scale), int(12 * scale)), 0, 195, 345, INK, max(3, int(6 * scale)), cv2.LINE_AA)
        else:
            cv2.line(img, (int(hx - 32 * scale), int(my)), (int(hx + 32 * scale), int(my - 4 * scale)), INK, max(3, int(6 * scale)), cv2.LINE_AA)

    # --- ANIMATED ROLLING SWEAT DROP (HORROR TENSION!) ---
    if phase == "horror" and action in ("tremble_sweat", "recoil_terrified", "stare_frozen", "reach_curtain", "look_around_scared"):
        drop_y = hy - 75 * scale + ((t * 68) % 115) * scale
        drop_x = hx + 112 * scale
        _poly(img, [(drop_x, drop_y - 24 * scale), (drop_x + 14 * scale, drop_y + 8 * scale), (drop_x, drop_y + 20 * scale), (drop_x - 14 * scale, drop_y + 8 * scale)], (245, 215, 130), outline=3)

    # Draw facepalm arm ON TOP OF FACE so hand actually slaps forehead!
    if action == "deadpan_facepalm":
        _capsule_limb(img, r_sh, r_elb, arm_w, shirt)
        _capsule_limb(img, r_elb, r_hand, int(arm_w * 0.9), shirt)
        _ellipse(img, r_hand, (44 * scale, 54 * scale), -18, skin, outline=max(3, int(5 * scale)))


# =============================================================================
# DYNAMIC CINEMATOGRAPHY & STREAMING RENDER TO MP4
# =============================================================================

def _apply_camera_framing(frame: np.ndarray, camera_angle: str, phase: str, t: float, progress: float, lightning: bool) -> np.ndarray:
    zoom = 1.02
    tx, ty = 0.0, 0.0
    rot_deg = 0.0

    if camera_angle == "wide_establishing":
        zoom = 1.00 + 0.06 * progress
    elif camera_angle == "medium_shot":
        zoom = 1.08 + 0.08 * progress
        ty = -40 * progress
    elif camera_angle == "closeup_face":
        zoom = 1.48 + 0.14 * progress
        ty = -140
    elif camera_angle == "extreme_closeup_eyes":
        zoom = 1.85 + 0.18 * progress
        ty = -220
    elif camera_angle == "dutch_tilt_tension":
        zoom = 1.18 + 0.10 * progress
        rot_deg = -6.5 + math.sin(t * 2.5) * 1.5
    elif camera_angle == "low_angle_dread":
        zoom = 1.24 + 0.12 * progress
        ty = 95
    elif camera_angle == "over_the_shoulder":
        zoom = 1.22 + 0.08 * progress
        tx = 55 * (progress - 0.5)
    elif camera_angle == "reveal_snap_zoom":
        zoom = 1.26 - 0.22 * min(1.0, progress * 3.5)

    # Subtle handheld camera breathing/shake during horror
    if phase == "horror":
        tx += math.sin(t * 3.7) * 8.0
        ty += math.cos(t * 4.3) * 7.0

    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), rot_deg, zoom)
    M[0, 2] += tx
    M[1, 2] += ty
    out = cv2.warpAffine(frame, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # Dramatic lightning flash
    if lightning and (0.28 < progress < 0.34 or 0.38 < progress < 0.42):
        out = cv2.convertScaleAbs(out, alpha=1.55, beta=68)

    # Atmospheric horror vignette (vanishes cleanly on comedy reveal!)
    if phase == "horror":
        yy, xx = np.ogrid[:H, :W]
        dist = ((xx - W / 2.0) / (W * 0.62)) ** 2 + ((yy - H / 2.0) / (H * 0.62)) ** 2
        mask = np.clip(1.0 - 0.58 * dist, 0.32, 1.0).astype(np.float32)
        out = (out.astype(np.float32) * mask[:, :, None]).astype(np.uint8)

    return out


def render_animated_episode(
    storyboard: dict[str, Any],
    vo_full_path: Path,
    out_raw_mp4: Path,
    ffmpeg_bin: str = "ffmpeg",
) -> dict[str, Any]:
    """Stream all 14+ articulated 30fps animated shots directly into H.264 MP4."""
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
        action = shot.get("character_action", "idle_nervous")
        camera = shot.get("camera_angle", "medium_shot")
        phase = shot.get("phase", "horror")
        has_shadow = bool(shot.get("has_shadow_entity", False))
        lightning = bool(shot.get("lightning_flash", False))
        rain = float(shot.get("rain_intensity", 0.5))
        char_visible = bool(shot.get("character_visible", True)) and scene_id != "twist_cat_clothesline"
        distinct_scenes.add(f"{scene_id}:{camera}")

        for f in range(n_frames):
            local_t = f / float(FPS)
            progress = f / float(max(1, n_frames - 1))
            t = global_frame / float(FPS)
            mouth = float(env[min(global_frame, len(env) - 1)])

            curtain_open = 1.0 if phase == "comedy" else (min(1.0, progress * 2.5) if action == "yank_curtain" else 0.15)
            frame = _render_scene_background(scene_id, t, phase, has_shadow, rain, curtain_open)

            if char_visible:
                # Place character naturally for the shot composition
                char_x = W * (0.36 if camera == "over_the_shoulder" else 0.50)
                char_y = H * 0.56
                char_scale = 1.15 if camera in ("closeup_face", "extreme_closeup_eyes") else 0.96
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

            framed = _apply_camera_framing(frame, camera, phase, t, progress, lightning)
            proc.stdin.write(framed.tobytes())
            global_frame += 1

        print(f"[rig_engine_2d] Rendered Shot {idx}/{total_shots} ({scene_id} | {action} | {camera})", flush=True)

    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg encoding failed with code {proc.returncode}")

    return {
        "engine": "rig_engine_2d_30fps",
        "total_shots": total_shots,
        "total_frames": global_frame,
        "distinct_compositions": len(distinct_scenes),
    }
