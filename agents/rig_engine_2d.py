"""True 30 FPS Multi-Character 2D Storytelling Animation Engine (v6 — Kota + Rich Village Ensemble).

Supports up to 4 simultaneous characters on screen interacting naturally:
- Kota: `bimo`
- Desa Ensemble: `pak_slamet` (protagonist), `kang_ujang` (scaredy ronda buddy), `bu_yanti` (warung kopi auntie), `pak_rt` (village head)
Plus animated props: steaming coffee & gorengan, flowing moonlit river under bamboo bridge, swaying rice paddies & fireflies, banana grove with eerie white silhouette, torn caleg banner + animated munching white goat (`kambing_putih`)!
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
INK = (20, 18, 26)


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
    outline: int = 5,
) -> None:
    a = (int(round(p1[0])), int(round(p1[1])))
    b = (int(round(p2[0])), int(round(p2[1])))
    cv2.line(img, a, b, INK, thickness + outline * 2, lineType=cv2.LINE_AA)
    cv2.line(img, a, b, fill, thickness, lineType=cv2.LINE_AA)


def _rot(ox: float, oy: float, length: float, deg: float) -> tuple[float, float]:
    rad = math.radians(deg)
    return (ox + math.cos(rad) * length, oy + math.sin(rad) * length)


# =============================================================================
# ATMOSPHERIC VFX, FIREFLIES, FOG, VILLAGE PROPS & ANIMALS
# =============================================================================

def _draw_rain(img: np.ndarray, t: float, intensity: float) -> None:
    if intensity <= 0.08:
        return
    count = int(55 * intensity)
    overlay = img.copy()
    for i in range(count):
        seed = (i * 2654435761) & 0xFFFFFFFF
        x0 = ((seed % W) + int(t * (210 + (i % 7) * 24))) % (W + 200) - 100
        y0 = (((seed >> 10) % H) + int(t * (1120 + (i % 5) * 130))) % (H + 200) - 100
        length = 32 + (i % 4) * 10
        cv2.line(overlay, (x0, y0), (x0 - int(length * 0.22), y0 + length), (205, 198, 182), 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.30 * min(1.0, intensity), img, 1.0 - 0.30 * min(1.0, intensity), 0, img)


def _draw_fireflies(img: np.ndarray, t: float, count: int = 12) -> None:
    for i in range(count):
        fx = int((i * 197 + math.sin(t * (0.9 + (i % 4) * 0.3) + i) * 90) % W)
        fy = int(560 + (i * 113) % 780 + math.cos(t * (1.2 + (i % 3) * 0.4) + i) * 45)
        pulse = 0.5 + 0.5 * math.sin(t * 4.5 + i * 1.7)
        if pulse > 0.35:
            cv2.circle(img, (fx, fy), int(7 + pulse * 6), (90, 215, 235), -1, cv2.LINE_AA)
            cv2.circle(img, (fx, fy), 4, (215, 255, 255), -1, cv2.LINE_AA)


def _draw_drifting_fog(img: np.ndarray, t: float, y_base: int = 1350, alpha: float = 0.25) -> None:
    fog = np.zeros_like(img)
    for k in range(5):
        cx = int(((k * 320 + t * (32 + k * 8)) % (W + 520)) - 260)
        cy = y_base + (k % 3) * 85
        cv2.ellipse(fog, (cx, cy), (380, 105), 0, 0, 360, (195, 190, 180), -1, cv2.LINE_AA)
    fog = cv2.GaussianBlur(fog, (81, 81), 0)
    cv2.addWeighted(fog, alpha, img, 1.0, 0, img)


def _draw_banana_tree(img: np.ndarray, tx: float, base_y: float, h_trunk: float, t: float, side: int) -> None:
    sway = math.sin(t * 2.1 + tx * 0.01) * 24
    top_x = tx + sway * 0.45
    top_y = base_y - h_trunk
    _poly(img, [(tx - 26, base_y), (tx + 26, base_y), (top_x + 16, top_y), (top_x - 16, top_y)], (32, 54, 34), outline=5)
    for ang, ln in [(-155, 260), (-115, 240), (-30, 265), (15, 250), (50, 210)]:
        a = ang + sway * 0.35
        tip = _rot(top_x, top_y + 15, ln, a)
        mid1 = _rot(top_x, top_y + 15, ln * 0.55, a - 16)
        mid2 = _rot(top_x, top_y + 15, ln * 0.55, a + 16)
        _poly(img, [(top_x, top_y + 15), mid1, tip, mid2], (28, 66, 38), outline=5)


def _draw_eerie_white_silhouette(img: np.ndarray, cx: int, cy: int, t: float, scale: float = 1.0) -> None:
    """Tall ghostly white swaying figure (looks terrifying in dark fog — turns out to be a torn banner!)."""
    sway = math.sin(t * 2.6) * 22 * scale
    _poly(img, [
        (cx - 48 * scale + sway * 0.5, cy - 170 * scale),
        (cx + 48 * scale + sway * 0.5, cy - 170 * scale),
        (cx + 76 * scale + sway, cy + 165 * scale),
        (cx + 22 * scale + sway, cy + 130 * scale),
        (cx - 10 * scale + sway, cy + 175 * scale),
        (cx - 68 * scale + sway, cy + 145 * scale),
    ], (212, 218, 224), outline=5)
    # Ghostly waving cloth arm!
    arm_tip = (cx + 125 * scale + sway * 1.3, cy - 85 * scale + math.sin(t * 5.2) * 28 * scale)
    _poly(img, [(cx + 35 * scale + sway * 0.5, cy - 95 * scale), arm_tip, (cx + 45 * scale + sway * 0.5, cy - 25 * scale)], (205, 212, 218), outline=4)
    _circle(img, (cx + sway * 0.4, cy - 205 * scale), 44 * scale, (218, 224, 230), outline=5)
    # Two dark hollow spots (later revealed as printed eyes on the caleg banner!)
    cv2.circle(img, (int(cx - 16 * scale + sway * 0.4), int(cy - 210 * scale)), max(3, int(6 * scale)), (35, 35, 42), -1)
    cv2.circle(img, (int(cx + 16 * scale + sway * 0.4), int(cy - 210 * scale)), max(3, int(6 * scale)), (35, 35, 42), -1)


def _draw_caleg_banner_and_goat(img: np.ndarray, cx: int, cy: int, t: float) -> None:
    """Hilarious Indonesian village twist: torn white caleg banner on bamboo pole + munching white goat!"""
    sway = math.sin(t * 3.8) * 18
    # Tall bamboo pole
    _capsule_limb(img, (cx, cy + 220), (cx + sway * 0.3, cy - 340), 16, (72, 138, 108), outline=4)
    # Torn white campaign banner flapping on the bamboo pole!
    _poly(img, [
        (cx - 95 + sway * 0.4, cy - 310),
        (cx + 115 + sway * 0.4, cy - 310),
        (cx + 135 + sway, cy + 15),
        (cx + 45 + sway, cy - 30),
        (cx - 15 + sway, cy + 25),
        (cx - 85 + sway, cy - 20),
    ], (242, 244, 248), outline=5)
    # Funny printed politician cartoon portrait & red ribbon on banner
    _circle(img, (cx + 10 + sway * 0.6, cy - 210), 48, (150, 185, 225), outline=4)
    _poly(img, [(cx - 34 + sway * 0.6, cy - 240), (cx + 54 + sway * 0.6, cy - 240), (cx + 48 + sway * 0.6, cy - 280), (cx - 28 + sway * 0.6, cy - 280)], (28, 26, 34), outline=3)
    cv2.putText(img, "NO. 99", (int(cx - 58 + sway * 0.7), int(cy - 110)), cv2.FONT_HERSHEY_DUPLEX, 1.0, (40, 40, 215), 3, cv2.LINE_AA)
    cv2.putText(img, "COBLOS!", (int(cx - 72 + sway * 0.8), int(cy - 65)), cv2.FONT_HERSHEY_DUPLEX, 0.9, (25, 95, 195), 3, cv2.LINE_AA)

    # ANIMATED WHITE VILLAGE GOAT (Kambing Putih) chewing the bottom of the banner!
    gx, gy = cx + 110, cy + 135
    chew = math.sin(t * 11.0) * 8
    # Goat legs
    for lx in (-55, -25, 30, 60):
        _capsule_limb(img, (gx + lx, gy + 35), (gx + lx, gy + 125), 16, (232, 232, 238), outline=4)
    # Fluffy white goat body
    _ellipse(img, (gx, gy), (92, 62), 0, (242, 242, 248), outline=5)
    # Wagging tiny tail
    _capsule_limb(img, (gx + 85, gy - 15), (gx + 115, gy - 45 + math.sin(t * 9) * 14), 14, (242, 242, 248), outline=4)
    # Goat neck & chewing head facing left toward banner
    hx, hy = gx - 92, gy - 55 + chew * 0.5
    _capsule_limb(img, (gx - 55, gy - 10), (hx + 18, hy + 18), 32, (242, 242, 248), outline=5)
    # Horns & floppy ears
    _capsule_limb(img, (hx + 8, hy - 32), (hx + 28, hy - 72), 10, (125, 118, 110), outline=3)
    _ellipse(img, (hx + 26, hy - 10), (24, 12), 25, (235, 235, 242), outline=4)
    _ellipse(img, (hx, hy), (48, 36), -12, (245, 245, 250), outline=5)
    # Goofy blank goat eye + goatee + chewing jaw
    _circle(img, (hx - 10, hy - 8), 11, (255, 255, 255), outline=3)
    cv2.circle(img, (int(hx - 12), int(hy - 8)), 5, INK, -1)
    _poly(img, [(hx - 35, hy + 20 + chew), (hx - 15, hy + 24 + chew), (hx - 26, hy + 52 + chew)], (220, 220, 228), outline=3)


# =============================================================================
# 7 RICH VILLAGE SCENES + KOTA SCENES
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

    # --- 1. WARUNG KOPI MALAM (Warm cozy village coffee stall!) ---
    if scene_id == "warung_kopi_malam":
        # Night sky outside warung roof
        img[:] = (38, 28, 26)
        # Woven bamboo back wall (gedek bambu)
        _poly(img, [(0, 220), (W, 220), (W, 1380), (0, 1380)], (58, 72, 92), outline=6)
        for by in range(280, 1360, 80):
            cv2.line(img, (0, by), (W, by), (44, 56, 74), 3)
        for bx in range(60, W, 110):
            cv2.line(img, (bx, 220), (bx, 1380), (44, 56, 74), 3)
        # Open dark window to village road behind
        _poly(img, [(640, 340), (1020, 340), (1020, 860), (640, 860)], (28, 22, 22), outline=6)
        _circle(img, (890, 450), 42, (205, 220, 232), outline=0)
        # Hanging tin roof & WARM YELLOW BULB glowing over the warung!
        _poly(img, [(0, 0), (W, 0), (W, 250), (0, 250)], (36, 32, 38), outline=6)
        cv2.line(img, (540, 180), (540, 340), INK, 5)
        glow = img.copy()
        _poly(glow, [(470, 355), (610, 355), (W, 1520), (0, 1520)], (90, 175, 240), outline=0)
        cv2.addWeighted(glow, 0.28, img, 0.72, 0, img)
        _circle(img, (540, 360), 28, (170, 235, 255), outline=4)
        # Hanging snack sachets (kopi sachet!) along the top beam
        for sx in range(80, 480, 75):
            _poly(img, [(sx, 250), (sx + 48, 250), (sx + 48, 330), (sx, 330)], (55, 65, 190) if (sx // 75) % 2 == 0 else (45, 155, 75), outline=3)

    # --- 2. JALAN DESA GELAP (Winding dark village dirt road!) ---
    elif scene_id == "jalan_desa_gelap":
        img[:] = (38, 26, 20)
        _circle(img, (200, 250), 76, (212, 226, 238), outline=0)
        # Distant dark trees & glowing village house silhouette
        _poly(img, [(0, 880), (W, 880), (W, H), (0, H)], (24, 38, 26), outline=4)
        # Winding dirt path in perspective
        _poly(img, [(460, 890), (620, 890), (960, H), (120, H)], (50, 56, 54), outline=5)
        # Wooden bamboo fences on both sides
        for fy in range(960, 1650, 130):
            prog = (fy - 890) / 800.0
            lx = int(430 - prog * 340)
            rx = int(650 + prog * 340)
            _capsule_limb(img, (lx, fy), (lx, fy - int(110 * prog + 45)), 12, (56, 68, 78), outline=3)
            _capsule_limb(img, (rx, fy), (rx, fy - int(110 * prog + 45)), 12, (56, 68, 78), outline=3)
        # Distant warm house window glow
        _poly(img, [(690, 760), (880, 760), (880, 890), (690, 890)], (36, 32, 34), outline=4)
        _poly(img, [(665, 765), (785, 690), (905, 765)], (48, 38, 36), outline=4)
        _poly(img, [(760, 795), (815, 795), (815, 845), (760, 845)], (110, 195, 240), outline=3)
        _draw_fireflies(img, t, 14)
        _draw_drifting_fog(img, t, 1450, 0.24)

    # --- 3. SAWAH MALAM BERKABUT (Moonlit terraced rice paddies + mountain + gubuk!) ---
    elif scene_id == "sawah_malam_kabut":
        img[:] = (42, 28, 20)
        _circle(img, (840, 260), 84, (215, 228, 240), outline=0)
        # Distant Javanese volcanic mountain silhouettes
        _poly(img, [(0, 820), (260, 520), (540, 780), (810, 560), (W, 800), (W, 920), (0, 920)], (30, 24, 24), outline=4)
        # Terraced moonlit rice paddies (sawah berundak!)
        for idx, (ry, col) in enumerate([(860, (24, 52, 32)), (1040, (28, 62, 36)), (1240, (22, 48, 28)), (1460, (32, 66, 38))]):
            _poly(img, [(0, ry), (W, ry - 25), (W, ry + 260), (0, ry + 260)], col, outline=5)
            # Swaying paddy stalks!
            sw = math.sin(t * 2.5 + idx) * 12
            for sx in range(25, W, 52):
                cv2.line(img, (sx, ry + 35), (int(sx + sw), ry - 28), (38, 86, 48), 4, cv2.LINE_AA)
        # Wooden gubuk sawah (rice field hut) on right horizon
        _poly(img, [(770, 790), (960, 790), (930, 900), (800, 900)], (44, 38, 36), outline=4)
        _poly(img, [(745, 795), (865, 715), (985, 795)], (54, 48, 42), outline=4)
        # Narrow dirt footpath (pematang sawah) in foreground
        _poly(img, [(0, 1480), (W, 1430), (W, H), (0, H)], (44, 48, 46), outline=5)
        if has_shadow:
            _draw_eerie_white_silhouette(img, 820, 1020, t, scale=0.62)
        _draw_fireflies(img, t, 16)
        _draw_drifting_fog(img, t, 1220, 0.30)

    # --- 4. JEMBATAN SUNGAI BERKABUT (Wooden bridge over shimmering animated river!) ---
    elif scene_id == "jembatan_sungai_kabut":
        img[:] = (36, 26, 22)
        _circle(img, (240, 240), 78, (215, 228, 240), outline=0)
        # Far river bank & dark silhouettes of banana trees across the river
        _poly(img, [(0, 860), (W, 860), (W, 1020), (0, 1020)], (22, 34, 24), outline=4)
        _draw_banana_tree(img, 890, 910, 260, t, 1)
        _draw_banana_tree(img, 140, 920, 240, t, -1)
        if has_shadow:
            _draw_eerie_white_silhouette(img, 790, 800, t, scale=0.58)
        # ANIMATED FLOWING MOONLIT RIVER (Sungai mengalir!)
        _poly(img, [(0, 980), (W, 980), (W, H), (0, H)], (56, 38, 26), outline=0)
        for ri in range(28):
            ry = 1020 + (ri * 32)
            rx = int(((ri * 173 + t * (95 + (ri % 4) * 28)) % (W + 240)) - 120)
            rw = 75 + (ri % 3) * 38
            cv2.line(img, (rx, ry), (rx + rw, ry), (145, 162, 178), 3, cv2.LINE_AA)
        # ICONIC WOODEN / BAMBOO VILLAGE BRIDGE across the river!
        _poly(img, [(0, 1280), (W, 1240), (W, 1460), (0, 1510)], (52, 68, 86), outline=6)
        for px in range(40, W, 95):
            cv2.line(img, (px, 1265), (px - 20, 1485), INK, 4)
        # Bamboo bridge railings & vertical posts
        cv2.line(img, (0, 1080), (W, 1045), (62, 92, 96), 14, cv2.LINE_AA)
        cv2.line(img, (0, 1080), (W, 1045), INK, 4, cv2.LINE_AA)
        for px in range(70, W, 220):
            _capsule_limb(img, (px, 1340), (px, 1040), 16, (62, 92, 96), outline=4)
        _draw_drifting_fog(img, t, 1480, 0.34)
        _draw_fireflies(img, t, 10)

    # --- 5. KEBUN PISANG MALAM (Dense moonlit banana grove with tall ghostly white silhouette!) ---
    elif scene_id == "kebun_pisang_malam":
        img[:] = (34, 26, 22)
        _circle(img, (790, 230), 78, (212, 226, 238), outline=0)
        _poly(img, [(0, 1240), (W, 1240), (W, H), (0, H)], (24, 38, 26), outline=5)
        _poly(img, [(340, 1240), (740, 1240), (960, H), (120, H)], (42, 48, 42), outline=4)
        _draw_banana_tree(img, 140, 1320, 740, t, -1)
        _draw_banana_tree(img, 930, 1310, 760, t, 1)
        _draw_banana_tree(img, 360, 1260, 560, t, -1)
        if has_shadow:
            _draw_eerie_white_silhouette(img, 650, 990, t, scale=1.05)
        _draw_drifting_fog(img, t, 1340, 0.36)
        _draw_rain(img, t, rain_intensity)

    # --- 6. POS RONDA DESA (Wooden village guard post + swaying bamboo kentongan!) ---
    elif scene_id == "pos_ronda_desa":
        img[:] = (36, 28, 24)
        _poly(img, [(0, 1320), (W, 1320), (W, H), (0, H)], (30, 38, 30), outline=5)
        # Wooden Pos Ronda structure
        _poly(img, [(80, 420), (1000, 420), (1000, 1480), (80, 1480)], (44, 52, 62), outline=6)
        _poly(img, [(20, 440), (540, 210), (1060, 440)], (46, 38, 42), outline=6)
        # Wooden bench inside pos ronda
        _poly(img, [(120, 1200), (960, 1200), (960, 1320), (120, 1320)], (64, 80, 98), outline=5)
        # Hanging bamboo KENTONGAN swaying in the night breeze!
        ksway = math.sin(t * 2.8) * 14
        cv2.line(img, (860, 420), (int(860 + ksway), 540), INK, 5)
        _ellipse(img, (860 + ksway, 660), (36, 118), 0, (76, 124, 110), outline=5)
        cv2.line(img, (int(860 + ksway), 595), (int(860 + ksway), 725), INK, 10)
        # Flickering pos ronda bulb
        on = (int(t * 14) % 15) != 0
        if on:
            glow = img.copy()
            _poly(glow, [(500, 470), (580, 470), (980, 1480), (100, 1480)], (115, 175, 220), outline=0)
            cv2.addWeighted(glow, 0.22, img, 0.78, 0, img)
        _circle(img, (540, 470), 22, (195, 235, 250) if on else (55, 55, 60), outline=4)

    # --- 7. TWIST DESA REVEAL (Warm comedic spotlight + torn caleg banner + munching white goat!) ---
    elif scene_id == "twist_desa_reveal":
        img[:] = (106, 152, 188)
        cx, cy = W // 2, 860
        for r_idx in range(12):
            a1 = r_idx * 30 + t * 22
            _poly(img, [(cx, cy), _rot(cx, cy, 1400, a1), _rot(cx, cy, 1400, a1 + 14)], (142, 192, 232), outline=0)
        _poly(img, [(0, 1240), (W, 1240), (W, H), (0, H)], (52, 92, 58), outline=5)
        _draw_banana_tree(img, 110, 1290, 620, t, -1)
        _draw_caleg_banner_and_goat(img, 710, 940, t)

    else:
        # Fallback clean dark village/room backdrop
        img[:] = (42, 34, 32)
        _poly(img, [(0, 1340), (W, 1340), (W, H), (0, H)], (30, 26, 26), outline=5)

    return img


def _draw_foreground_props(img: np.ndarray, scene_id: str, t: float) -> None:
    if scene_id == "warung_kopi_malam":
        # Wooden warung counter table in foreground with steaming kopi cups & gorengan plate!
        _poly(img, [(0, 1230), (W, 1230), (W, 1600), (0, 1600)], (64, 78, 102), outline=6)
        _poly(img, [(0, 1230), (W, 1230), (W, 1280), (0, 1280)], (82, 102, 128), outline=5)
        # 2 steaming glass kopi cups
        for kx in (235, 595):
            _poly(img, [(kx - 34, 1140), (kx + 34, 1140), (kx + 28, 1255), (kx - 28, 1255)], (190, 200, 210), outline=4)
            _poly(img, [(kx - 28, 1180), (kx + 28, 1180), (kx + 24, 1250), (kx - 24, 1250)], (36, 44, 62), outline=0)
            for s in range(2):
                sy = 1125 - int(((t * 36 + s * 22) % 52))
                cv2.circle(img, (kx - 8 + s * 16 + int(math.sin(t * 4 + s) * 6), sy), 9, (225, 225, 230), 2, cv2.LINE_AA)
        # Plate of warm fried gorengan in center!
        _ellipse(img, (425, 1248), (92, 24), 0, (230, 232, 238), outline=4)
        for gx, gy in [(385, 1232), (425, 1222), (462, 1234), (412, 1240)]:
            _ellipse(img, (gx, gy), (30, 18), 10, (58, 138, 212), outline=4)


# =============================================================================
# 4-CHARACTER VILLAGE ENSEMBLE RIGS (PAK SLAMET, KANG UJANG, BU YANTI, PAK RT)
# =============================================================================

CHARACTER_PROFILES = {
    "pak_slamet": {
        "skin": (100, 142, 204),
        "shirt": (138, 174, 200),
        "shirt_shadow": (106, 142, 168),
        "pants": (48, 42, 38),
        "hat": "peci",
        "sarung_shoulder": True,
        "mustache": True,
        "glasses": False,
        "height_scale": 1.0,
    },
    "kang_ujang": {
        "skin": (110, 152, 212),
        "shirt": (62, 124, 72),      # Green village t-shirt
        "shirt_shadow": (42, 92, 52),
        "pants": (58, 48, 86),       # Woven plaid sarung lower
        "hat": "caping_or_peci",
        "sarung_shoulder": False,
        "mustache": False,
        "glasses": False,
        "height_scale": 0.96,
    },
    "bu_yanti": {
        "skin": (118, 160, 220),
        "shirt": (92, 68, 138),      # Warm plum batik blouse
        "shirt_shadow": (68, 46, 108),
        "pants": (56, 44, 52),
        "hat": "jilbab",
        "sarung_shoulder": False,
        "mustache": False,
        "glasses": False,
        "height_scale": 0.92,
    },
    "pak_rt": {
        "skin": (105, 146, 206),
        "shirt": (84, 114, 132),     # Khaki/safari Pak RT shirt
        "shirt_shadow": (62, 86, 104),
        "pants": (42, 46, 52),
        "hat": "side_part_hair",
        "sarung_shoulder": False,
        "mustache": True,
        "glasses": True,
        "height_scale": 0.98,
    },
    "bimo": {
        "skin": (114, 156, 218),
        "shirt": (88, 80, 46),
        "shirt_shadow": (62, 56, 32),
        "pants": (48, 38, 36),
        "hat": "spiky_hair",
        "sarung_shoulder": False,
        "mustache": False,
        "glasses": False,
        "height_scale": 1.0,
    },
}


def _draw_character(
    img: np.ndarray,
    char_id: str,
    action: str,
    phase: str,
    t: float,
    local_t: float,
    mouth_open: float,
    cx: float,
    cy: float,
    scale: float = 1.0,
    facing: int = 1,
    is_speaking: bool = True,
) -> None:
    prof = CHARACTER_PROFILES.get(char_id, CHARACTER_PROFILES["pak_slamet"])
    sc = scale * float(prof["height_scale"])
    skin = prof["skin"]
    shirt = prof["shirt"]
    shirt_shadow = prof["shirt_shadow"]

    walking = action in ("walk_village_path", "walk_across_room")
    is_climax_scare = action in ("recoil_terrified", "point_scared") and phase == "horror"
    is_worried = action in ("tremble_sweat", "shine_flashlight", "recoil_terrified", "point_scared") and phase == "horror"
    breath_y = math.sin(t * (4.2 if is_worried else 2.6) + cx * 0.01) * (5.0 if is_worried else 3.5) * sc
    walk_bob = abs(math.sin(t * 7.2 + cx * 0.02)) * 14.0 * sc if walking else 0.0
    # Smooth subtle shiver ONLY during brief climax scare (NO 44Hz robotic buzzing!)
    tremble_x = math.sin(t * 14.0 + cx) * (2.5 if is_climax_scare else 0.0) * sc
    droop_y = 14.0 * min(1.0, local_t * 2.0) * sc if action in ("deadpan_facepalm", "drop_broom_deadpan") else 0.0

    bx = cx + tremble_x
    by = cy + breath_y - walk_bob + droop_y

    # --- LEGS ---
    if action != "chat_warung_kopi":
        hip_y = by + 225 * sc
        leg_sw = math.sin(t * 7.6 + cx * 0.02) * 36 * sc if walking else 0.0
        _capsule_limb(img, (bx - 48 * sc, hip_y), (bx - 54 * sc + leg_sw, hip_y + 255 * sc), int(54 * sc), prof["pants"])
        _capsule_limb(img, (bx + 48 * sc, hip_y), (bx + 54 * sc - leg_sw, hip_y + 255 * sc), int(54 * sc), prof["pants"])

    # --- TORSO ---
    _poly(img, [
        (bx - 122 * sc, by - 42 * sc), (bx + 122 * sc, by - 42 * sc),
        (bx + 138 * sc, by + 245 * sc), (bx - 138 * sc, by + 245 * sc),
    ], shirt, outline=max(3, int(5 * sc)))
    _poly(img, [
        (bx + 40 * sc, by - 40 * sc), (bx + 120 * sc, by - 40 * sc),
        (bx + 134 * sc, by + 242 * sc), (bx + 52 * sc, by + 242 * sc),
    ], shirt_shadow, outline=0)

    if prof["sarung_shoulder"]:
        _poly(img, [
            (bx - 118 * sc, by - 48 * sc), (bx - 40 * sc, by - 45 * sc),
            (bx + 88 * sc, by + 242 * sc), (bx + 16 * sc, by + 242 * sc),
        ], (46, 56, 138), outline=max(3, int(5 * sc)))

    # --- ARMS & PROPS ---
    l_sh = (bx - 120 * sc, by - 10 * sc)
    r_sh = (bx + 120 * sc, by - 10 * sc)
    arm_w = max(14, int(40 * sc))

    if action == "chat_warung_kopi":
        gest = math.sin(t * 5.2 + cx * 0.01) * 26 * sc if is_speaking else 0.0
        l_elb = (bx - 145 * sc, by + 95 * sc)
        l_hand = (bx - 75 * sc, by + 135 * sc - gest * 0.5)
        r_elb = (bx + 145 * sc, by + 90 * sc)
        r_hand = (bx + 80 * sc, by + 115 * sc - gest)
    elif action == "shine_flashlight" and char_id == "pak_slamet":
        l_elb = _rot(l_sh[0], l_sh[1], 118 * sc, 120)
        l_hand = _rot(l_elb[0], l_elb[1], 105 * sc, 62)
        sweep = math.sin(t * 2.5) * 24
        r_elb = _rot(r_sh[0], r_sh[1], 118 * sc, 25 + sweep * 0.5)
        r_hand = _rot(r_elb[0], r_elb[1], 118 * sc, -18 + sweep)
    elif action == "point_scared":
        l_elb = _rot(l_sh[0], l_sh[1], 115 * sc, 138)
        l_hand = _rot(l_elb[0], l_elb[1], 102 * sc, -25)
        r_elb = (bx + 160 * sc * facing, by - 12 * sc)
        r_hand = (bx + 255 * sc * facing, by - 55 * sc + math.sin(t * 25) * 8 * sc)
    elif action in ("deadpan_facepalm", "drop_broom_deadpan"):
        # Clean forehead palm rest (above eyes, natural tired gesture!)
        raise_p = min(1.0, local_t * 2.2)
        l_elb = _rot(l_sh[0], l_sh[1], 118 * sc, 118)
        l_hand = _rot(l_elb[0], l_elb[1], 108 * sc, 92)
        r_elb = (bx + 148 * sc, by + (45 - 95 * raise_p) * sc)
        r_hand = (bx + (110 - 95 * raise_p) * sc, by + (115 - 355 * raise_p) * sc)
    elif walking:
        sw = math.sin(t * 7.2 + cx * 0.02) * 22
        l_elb = _rot(l_sh[0], l_sh[1], 118 * sc, 110 + sw)
        l_hand = _rot(l_elb[0], l_elb[1], 105 * sc, 92 + sw)
        r_elb = _rot(r_sh[0], r_sh[1], 118 * sc, 52 - sw * 0.5)
        r_hand = _rot(r_elb[0], r_elb[1], 112 * sc, 12 if char_id == "pak_slamet" else 75 - sw * 0.5)
    else:  # tremble_sweat / recoil_terrified — natural defensive arms (NO frantic buzzing!)
        sway = math.sin(t * 4.5 + cx) * 4
        l_elb = _rot(l_sh[0], l_sh[1], 115 * sc, 132 + sway)
        l_hand = _rot(l_elb[0], l_elb[1], 102 * sc, -18 + sway)
        r_elb = _rot(r_sh[0], r_sh[1], 115 * sc, 48 - sway)
        r_hand = _rot(r_elb[0], r_elb[1], 102 * sc, -162 - sway)

    _capsule_limb(img, l_sh, l_elb, arm_w, shirt)
    _capsule_limb(img, l_elb, l_hand, int(arm_w * 0.88), shirt)
    _circle(img, l_hand, 27 * sc, skin, outline=max(3, int(4 * sc)))

    if action not in ("deadpan_facepalm", "drop_broom_deadpan"):
        _capsule_limb(img, r_sh, r_elb, arm_w, shirt)
        _capsule_limb(img, r_elb, r_hand, int(arm_w * 0.88), shirt)
        _circle(img, r_hand, 27 * sc, skin, outline=max(3, int(4 * sc)))
        # Pak Slamet's iconic volumetric flashlight beam!
        if char_id == "pak_slamet" and phase == "horror" and action in ("shine_flashlight", "walk_village_path", "point_scared"):
            fx, fy = r_hand
            aim = math.degrees(math.atan2(r_hand[1] - r_elb[1], r_hand[0] - r_elb[0]))
            tip = _rot(fx, fy, 62 * sc, aim)
            cone = img.copy()
            _poly(cone, [tip, _rot(tip[0], tip[1], 680 * sc, aim - 22), _rot(tip[0], tip[1], 680 * sc, aim + 22)], (160, 225, 250), outline=0)
            cv2.addWeighted(cone, 0.28, img, 0.72, 0, img)
            _capsule_limb(img, (fx, fy), tip, int(22 * sc), (138, 142, 150), outline=4)
        # Kang Ujang carries a bamboo kentongan stick!
        if char_id == "kang_ujang" and action in ("walk_village_path", "tremble_sweat"):
            kx, ky = l_hand
            _capsule_limb(img, (kx, ky - 55 * sc), (kx, ky + 85 * sc), int(24 * sc), (76, 128, 108), outline=4)

    # --- HEAD ---
    head_nod = math.sin(t * 4.5 + cx * 0.01) * 5 * sc + (mouth_open * 5 * sc if is_speaking else 0.0)
    hx = bx
    hy = by - 178 * sc + head_nod

    _capsule_limb(img, (bx, by - 42 * sc), (hx, hy + 104 * sc), int(42 * sc), skin, outline=max(3, int(4 * sc)))
    if prof["hat"] == "jilbab":
        # Bu Yanti's warm maroon Indonesian headscarf framing her face!
        _ellipse(img, (hx, hy + 28 * sc), (168 * sc, 185 * sc), 0, (66, 46, 124), outline=max(3, int(5 * sc)))
    else:
        _circle(img, (hx - 138 * sc, hy + 8 * sc), 29 * sc, skin, outline=max(3, int(4 * sc)))
        _circle(img, (hx + 138 * sc, hy + 8 * sc), 29 * sc, skin, outline=max(3, int(4 * sc)))

    _ellipse(img, (hx, hy), (144 * sc, 152 * sc), 0, skin, outline=max(3, int(5 * sc)))

    # --- HEADWEAR / HAIR ---
    if prof["hat"] == "peci":
        pop = -20 * sc if action == "recoil_terrified" else 0.0
        _poly(img, [
            (hx - 126 * sc, hy - 74 * sc + pop), (hx - 112 * sc, hy - 198 * sc + pop),
            (hx + 112 * sc, hy - 198 * sc + pop), (hx + 126 * sc, hy - 74 * sc + pop),
        ], (28, 26, 34), outline=max(3, int(5 * sc)))
    elif prof["hat"] == "caping_or_peci":
        # Kang Ujang's iconic tilted village caping / woven hat!
        _poly(img, [(hx - 190 * sc, hy - 65 * sc), (hx, hy - 210 * sc), (hx + 190 * sc, hy - 65 * sc)], (102, 148, 178), outline=max(3, int(5 * sc)))
    elif prof["hat"] == "jilbab":
        _poly(img, [(hx - 146 * sc, hy - 48 * sc), (hx, hy - 165 * sc), (hx + 146 * sc, hy - 48 * sc), (hx + 115 * sc, hy - 86 * sc), (hx - 115 * sc, hy - 86 * sc)], (66, 46, 124), outline=max(3, int(4 * sc)))
    elif prof["hat"] == "side_part_hair":
        _ellipse(img, (hx, hy - 108 * sc), (138 * sc, 64 * sc), 0, (36, 34, 40), outline=max(3, int(5 * sc)))
    else:
        _poly(img, [
            (hx - 144 * sc, hy - 35 * sc), (hx - 155 * sc, hy - 110 * sc),
            (hx - 55 * sc, hy - 208 * sc), (hx + 45 * sc, hy - 210 * sc),
            (hx + 148 * sc, hy - 120 * sc), (hx + 144 * sc, hy - 35 * sc),
            (hx + 30 * sc, hy - 105 * sc), (hx - 48 * sc, hy - 88 * sc),
        ], (26, 24, 30), outline=max(3, int(5 * sc)))

    # --- NATURAL CALM EYES (NO excessive left-right wiper movement!) ---
    blink = ((t + cx * 0.004) % 3.4) > 3.26 and not is_climax_scare
    # Steady natural gaze toward target / conversation partner (tiny subtle glance only every ~4s)
    subtle_glance = 3.0 * sc * facing if (int(t * 0.35 + cx) % 3 == 0) else 0.0
    pupil_dx = (7.0 * sc * facing) if action in ("point_scared", "shine_flashlight", "chat_warung_kopi") else subtle_glance
    pupil_r = 12 * sc if is_climax_scare else 15 * sc

    for side, ex in [(-1, hx - 52 * sc), (1, hx + 52 * sc)]:
        ey = hy - 12 * sc
        if blink:
            cv2.line(img, (int(ex - 26 * sc), int(ey)), (int(ex + 26 * sc), int(ey)), INK, max(3, int(5 * sc)), cv2.LINE_AA)
        else:
            _ellipse(img, (ex, ey), (32 * sc, 37 * sc), 0, (246, 246, 250), outline=max(3, int(4 * sc)))
            _circle(img, (ex + pupil_dx, ey + 2 * sc), pupil_r, INK, outline=0)
            cv2.circle(img, (int(ex + pupil_dx - 4 * sc), int(ey - 4 * sc)), max(2, int(4 * sc)), (255, 255, 255), -1, cv2.LINE_AA)
            if phase == "comedy":
                _poly(img, [(ex - 34 * sc, ey - 40 * sc), (ex + 34 * sc, ey - 40 * sc), (ex + 34 * sc, ey - 6 * sc), (ex - 34 * sc, ey - 6 * sc)], skin, outline=max(2, int(3 * sc)))

        if prof["glasses"]:
            cv2.rectangle(img, (int(ex - 40 * sc), int(ey - 30 * sc)), (int(ex + 40 * sc), int(ey + 30 * sc)), INK, max(3, int(4 * sc)))
        # Smooth natural curved eyebrows (never overly rigid/extreme!)
        brow_y = int(ey - 48 * sc)
        if phase == "comedy":
            cv2.line(img, (int(ex - 26 * sc), int(brow_y + 6 * sc)), (int(ex + 26 * sc), int(brow_y + 6 * sc)), INK, max(3, int(6 * sc)), cv2.LINE_AA)
        elif action == "chat_warung_kopi":
            cv2.ellipse(img, (int(ex), int(brow_y + 8 * sc)), (int(24 * sc), int(10 * sc)), 0, 200, 340, INK, max(3, int(6 * sc)), cv2.LINE_AA)
        elif is_climax_scare:
            cv2.ellipse(img, (int(ex), int(brow_y + 2 * sc)), (int(24 * sc), int(14 * sc)), side * -12, 200, 340, INK, max(3, int(6 * sc)), cv2.LINE_AA)
        else:
            cv2.ellipse(img, (int(ex), int(brow_y + 6 * sc)), (int(24 * sc), int(10 * sc)), side * -8, 200, 340, INK, max(3, int(6 * sc)), cv2.LINE_AA)

    if prof["glasses"]:
        cv2.line(img, (int(hx - 10 * sc), int(hy - 12 * sc)), (int(hx + 10 * sc), int(hy - 12 * sc)), INK, max(3, int(4 * sc)))

    # Nose & Mustache
    cv2.line(img, (int(hx), int(hy + 12 * sc)), (int(hx + 8 * sc), int(hy + 34 * sc)), INK, max(3, int(4 * sc)), cv2.LINE_AA)
    if prof["mustache"]:
        _poly(img, [(hx - 42 * sc, hy + 62 * sc), (hx - 14 * sc, hy + 50 * sc), (hx + 14 * sc, hy + 50 * sc), (hx + 42 * sc, hy + 62 * sc), (hx + 28 * sc, hy + 70 * sc), (hx - 28 * sc, hy + 70 * sc)], (46, 44, 50), outline=3)

    # --- AUDIO-SYNCED LIP-SYNC MOUTH (Natural, non-exaggerated!) ---
    my = hy + (90 if prof["mustache"] else 78) * sc
    if is_speaking and mouth_open > 0.14:
        mh = (8 + mouth_open * 24) * sc
        mw = (22 + mouth_open * 10) * sc
        _ellipse(img, (hx, my), (mw, mh), 0, (46, 36, 118), outline=max(3, int(4 * sc)))
        _poly(img, [(hx - mw * 0.65, my - mh * 0.7), (hx + mw * 0.65, my - mh * 0.7), (hx + mw * 0.5, my - mh * 0.25), (hx - mw * 0.5, my - mh * 0.25)], (245, 245, 248), outline=0)
    else:
        if action == "chat_warung_kopi":
            # Friendly relaxed listening smile at warung!
            cv2.ellipse(img, (int(hx), int(my - 4 * sc)), (int(22 * sc), int(10 * sc)), 0, 15, 165, INK, max(3, int(5 * sc)), cv2.LINE_AA)
        elif is_climax_scare:
            _ellipse(img, (hx, my), (16 * sc, 18 * sc), 0, (42, 32, 115), outline=max(3, int(4 * sc)))
        elif phase == "comedy":
            cv2.line(img, (int(hx - 24 * sc), int(my)), (int(hx + 24 * sc), int(my - 2 * sc)), INK, max(3, int(5 * sc)), cv2.LINE_AA)
        else:
            cv2.ellipse(img, (int(hx), int(my + 6 * sc)), (int(20 * sc), int(8 * sc)), 0, 200, 340, INK, max(3, int(5 * sc)), cv2.LINE_AA)

    if is_climax_scare:
        drop_y = hy - 68 * sc + ((t * 58 + cx) % 95) * sc
        _poly(img, [(hx + 104 * sc, drop_y - 18 * sc), (hx + 114 * sc, drop_y + 6 * sc), (hx + 104 * sc, drop_y + 15 * sc), (hx + 94 * sc, drop_y + 6 * sc)], (245, 215, 130), outline=3)

    if action in ("deadpan_facepalm", "drop_broom_deadpan"):
        _capsule_limb(img, r_sh, r_elb, arm_w, shirt)
        _capsule_limb(img, r_elb, r_hand, int(arm_w * 0.88), shirt)
        _ellipse(img, r_hand, (34 * sc, 30 * sc), -12, skin, outline=max(3, int(4 * sc)))


# =============================================================================
# DYNAMIC CINEMATOGRAPHY & MULTI-CHARACTER STREAMING RENDER
# =============================================================================

def _apply_camera_framing(frame: np.ndarray, camera_angle: str, phase: str, t: float, progress: float, lightning: bool) -> np.ndarray:
    zoom = 1.02
    tx, ty, rot_deg = 0.0, 0.0, 0.0

    if camera_angle == "wide_establishing":
        zoom = 1.00 + 0.05 * progress
    elif camera_angle == "medium_shot":
        zoom = 1.06 + 0.06 * progress
    elif camera_angle == "closeup_face":
        zoom = 1.32 + 0.10 * progress
        ty = -95
    elif camera_angle == "dutch_tilt_tension":
        zoom = 1.14 + 0.09 * progress
        rot_deg = -5.5 + math.sin(t * 2.5) * 1.4
    elif camera_angle == "low_angle_dread":
        zoom = 1.16 + 0.08 * progress
        ty = 65
    elif camera_angle == "over_the_shoulder":
        zoom = 1.14 + 0.07 * progress
        tx = 42 * (progress - 0.5)
    elif camera_angle == "reveal_snap_zoom":
        zoom = 1.22 - 0.18 * min(1.0, progress * 3.5)

    if phase == "horror":
        tx += math.sin(t * 3.5) * 6.5
        ty += math.cos(t * 4.1) * 5.5

    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), rot_deg, zoom)
    M[0, 2] += tx
    M[1, 2] += ty
    out = cv2.warpAffine(frame, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    if lightning and (0.28 < progress < 0.34 or 0.38 < progress < 0.42):
        out = cv2.convertScaleAbs(out, alpha=1.55, beta=68)

    if phase == "horror":
        yy, xx = np.ogrid[:H, :W]
        dist = ((xx - W / 2.0) / (W * 0.66)) ** 2 + ((yy - H / 2.0) / (H * 0.66)) ** 2
        mask = np.clip(1.0 - 0.50 * dist, 0.40, 1.0).astype(np.float32)
        out = (out.astype(np.float32) * mask[:, :, None]).astype(np.uint8)

    return out


def render_animated_episode(
    storyboard: dict[str, Any],
    vo_full_path: Path,
    out_raw_mp4: Path,
    ffmpeg_bin: str = "ffmpeg",
) -> dict[str, Any]:
    env = _load_audio_envelope(vo_full_path, fps=FPS)
    default_char = storyboard["protagonist_id"]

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
        # Exact frame count locked to aligned start/end timestamps so zero drift accumulates!
        target_end_frame = int(round(float(shot["end_sec"]) * FPS))
        n_frames = max(35, target_end_frame - global_frame)

        scene_id = shot.get("scene_id", "warung_kopi_malam")
        action = shot.get("character_action", "walk_village_path")
        camera = shot.get("camera_angle", "medium_shot")
        phase = shot.get("phase", "horror")
        cast = shot.get("cast") or [default_char]
        has_shadow = bool(shot.get("has_shadow_entity", False))
        knock_ripple = bool(shot.get("knock_ripple", False))
        lightning = bool(shot.get("lightning_flash", False))
        rain = float(shot.get("rain_intensity", 0.15))
        char_visible = bool(shot.get("character_visible", True))
        distinct_scenes.add(f"{scene_id}:{action}")

        for f in range(n_frames):
            local_t = f / float(FPS)
            progress = f / float(max(1, n_frames - 1))
            t = global_frame / float(FPS)
            mouth = float(env[min(global_frame, len(env) - 1)])

            curtain_open = 1.0 if phase == "comedy" else 0.18
            frame = _render_scene_background(scene_id, t, has_shadow, rain, curtain_open, knock_ripple)

            if char_visible and cast:
                # Stage 1, 2, or 3 characters harmoniously on screen!
                if len(cast) == 1:
                    slots = [(W * 0.46, H * 0.58, 0.92, 1)]
                elif len(cast) == 2:
                    if action == "walk_village_path":
                        shift = (progress - 0.5) * 260
                        slots = [
                            (W * 0.34 + shift, H * 0.60, 0.82, 1),
                            (W * 0.64 + shift, H * 0.59, 0.84, 1),
                        ]
                    else:
                        slots = [
                            (W * 0.32, H * 0.59, 0.82, 1),
                            (W * 0.68, H * 0.59, 0.82, -1),
                        ]
                else:  # 3 characters ensemble!
                    if scene_id == "twist_desa_reveal":
                        # All 3 villagers on left/center-left reacting to the banner+goat on right!
                        slots = [
                            (W * 0.18, H * 0.61, 0.70, 1),
                            (W * 0.39, H * 0.60, 0.72, 1),
                            (W * 0.56, H * 0.63, 0.68, -1),
                        ]
                    else:
                        slots = [
                            (W * 0.22, H * 0.59, 0.74, 1),
                            (W * 0.52, H * 0.57, 0.76, -1),
                            (W * 0.80, H * 0.59, 0.74, -1),
                        ]

                shot_speaker = shot.get("speaker", "narrator")
                for c_idx, (cid, (cx, cy, csc, facing)) in enumerate(zip(cast, slots)):
                    # Lip-sync ONLY the character who is actually speaking in this shot!
                    # When narrator speaks, characters stay naturally reactive without fake talking!
                    is_lead = (cid == shot_speaker)
                    _draw_character(
                        frame,
                        char_id=cid,
                        action=action,
                        phase=phase,
                        t=t,
                        local_t=local_t,
                        mouth_open=mouth,
                        cx=cx,
                        cy=cy,
                        scale=csc,
                        facing=facing,
                        is_speaking=is_lead,
                    )

            _draw_foreground_props(frame, scene_id, t)
            framed = _apply_camera_framing(frame, camera, phase, t, progress, lightning)
            proc.stdin.write(framed.tobytes())
            global_frame += 1

        print(f"[rig_engine_2d] Rendered Shot {idx}/{total_shots} ({scene_id} | cast={cast} | {action})", flush=True)

    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg encoding failed with code {proc.returncode}")

    return {
        "engine": "rig_engine_2d_v6_multi_char_30fps",
        "total_shots": total_shots,
        "total_frames": global_frame,
        "distinct_compositions": len(distinct_scenes),
    }
