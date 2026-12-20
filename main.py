"""Santa's reindeer caught napping on the job — one wordless picture.

Pure Python, standard library only. The scene is drawn from scratch on a
2048x2048 canvas with a tiny rasterizer (ellipses, polygons, capsules,
alpha glows), box-downsampled to 1024x1024, finished with a deterministic
film grain, and written as a PNG to /output/entry.png. Running it twice
produces byte-identical output: every random choice comes from a seeded
generator created inside the draw.

The gag, readable at a glance with no words anywhere: the reindeer is
fast asleep in the snow under a plaid blanket, head on its paws, one
harness strap on and the other trailing loose with its buckle in the
snow, reins slack. The sleigh waits behind it, loaded with gifts, while
Santa holds up a ringing alarm clock with one hand and stifles a laugh
with the other. Sleep bubbles rise from the reindeer's red nose, and a
plate of carrots sits half-eaten beside its head.
"""

import math
import os
import random
import struct
import zlib

S = 2            # supersampling factor
W = H = 1024 * S
buf = bytearray(W * H * 3)
rng = random.Random(20261220)


def _clip(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def blend_px(x, y, color, alpha):
    if 0 <= x < W and 0 <= y < H:
        i = (y * W + x) * 3
        a = alpha / 255.0
        buf[i] = int(buf[i] * (1 - a) + color[0] * a)
        buf[i + 1] = int(buf[i + 1] * (1 - a) + color[1] * a)
        buf[i + 2] = int(buf[i + 2] * (1 - a) + color[2] * a)


def fill_row(y, x0, x1, color, alpha=255):
    """Fill one scanline span (canvas coordinates)."""
    if y < 0 or y >= H:
        return
    x0 = _clip(x0, 0, W - 1)
    x1 = _clip(x1, 0, W - 1)
    if x1 < x0:
        return
    i = (y * W + x0) * 3
    n = x1 - x0 + 1
    if alpha >= 255:
        buf[i:i + n * 3] = bytes(color) * n
    elif n >= 40:
        # Parallel alpha blend: expand bytes into 16-bit lanes inside one
        # big integer so the multiply-add runs in C, then take the high
        # byte of each lane (the divide-by-256 quotient).
        span = bytes(buf[i:i + n * 3])
        wide = bytearray(n * 6)
        wide[1::2] = span
        target = bytearray(n * 6)
        target[1::2] = bytes(color) * n
        blended = (int.from_bytes(wide, "big") * (256 - alpha) +
                   int.from_bytes(target, "big") * alpha) >> 8
        buf[i:i + n * 3] = blended.to_bytes(n * 6, "big")[1::2]
    else:
        a = alpha / 255.0
        r, g, b = color
        for k in range(i, i + n * 3, 3):
            buf[k] = int(buf[k] * (1 - a) + r * a)
            buf[k + 1] = int(buf[k + 1] * (1 - a) + g * a)
            buf[k + 2] = int(buf[k + 2] * (1 - a) + b * a)


def ellipse(cx, cy, rx, ry, color, alpha=255):
    """Filled ellipse; arguments in picture (1024) coordinates."""
    cx, cy, rx, ry = cx * S, cy * S, rx * S, ry * S
    y0, y1 = int(cy - ry), int(cy + ry)
    for y in range(y0, y1 + 1):
        t = (y - cy) / ry if ry else 0
        if abs(t) > 1:
            continue
        dx = rx * math.sqrt(1 - t * t)
        fill_row(y, int(cx - dx), int(cx + dx), color, alpha)


def polygon(points, color, alpha=255):
    """Filled polygon via scanline intersections (picture coordinates)."""
    pts = [(x * S, y * S) for x, y in points]
    ys = [p[1] for p in pts]
    y0, y1 = int(min(ys)), int(max(ys))
    n = len(pts)
    for y in range(y0, y1 + 1):
        xs = []
        for i in range(n):
            x1, yy1 = pts[i]
            x2, yy2 = pts[(i + 1) % n]
            if (yy1 <= y < yy2) or (yy2 <= y < yy1):
                xs.append(x1 + (y - yy1) * (x2 - x1) / (yy2 - yy1))
        xs.sort()
        for i in range(0, len(xs) - 1, 2):
            fill_row(y, int(xs[i]), int(xs[i + 1]), color, alpha)


def capsule(x1, y1, x2, y2, r, color, alpha=255):
    """Thick line segment with round caps, stamped with ellipses."""
    dist = math.hypot(x2 - x1, y2 - y1)
    steps = max(1, int(dist / max(1.0, r * 0.45)))
    for i in range(steps + 1):
        t = i / steps
        ellipse(x1 + (x2 - x1) * t, y1 + (y2 - y1) * t, r, r, color, alpha)


def polyline(points, r, color, alpha=255):
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        capsule(x1, y1, x2, y2, r, color, alpha)


def arc(cx, cy, rx, ry, a0, a1, r, color, alpha=255):
    """Elliptical arc stroke; angles in degrees, 0 = right, CCW positive
    in math convention but screen y is flipped, so positive sweeps up."""
    steps = max(8, int(abs(a1 - a0) / 4))
    prev = None
    for i in range(steps + 1):
        a = math.radians(a0 + (a1 - a0) * i / steps)
        p = (cx + rx * math.cos(a), cy - ry * math.sin(a))
        if prev:
            capsule(prev[0], prev[1], p[0], p[1], r, color, alpha)
        prev = p


def curve(points, r, color, alpha=255):
    """Smooth stroke through points (Catmull-Rom sampling)."""
    pts = [points[0]] + list(points) + [points[-1]]
    prev = None
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for j in range(17):
            t = j / 16
            t2, t3 = t * t, t * t * t
            x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t +
                       (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 +
                       (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t +
                       (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 +
                       (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            if prev:
                capsule(prev[0], prev[1], x, y, r, color, alpha)
            prev = (x, y)


# Palette
INK = (38, 30, 52)
SKY_TOP = (16, 22, 58)
SKY_MID = (38, 48, 104)
SKY_LOW = (92, 84, 150)
SNOW = (238, 244, 252)
SNOW_SH = (178, 196, 228)
SNOW_DEEP = (140, 164, 210)
PINE = (24, 62, 66)
PINE_DK = (16, 44, 52)
RED = (196, 38, 44)
RED_DK = (146, 26, 36)
RED_LT = (226, 72, 70)
GOLD = (240, 178, 62)
GOLD_DK = (196, 132, 34)
CREAM = (252, 240, 214)
BROWN = (150, 96, 58)
BROWN_DK = (104, 62, 36)
BROWN_LT = (196, 144, 92)
TAN = (232, 196, 150)
GREEN = (46, 128, 84)
TEAL = (36, 128, 138)
SKIN = (248, 196, 158)
WHITE = (255, 252, 246)


def lerp(c1, c2, t):
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


def draw_sky():
    for y in range(700):
        t = y / 700
        c = lerp(SKY_TOP, SKY_MID, t * 1.6) if t < 0.62 else \
            lerp(SKY_MID, SKY_LOW, (t - 0.62) / 0.38)
        fill_row(y * S, 0, W - 1, c)
        fill_row(y * S + 1, 0, W - 1, c)
    # stars
    for _ in range(420):
        x = rng.uniform(0, 1024)
        y = rng.uniform(0, 600) ** 1.15 / 600 ** 0.15
        r = rng.choice([1.1, 1.4, 1.8, 2.4])
        a = rng.randint(90, 255)
        ellipse(x, y, r, r, (255, 250, 225), a)
        if r > 2.2:
            capsule(x - 7, y, x + 7, y, 0.9, (255, 250, 225), 110)
            capsule(x, y - 7, x, y + 7, 0.9, (255, 250, 225), 110)
    # moon with glow, top left
    for r, a in [(150, 13), (118, 18), (92, 24)]:
        ellipse(150, 138, r, r, (250, 238, 190), a)
    ellipse(150, 138, 66, 66, (252, 240, 198))
    ellipse(128, 120, 12, 10, (238, 222, 172))
    ellipse(168, 158, 9, 8, (238, 222, 172))
    ellipse(146, 168, 7, 6, (240, 226, 178))
    ellipse(182, 118, 58, 62, SKY_TOP)  # crescent bite
    ellipse(182, 118, 58, 62, (40, 48, 100), 70)


def pine(x, base, h, color):
    w = h * 0.34
    polygon([(x - 6, base), (x + 6, base), (x + 4, base - h * 0.14),
             (x - 4, base - h * 0.14)], (74, 48, 34))
    for i, (fy, fw) in enumerate([(0.10, 1.0), (0.38, 0.78), (0.64, 0.54)]):
        yb = base - h * fy
        yt = base - h * (fy + 0.42)
        polygon([(x - w * fw, yb), (x + w * fw, yb), (x, yt)], color)
        # snow dusting on the left edge of each tier
        capsule(x - w * fw * 0.80, yb - 3, x - w * fw * 0.38,
                yb - h * 0.10, 2.4, SNOW, 90)


def draw_background():
    # far hills
    ellipse(180, 720, 420, 130, (96, 108, 168))
    ellipse(820, 730, 460, 140, (84, 98, 160))
    # pine rows
    for x in range(-30, 1060, 64):
        pine(x + rng.uniform(-12, 12), 700 + rng.uniform(-8, 10),
             rng.uniform(150, 230), PINE_DK)
    for x in range(10, 1040, 118):
        pine(x + rng.uniform(-16, 16), 728 + rng.uniform(-6, 12),
             rng.uniform(120, 185), PINE)
    # string lights sagging between the near pines
    bulb_colors = [(255, 92, 92), (255, 196, 80), (110, 230, 160),
                   (110, 180, 255), (255, 140, 220)]
    for x0 in range(-40, 1000, 236):
        pts = []
        for i in range(21):
            t = i / 20
            pts.append((x0 + 236 * t, 512 + 44 * math.sin(math.pi * t)))
        polyline(pts, 1.4, (20, 26, 44), 200)
        for i in range(1, 10):
            t = i / 10
            x = x0 + 236 * t
            y = 512 + 44 * math.sin(math.pi * t) + 7
            c = bulb_colors[(i + x0 // 236) % len(bulb_colors)]
            ellipse(x, y, 13, 13, c, 60)
            ellipse(x, y, 5.5, 7, c)
            ellipse(x - 1.6, y - 2.4, 1.8, 2.2, WHITE, 220)


def draw_snow():
    for y in range(660, 1024):
        t = (y - 660) / 364
        c = lerp((206, 220, 244), SNOW, min(1, t * 1.7))
        fill_row(y * S, 0, W - 1, c)
        fill_row(y * S + 1, 0, W - 1, c)
    # drifts and shadow pools
    ellipse(240, 730, 330, 58, SNOW)
    ellipse(800, 742, 360, 62, (228, 238, 250))
    ellipse(500, 990, 560, 90, (244, 248, 254))
    ellipse(430, 880, 300, 42, SNOW_SH, 120)   # reindeer shadow pool
    ellipse(790, 856, 240, 36, SNOW_SH, 130)   # sleigh shadow pool
    # sparkles
    for _ in range(260):
        x = rng.uniform(0, 1024)
        y = rng.uniform(690, 1010)
        ellipse(x, y, rng.uniform(1, 2.6), rng.uniform(0.8, 1.6),
                WHITE, rng.randint(120, 255))
    # footprints looping around where the reindeer lies
    for i in range(26):
        a = i / 26 * math.tau
        x = 420 + 300 * math.cos(a)
        y = 842 + 96 * math.sin(a)
        if 600 < x and y < 820:
            continue
        ellipse(x, y, 11, 6, SNOW_DEEP, 150)
        ellipse(x + 14, y + 7, 11, 6, SNOW_DEEP, 130)


def gift(x, y, w, h, body, ribbon, tilt=0):
    cx, cy = x + w / 2, y + h / 2
    ca, sa = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))

    def rot(px, py):
        return (cx + (px - cx) * ca - (py - cy) * sa,
                cy + (px - cx) * sa + (py - cy) * ca)

    polygon([rot(x, y), rot(x + w, y), rot(x + w, y + h), rot(x, y + h)], body)
    capsule(*rot(cx, y), *rot(cx, y + h), 5, ribbon)
    capsule(*rot(x, cy), *rot(x + w, cy), 5, ribbon)
    ellipse(*rot(cx - 9, y - 6), 10, 6, ribbon)
    ellipse(*rot(cx + 9, y - 6), 10, 6, ribbon)


def draw_sleigh():
    # gift sack bulging behind the seat
    ellipse(856, 520, 108, 118, GREEN)
    ellipse(856, 520, 108, 118, INK, 0)
    ellipse(824, 478, 62, 70, (62, 152, 102), 160)
    curve([(792, 452), (856, 420), (922, 456)], 9, GOLD_DK)
    gift(742, 470, 86, 74, TEAL, GOLD, tilt=-8)
    gift(884, 448, 78, 68, (122, 74, 168), (255, 214, 110), tilt=7)
    gift(812, 408, 72, 62, RED_LT, CREAM, tilt=3)
    # candy cane poking out of the sack
    curve([(922, 500), (946, 428), (930, 392), (898, 396)], 11, WHITE)
    for t in range(6):
        x = 946 - t * 4
        y = 452 - t * 13
        capsule(x - 9, y + 6, x + 9, y - 6, 5, RED)
    # hull: dark outline pass, then red body
    hull = [(596, 628), (648, 588), (760, 572), (892, 578), (950, 618),
            (946, 690), (880, 736), (700, 742), (622, 712), (596, 668)]
    polygon([(x, y + 7) for x, y in hull], INK)
    polygon(hull, RED)
    polygon([(596, 628), (648, 588), (760, 572), (892, 578), (950, 618),
             (944, 646), (700, 636), (612, 652)], RED_LT)
    # gold trim sweep + studs
    curve([(612, 676), (720, 700), (850, 698), (938, 660)], 7, GOLD)
    curve([(612, 676), (720, 700), (850, 698), (938, 660)], 2.6, CREAM)
    for x in range(660, 921, 52):
        ellipse(x, 712 - abs(x - 790) * 0.05, 7, 7, GOLD)
        ellipse(x - 2, 709 - abs(x - 790) * 0.05, 2.4, 2.4, CREAM)
    # curled front prow
    arc(612, 612, 34, 34, -40, 250, 13, RED_DK)
    arc(612, 612, 34, 34, -40, 250, 8, RED)
    ellipse(612, 578, 13, 13, GOLD)
    ellipse(608, 574, 4.5, 4.5, CREAM)
    # seat back
    polygon([(872, 580), (946, 600), (950, 660), (884, 652)], RED_DK)
    polygon([(884, 592), (936, 606), (938, 646), (892, 640)], (168, 34, 44))
    # runners and struts
    for dy, col, r in [(0, GOLD_DK, 9), (-3, GOLD, 6)]:
        curve([(560, 806 + dy), (640, 838 + dy), (860, 842 + dy),
               (962, 822 + dy), (986, 782 + dy)], r, col)
    curve([(560, 806), (540, 772), (552, 744)], 8, GOLD_DK)
    curve([(560, 803), (543, 772), (554, 748)], 5, GOLD)
    for x in (664, 776, 884):
        capsule(x, 736, x - 8, 830, 8, GOLD_DK)
        capsule(x, 736, x - 8, 830, 4.5, GOLD)
    # lantern hanging at the prow, warm glow
    for r, a in [(86, 30), (60, 42), (40, 55)]:
        ellipse(566, 664, r, r, (255, 196, 92), a)
    capsule(586, 624, 566, 632, 4, INK)
    polygon([(548, 634), (584, 634), (578, 646), (554, 646)], INK)
    polygon([(552, 646), (580, 646), (584, 692), (548, 692)], (255, 214, 120))
    ellipse(566, 668, 10, 14, (255, 244, 196))
    polygon([(548, 692), (584, 692), (578, 704), (554, 704)], INK)
    capsule(552, 646, 550, 692, 3, INK)
    capsule(580, 646, 582, 692, 3, INK)


def draw_santa():
    # coat body rising from the sleigh seat
    polygon([(664, 640), (676, 500), (716, 452), (786, 452), (822, 506),
             (830, 640)], INK)
    polygon([(672, 638), (684, 504), (720, 460), (782, 460), (814, 510),
             (822, 638)], RED)
    capsule(750, 470, 748, 636, 13, WHITE)          # fur trim
    capsule(688, 596, 816, 596, 17, (52, 36, 30))   # belt
    polygon([(728, 580), (772, 580), (772, 612), (728, 612)], GOLD)
    polygon([(740, 588), (760, 588), (760, 604), (740, 604)], (52, 36, 30))
    # raised left arm holding the alarm clock out toward the reindeer
    capsule(700, 500, 612, 452, 30, RED_DK)
    capsule(700, 500, 612, 452, 24, RED)
    ellipse(606, 448, 21, 21, WHITE)                # cuff
    ellipse(592, 440, 17, 17, SKIN)                 # hand
    # right arm bent up, hand over mouth stifling the laugh
    capsule(806, 512, 848, 580, 29, RED_DK)
    capsule(806, 512, 848, 580, 23, RED)
    capsule(848, 580, 792, 478, 24, RED_DK)
    capsule(848, 580, 792, 478, 18, RED)
    ellipse(790, 472, 20, 20, WHITE)
    # beard: big white mass with wavy bottom
    ellipse(750, 438, 74, 84, WHITE)
    for i, dx in enumerate(range(-60, 66, 20)):
        ellipse(750 + dx, 502 + (10 if i % 2 else 0), 22, 30, WHITE)
    ellipse(722, 470, 40, 58, (238, 240, 248))
    # face
    ellipse(750, 392, 56, 50, SKIN)
    ellipse(706, 414, 17, 13, (246, 150, 140), 190)  # cheeks
    ellipse(794, 414, 17, 13, (246, 150, 140), 190)
    ellipse(750, 412, 14, 11, (240, 158, 128))       # nose
    # eyes squeezed shut laughing, glancing down-left
    arc(722, 392, 13, 9, 200, 340, 4.2, INK)
    arc(778, 392, 13, 9, 200, 340, 4.2, INK)
    capsule(704, 368, 736, 360, 7, WHITE)            # brows raised
    capsule(764, 360, 796, 368, 7, WHITE)
    # moustache + hand pressed over the mouth
    ellipse(724, 432, 26, 13, WHITE)
    ellipse(776, 432, 26, 13, WHITE)
    ellipse(782, 456, 24, 19, SKIN)
    for i in range(4):
        capsule(766 + i * 11, 442, 764 + i * 11, 462, 3.4, (214, 150, 112))
    # hat with floppy tip and pompom
    polygon([(692, 372), (706, 300), (756, 262), (812, 292), (816, 372)],
            RED)
    polygon([(692, 372), (706, 300), (736, 278), (730, 372)], RED_LT)
    curve([(756, 262), (824, 252), (862, 300), (856, 348)], 25, RED)
    ellipse(854, 356, 24, 24, WHITE)
    capsule(688, 374, 820, 374, 17, WHITE)           # hat brim
    # alarm clock in the raised hand, bells ringing
    cx, cy = 556, 402
    for a in (38, 142):
        bx = cx + 44 * math.cos(math.radians(a))
        by = cy - 44 * math.sin(math.radians(a))
        capsule(cx, cy - 30, bx, by, 5, GOLD_DK)
        ellipse(bx, by, 17, 13, GOLD)
        ellipse(bx - 5, by - 4, 5, 4, CREAM)
    capsule(cx - 26, cy + 40, cx - 38, cy + 62, 6, GOLD_DK)  # feet
    capsule(cx + 26, cy + 40, cx + 38, cy + 62, 6, GOLD_DK)
    ellipse(cx, cy, 52, 52, GOLD_DK)
    ellipse(cx, cy, 46, 46, GOLD)
    ellipse(cx, cy, 39, 39, CREAM)
    for i in range(12):                              # tick marks, no numerals
        a = i / 12 * math.tau
        r1 = 30 if i % 3 else 27
        capsule(cx + r1 * math.cos(a), cy + r1 * math.sin(a),
                cx + 35 * math.cos(a), cy + 35 * math.sin(a),
                2.6 if i % 3 else 3.6, INK)
    capsule(cx, cy, cx + 4, cy - 26, 5, INK)         # hands near the hour
    capsule(cx, cy, cx + 24, cy + 8, 4, RED_DK)
    ellipse(cx, cy, 5.5, 5.5, RED_DK)
    for r in (66, 84):                               # ringing motion arcs
        arc(cx, cy, r, r, 118, 168, 4.5, (255, 224, 150), 210)
        arc(cx, cy, r, r, 12, 62, 4.5, (255, 224, 150), 210)


def draw_reindeer():
    # tail puff at the rear (right side, toward the sleigh)
    ellipse(588, 742, 34, 30, TAN)
    ellipse(596, 730, 22, 20, CREAM)
    # folded hind leg
    capsule(520, 826, 420, 856, 30, BROWN_DK)
    capsule(420, 856, 330, 850, 24, BROWN)
    ellipse(318, 850, 26, 17, (70, 44, 30))          # hoof
    # body: dark outline, brown mass, lighter belly
    ellipse(408, 766, 212, 118, INK)
    ellipse(408, 758, 206, 112, BROWN)
    ellipse(392, 800, 168, 74, BROWN_LT)
    ellipse(330, 716, 120, 58, (172, 118, 72), 170)  # back highlight
    # fur strokes
    for _ in range(240):
        x = rng.uniform(230, 580)
        y = rng.uniform(680, 850)
        if ((x - 408) / 200) ** 2 + ((y - 758) / 106) ** 2 < 0.92:
            capsule(x, y, x + rng.uniform(10, 26), y + rng.uniform(2, 7),
                    2.2, BROWN_DK, 90)
    # plaid blanket over the rear half of the back
    blanket = [(408, 678), (518, 686), (582, 744), (568, 834),
               (472, 856), (414, 818), (400, 742)]
    polygon([(x, y + 6) for x, y in blanket], INK)
    polygon(blanket, TEAL)
    for x in range(420, 580, 42):                    # plaid stripes
        capsule(x, 676 + abs(x - 490) * 0.22, x - 14, 848, 9, RED, 215)
    for y in range(706, 850, 44):
        capsule(392, y, 578, y - 16, 9, GOLD, 200)
    curve([(392, 664), (470, 652), (540, 686), (586, 742)], 8, CREAM)
    for x in range(404, 566, 26):                    # fringe
        capsule(x, 848 - abs(x - 480) * 0.1, x - 4, 874 - abs(x - 480) * 0.1,
                4, CREAM)
    # front legs stretched out under the chin
    capsule(300, 822, 196, 856, 27, BROWN_DK)
    capsule(316, 848, 214, 878, 25, BROWN)
    ellipse(192, 858, 27, 17, (70, 44, 30))
    ellipse(210, 880, 27, 17, (70, 44, 30))
    capsule(196, 848, 196, 868, 3.4, INK)
    capsule(214, 870, 214, 890, 3.4, INK)
    # neck rising to the resting head
    capsule(300, 730, 238, 748, 62, BROWN)
    ellipse(272, 776, 58, 52, TAN, 200)              # chest fluff
    # antlers (drawn before the head so they root behind it)
    for base_x, lean, col in [(252, -16, (122, 84, 50)),
                              (292, 22, (142, 100, 60))]:
        curve([(base_x, 668), (base_x + lean, 596),
               (base_x + lean * 1.7, 516)], 10, col)
        curve([(base_x + lean * 0.5, 622), (base_x + lean - 44, 578),
               (base_x + lean - 58, 528)], 7.5, col)
        curve([(base_x + lean * 1.1, 566), (base_x + lean + 40, 528),
               (base_x + lean + 52, 482)], 7, col)
        curve([(base_x + lean * 1.55, 528), (base_x + lean * 1.7 - 34, 492),
               (base_x + lean * 1.7 - 40, 452)], 6, col)
        ellipse(base_x + lean * 1.7, 512, 8, 8, CREAM)  # snow on the tip
    # ear flopped sideways
    ellipse(322, 692, 40, 19, BROWN_DK)
    ellipse(326, 694, 28, 12, (226, 164, 150))
    # head resting low, muzzle pointing left
    ellipse(238, 736, 96, 78, INK)
    ellipse(238, 730, 92, 74, BROWN)
    ellipse(196, 762, 62, 46, TAN)                   # muzzle
    ellipse(262, 694, 56, 38, (172, 118, 72), 170)
    ellipse(300, 768, 34, 30, (246, 170, 150), 150)  # cheek blush
    # closed sleeping eye: a calm downward curve with lashes
    arc(240, 714, 29, 20, 195, 345, 6.5, INK)
    for dx in (-18, 0, 18):
        capsule(238 + dx, 730, 238 + dx - 3, 740, 3.6, INK)
    capsule(206, 682, 258, 674, 7, BROWN_DK)         # brow
    # contented smile + nostril
    arc(168, 776, 26, 16, 205, 320, 4.5, (90, 52, 34))
    ellipse(150, 748, 6, 8, (90, 52, 34))
    # the famous red nose, glowing softly
    for r, a in [(52, 34), (38, 48)]:
        ellipse(138, 736, r, r, (255, 90, 80), a)
    ellipse(138, 736, 27, 24, (222, 44, 48))
    ellipse(129, 727, 9, 7, (255, 170, 160))
    # sleep bubbles drifting up from the nose
    for x, y, r in [(104, 690, 13), (82, 644, 19), (66, 588, 27)]:
        ellipse(x, y, r, r, (210, 232, 255), 90)
        arc(x, y, r, r, 40, 320, 3.2, (230, 244, 255), 200)
        ellipse(x - r * 0.35, y - r * 0.4, r * 0.22, r * 0.16, WHITE, 230)
    # harness: one strap ON around the chest, bells attached
    arc(322, 762, 66, 92, 96, 268, 17, RED_DK)
    arc(322, 762, 66, 92, 96, 268, 11, RED)
    for a in range(118, 262, 24):
        x = 322 + 66 * math.cos(math.radians(a))
        y = 762 - 92 * math.sin(math.radians(a))
        ellipse(x, y, 10, 10, GOLD)
        ellipse(x - 3, y - 3, 3.2, 3.2, CREAM)
        capsule(x - 6, y + 6, x + 6, y + 6, 2.6, GOLD_DK)
    # the other strap HALF ON: slid down the neck, trailing into the snow
    curve([(330, 690), (392, 724), (428, 796), (452, 866), (520, 892)],
          13, RED_DK)
    curve([(330, 690), (392, 724), (428, 796), (452, 866), (520, 892)],
          8, RED)
    polygon([(512, 876), (556, 884), (552, 916), (508, 908)], GOLD)  # buckle
    polygon([(522, 888), (544, 892), (542, 906), (520, 902)], SNOW)
    capsule(532, 890, 530, 908, 4, GOLD_DK)
    ellipse(452, 872, 11, 11, GOLD)                  # one bell in the snow
    ellipse(448, 868, 3.4, 3.4, CREAM)
    # slack reins drooping from the chest strap to the sleigh prow
    curve([(368, 706), (470, 756), (560, 742), (606, 660)], 7, (90, 52, 34))
    curve([(368, 730), (462, 798), (556, 786), (600, 690)], 6, (110, 68, 42))
    # plate of carrots beside the head, one half-eaten
    ellipse(150, 912, 74, 20, SNOW_SH)
    ellipse(150, 906, 74, 20, WHITE)
    ellipse(150, 904, 56, 14, (226, 234, 246))
    for x, y, ln in [(96, 898, 74), (104, 912, 82), (118, 884, 62)]:
        polygon([(x, y - 10), (x, y + 10), (x + ln, y + 2)], (240, 128, 44))
        capsule(x + ln * 0.35, y - 6, x + ln * 0.38, y + 6, 2.6, (198, 96, 30))
        capsule(x + ln * 0.62, y - 4, x + ln * 0.64, y + 5, 2.6, (198, 96, 30))
        ellipse(x, y, 11, 11, (248, 150, 66))
        capsule(x - 4, y - 4, x - 22, y - 14, 4.5, GREEN)
        capsule(x - 4, y + 2, x - 24, y + 4, 4.5, GREEN)
        capsule(x - 2, y - 8, x - 14, y - 22, 4, GREEN)
    ellipse(204, 892, 17, 11, (240, 128, 44))        # bitten stub
    ellipse(218, 888, 10, 9, SNOW)
    capsule(192, 888, 178, 876, 4.5, GREEN)


def draw_foreground():
    # falling snow, a few big soft flakes in front
    for _ in range(340):
        x = rng.uniform(0, 1024)
        y = rng.uniform(0, 1024)
        r = rng.uniform(1.4, 4.6)
        ellipse(x, y, r, r, WHITE, rng.randint(90, 235))
    for _ in range(26):
        x = rng.uniform(0, 1024)
        y = rng.uniform(0, 1024)
        r = rng.uniform(6, 11)
        ellipse(x, y, r, r, WHITE, 46)
    # vignette corners
    for cx, cy in [(0, 0), (1024, 0), (0, 1024), (1024, 1024)]:
        for r, a in [(430, 16), (330, 20), (240, 24)]:
            ellipse(cx, cy, r, r, (10, 12, 34), a)


def finish():
    """Box-downsample 2048 -> 1024, add deterministic grain, write PNG."""
    out = bytearray(1024 * 1024 * 3)
    src = buf
    grain = random.Random(987654321)
    for y in range(1024):
        r0 = (2 * y) * W * 3
        r1 = r0 + W * 3
        o = y * 1024 * 3
        for x in range(1024):
            i0 = r0 + x * 6
            i1 = r1 + x * 6
            g = grain.randint(-3, 3)
            for c in range(3):
                v = (src[i0 + c] + src[i0 + 3 + c] +
                     src[i1 + c] + src[i1 + 3 + c]) // 4 + g
                out[o + c] = 0 if v < 0 else 255 if v > 255 else v
            o += 3
    raw = bytearray()
    stride = 1024 * 3
    for y in range(1024):
        raw.append(0)
        raw += out[y * stride:(y + 1) * stride]

    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data +
                struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack(">IIBBBBB", 1024, 1024, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(bytes(raw), 9)) +
           chunk(b"IEND", b""))
    os.makedirs("/output", exist_ok=True)
    with open("/output/entry.png", "wb") as fh:
        fh.write(png)


def main():
    draw_sky()
    draw_background()
    draw_snow()
    draw_sleigh()
    draw_santa()
    draw_reindeer()
    draw_foreground()
    finish()


if __name__ == "__main__":
    main()
