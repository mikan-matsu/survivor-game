"""Boss as loose parts, moved by the rig in index.html (BOSS_RIG).
art/bossparts-<n>.webp top row: 3 bodies, 440 x 476 px cells, all on the same spot (calm, attacking, spare face); below: 5 part cells of 264 px
art/bossfx-<n>.webp  8 effect pictures, 200 px cells, centred
usage: python3 tools/boss_parts.py N..."""
import sys, os
import cv2, numpy as np
from PIL import Image
from cutlib import cutout, fit
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'; SRC = R + 'docs/design/stitch/'
BODY, TALL, PART, FX = 440, 476, 264, 200     # bodies: 440 wide, 476 tall (room for tall flames), feet 7 px above the bottom
# height of each part in cell pixels, in the order they stand in the picture
PARTS = {1: [215, 190, 175], 2: [225, 225], 3: [150, 122, 150], 4: [250, 185], 5: [165, 135, 160, 78]}
# closed-off white that is really see-through, picked by eye from what cutout() prints
HOLES = {(2, 'body'): [(740, 760), (275, 764)], (2, 'face'): [(741, 760), (285, 763)], (2, 'fx'): [(1163, 557)],
         (3, 'fx'): [(846, 225)], (4, 'fx'): [(903, 230)], (5, 'fx'): [(266, 544), (110, 589)]}
def clean(c, small=150):
    k, lab, st, _ = cv2.connectedComponentsWithStats((c[..., 3] > 38).astype(np.uint8))
    return c * np.isin(lab, [i for i in range(1, k) if st[i][4] >= small])[..., None]
def cut(n, kind): return clean(cutout(SRC + f'boss-{n}{"" if kind == "a" else "-"}{kind}.jpg', HOLES.get((n, kind), []), f'boss-{n}-{kind}'), 40)
def box(c): ys, xs = np.where(c[..., 3] > 38); return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
def rim(f, r=4):
    """Dark edge round a premultiplied picture, then back to straight alpha."""
    h, w = f.shape[:2]
    e = np.max([cv2.warpAffine(f[..., 3], np.float32([[1, 0, r * np.cos(t)], [0, 1, r * np.sin(t)]]), (w, h)) for t in np.linspace(0, 2 * np.pi, 16, endpoint=False)], 0)
    k = e[..., None] * (1 - f[..., 3:] / 255); f = f + np.dstack([k / 255 * np.array([21, 10, 34]), k])
    f[..., :3] /= np.maximum(f[..., 3:] / 255, 1e-4); return f.clip(0, 255)
def fire_mouth(c):
    """The book's dark throat, lit from inside; its eyes brighter."""
    rgb = c[..., :3]; H, W = c.shape[:2]; yy, xx = np.indices((H, W)).astype(np.float32)
    m = ((rgb.max(2) < 95) & (xx > 470) & (xx < 690) & (yy > 480) & (yy < 602)).astype(np.uint8)
    k, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
    m = cv2.GaussianBlur((lab == 1 + np.argmax(st[1:, 4])).astype(np.float32), (0, 0), 1.6)[..., None]
    d = np.clip(np.hypot((xx - 580) / 115, (yy - 556) / 62), 0, 1)[..., None]
    glow = np.array([255, 236, 120]) * (1 - d) + np.array([240, 92, 20]) * d
    c = c.copy(); c[..., :3] = rgb * (1 - m) + glow * m; return c
def bodies(n):
    a = cut(n, 'a'); x0, y0, x1, y1 = box(a); s = (BODY - 14) / max(x1 - x0, y1 - y0); cx = (x0 + x1) / 2   # same scale and spot as the picture the look was approved in
    first = cut(n, 'body'); out = [first, fire_mouth(first) if n == 1 else cut(n, 'face')] + ([cut(1, 'bite')] if n == 1 else [])
    solid = cv2.dilate((first[..., 3] > 120).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; yy = np.arange(len(first))[:, None]
    for c in out:
        c *= (solid | (n == 4) & (yy < 250))[..., None]                                                  # a face picture may carry a soft shadow: keep the calm outline
        if n == 4: c *= ~((c[..., :3].min(2) > 150) & (np.ptp(c[..., :3], 2) < 45) & (yy < 260))[..., None]   # white specks between the flames
    print(n, 'scale', round(s, 4), 'centre', cx, 'ground', y1)
    M = np.float32([[s, 0, BODY / 2 - cx * s], [0, s, TALL - 7 - y1 * s]])
    f = lambda c: cv2.warpAffine(cv2.GaussianBlur(c, (0, 0), .45 / s * .8), M, (BODY, TALL), flags=cv2.INTER_LINEAR)
    return [rim(f(c)) for c in out]
def split(c, grid, white=None):   # white: a picture without any white of its own
    k, lab, st, cen = cv2.connectedComponentsWithStats((c[..., 3] > 38).astype(np.uint8)); H, W = c.shape[:2]; own = np.full(k, -1)
    if grid:
        for i in range(1, k): own[i] = int(cen[i][1] // (H / 2)) * 4 + int(cen[i][0] // (W / 4))
        m = 8
    else:
        big = sorted([i for i in range(1, k) if st[i][4] > 6000], key=lambda i: cen[i][0]); m = len(big)
        for i in range(1, k): own[i] = min(range(m), key=lambda j: abs(cen[big[j]][0] - cen[i][0]))
    res = []
    for j in range(m):
        q = c * (own[lab] == j)[..., None]
        if j == white: q = q * ~((q[..., :3].min(2) > 185) & (np.ptp(q[..., :3], 2) < 30))[..., None]
        x0, y0, x1, y1 = box(q); res.append(q[y0:y1, x0:x1])
    return res
def centred(p, w, h, cell, r):
    f = fit(p, w, h, cell, cell, cell, 0); f[..., :3] *= f[..., 3:] / 255     # fit() returns straight alpha standing on the floor
    ys = np.where(f[..., 3].max(1) > 5)[0]; up = (cell - (ys.max() - ys.min() + 1)) // 2 - ys.min()
    return rim(np.roll(f, up, 0), r)
def save(im, name):
    p = R + 'art/' + name; Image.fromarray(im.round().astype(np.uint8), 'RGBA').save(p, quality=84, method=6); print(name, os.path.getsize(p) // 1024, 'KB')
for n in map(int, sys.argv[1:]):
    sheet = np.zeros((TALL + PART, BODY * 3, 4), np.float32)
    for i, f in enumerate(bodies(n)): sheet[:TALL, i * BODY:(i + 1) * BODY] = f
    ps = split(cut(n, 'parts'), False); assert len(ps) == len(PARTS[n]), len(ps)
    for i, (p, h) in enumerate(zip(ps, PARTS[n])): sheet[TALL:, i * PART:(i + 1) * PART] = centred(p, PART - 10, h, PART, 4)
    save(sheet, f'bossparts-{n}.webp')
    fx = np.zeros((FX * 2, FX * 4, 4), np.float32)
    for i, p in enumerate(split(cut(n, 'fx'), True, 3 if n == 5 else None)):
        if (n, i) == (1, 7): continue                       # not used
        fx[i // 4 * FX:(i // 4 + 1) * FX, i % 4 * FX:(i % 4 + 1) * FX] = centred(p, FX - 10, FX - 10, FX, 3)
    save(fx, f'bossfx-{n}.webp')
