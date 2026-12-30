"""Cut the Stitch UI pictures (docs/design/stitch/ui-*.jpg) into art/: ui.webp (128 px cells, 8 per row; the order of
CELLS is the order in index.html), fx.webp (burst, smoke: 256 px), frame pictures, the logo, the title cast and backgrounds."""
import os, cv2, numpy as np
from PIL import Image
from cutlib import cutout, fit
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'; D = R + 'docs/design/stitch/'
HOLES = {'ui-icons-2': [(1087, 541)], 'ui-icons-4': [(837, 510), (846, 566)], 'ui-logo': [(585, 315), (985, 421)],
         'enemies-1': [(1190, 111)], 'enemies-2': [(636, 195), (1062, 614)]}
cache, labels = {}, {}
def sheet(n):
    if n not in cache: cache[n] = cutout(D + n + '.jpg', HOLES.get(n, ()), n)
    return cache[n]
def trim(p):
    ys, xs = np.where(p[..., 3] > 38); return p[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
def part(n, box):
    """The connected pieces whose centre lies inside box (x0, y0, x1, y1)."""
    c = sheet(n)
    if n not in labels: labels[n] = cv2.connectedComponentsWithStats((c[..., 3] > 38).astype(np.uint8))
    k, lab, st, cen = labels[n]; own = np.zeros(k, bool)
    for i in range(1, k): own[i] = st[i][4] >= 60 and box[0] <= cen[i][0] < box[2] and box[1] <= cen[i][1] < box[3]
    assert own.any(), (n, box); return trim(c * own[lab][..., None])
def cell(n, i, rows=2): return part(n, (i % 4 * 344, i // 4 * (768 // rows), i % 4 * 344 + 344, (i // 4 + 1) * (768 // rows)))
def turn(p, deg):
    h, w = p.shape[:2]; s = int(np.hypot(h, w)) + 4; m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1); m[:, 2] += (s - w) / 2, (s - h) / 2
    return trim(cv2.warpAffine(p.astype(np.float32), m, (s, s), flags=cv2.INTER_CUBIC).clip(0, 255))
def save(a, name, q=88):
    p = R + f'art/{name}.webp'; Image.fromarray(a.round().astype(np.uint8), 'RGBA').save(p, quality=q, method=6); print(name, a.shape[1], a.shape[0], os.path.getsize(p) // 1024, 'KB')
def straight(p): p = p.copy(); p[..., :3] /= np.maximum(p[..., 3:] / 255, 1e-4); return p.clip(0, 255)
def grid(items, size, cols, name, pad=4):
    f = np.zeros((size * -(-len(items) // cols), size * cols, 4), np.float32)
    for i, p in enumerate(items):
        if p is None: continue
        s = min((size - 2 * pad) / p.shape[1], (size - 2 * pad) / p.shape[0]); h = round(p.shape[0] * s)
        y, x = i // cols * size, i % cols * size
        f[y:y + size, x:x + size] = fit(p, size - 2 * pad, size - 2 * pad, size, size, (size + h) // 2)
    save(f, name)
P, A, B, I1, I2, I3, I4 = 'ui-pickups', 'ui-effects-a', 'ui-effects-b', 'ui-icons-1', 'ui-icons-2', 'ui-icons-3', 'ui-icons-4'
comet = lambda i: turn(cell(A, i, 1), 136)          # drawn flying down-left: turned so that it flies to the right
# skill cards: every picture shows the thing that gets stronger (the comet = the hero's magic bolt); the seals alone serve the tiny HUD discs
SA, SB, SC = 'ui-skills-a', 'ui-skills-b', 'ui-skills-c'
seal = lambda i: part(SA, (i * 344 + 170, 560, i * 344 + 344, 768))
CELLS = [cell(P, i) for i in range(8)] + [comet(0), comet(1), comet(2), turn(cell(A, 3, 1), -45), cell(B, 0, 1), cell(B, 3, 1), cell(I3, 1), cell(I3, 2),
  part(I4, (60, 100, 390, 384)), part(I4, (400, 100, 760, 384)), cell(I3, 5), cell(I3, 6), cell(I3, 7), seal(0), seal(1), seal(2),
  cell(SB, 0), cell(A, 0, 1), cell(SB, 2), cell(SA, 5), cell(SA, 0), cell(SC, 0, 1), cell(SB, 1), cell(SA, 7),
  turn(cell(A, 3, 1), -5), cell(SC, 3, 1), cell(SC, 1, 1), cell(SC, 2, 1), cell(SA, 4), cell(SA, 6), cell(SB, 3), seal(3)]
grid(CELLS, 128, 8, 'ui'); grid([cell(B, 1, 1), cell(B, 2, 1)], 256, 2, 'fx')
for n, box in {'panel': (0, 0, 450, 384), 'card': (450, 0, 920, 384), 'btn-orange': (920, 0, 1376, 384), 'btn-teal': (0, 384, 460, 768), 'btn-purple': (460, 384, 920, 768), 'badge': (920, 384, 1376, 768)}.items():
    save(straight(part('ui-frames', box)), 'ui-' + n, 92)
save(straight(part('ui-logo', (300, 60, 1130, 700))), 'logo', 90)
# the title cast: the hero with the first enemies around, all standing on one line
f = np.zeros((560, 1160, 4), np.float32)
def put(p, x, base, h, mirror=False):
    global f
    s = h / p.shape[0]; p = cv2.resize(p.astype(np.float32), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)[:, ::-1 if mirror else 1]
    y, x = base - p.shape[0], int(x - p.shape[1] / 2); q = f[y:base, x:x + p.shape[1]]; q[:] = p + q * (1 - p[..., 3:] / 255)
e1 = lambda i: cell('enemies-1', i)
put(e1(7), 170, 500, 230); put(cell('enemies-2', 7), 985, 500, 220, True); put(e1(1), 330, 200, 150); put(e1(3), 850, 215, 170, True)
put(e1(0), 345, 530, 190); put(e1(4), 800, 535, 185, True); put(e1(2), 50, 545, 150); put(e1(2), 1100, 545, 150, True)
put(trim(cutout(D + 'hero-sticker.jpg', (), 'hero')), 575, 550, 520)
save(straight(f), 'title-cast', 88)
for n in ('land', 'port'): Image.open(D + f'ui-title-{n}.jpg').convert('RGB').save(R + f'art/title-{n}.webp', quality=80, method=6)
