"""Buildings, walls and liquids of a stage, and the pictures of the wave events.
build-<n>.jpg  -> art/build-<n>.webp : 3 x 2 cells of 300 px, foot of every building on the bottom line
wallt/f-<n>.jpg -> art/walls-<n>.webp : 512 x 512 wall top (320 units, repeats) and below it a 512 x 64 front strip (40 units high)
liquid-<n>.jpg -> art/liquid-<n>.webp : 512 px, repeats. events.jpg -> art/events.webp : 4 x 2 cells of 200 px. bridge.jpg -> art/bridge.webp
usage: python3 tools/stage_parts.py [names, e.g. build-1 walls-2 liquid-4 events bridge]   (nothing = all)"""
import sys, os
import cv2, numpy as np
from PIL import Image
from cutlib import cutout, fit
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'; D = R + 'docs/design/stitch/'
HOLES = {'build-1': [(1078, 197), (1144, 202), (1087, 167), (1160, 175)]}
def save(a, name, q=84):
    p = R + f'art/{name}.webp'; Image.fromarray(a.round().clip(0, 255).astype(np.uint8), 'RGBA' if a.shape[2] == 4 else 'RGB').save(p, quality=q, method=6); print(name, a.shape[1], 'x', a.shape[0], os.path.getsize(p) // 1024, 'KB')
def cells(name, cols, rows, size, out=None):
    c = cutout(D + name + '.jpg', HOLES.get(name, []), name); H, W = c.shape[:2]
    if name == 'events':                                                  # the pale glow round the crystal post was cut raggedly: drop it
        q = c[10:int(H * .40), W // 2:W * 3 // 4]; q[(q[..., :3].max(2) - q[..., :3].min(2) < 95) & (q[..., 2] > 150)] = 0
    n, lab, st, cen = cv2.connectedComponentsWithStats((c[..., 3] > 38).astype(np.uint8)); own = np.full(n, -1)
    for i in range(1, n):
        if st[i][4] >= 60: own[i] = int(cen[i][1] // (H / rows)) * cols + int(cen[i][0] // (W / cols))
    sheet = np.zeros((size * rows, size * cols, 4), np.float32)
    for k in range(cols * rows):
        m = own[lab] == k; ys, xs = np.where(m); p = (c * m[..., None])[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        y, x = k // cols * size, k % cols * size; sheet[y:y + size, x:x + size] = fit(p, size - 4, size - 4, size, size, size - 2)
        print(' ', name, k, 'w/h %.2f' % (p.shape[1] / p.shape[0]))
    save(sheet, out or name)
def repeat(src):
    """Cut out one period of the pattern: the crop whose opposite edges look the most alike."""
    im = np.asarray(Image.open(src).convert('RGB')).astype(np.float32); s = min(im.shape[:2]); im = cv2.resize(im[:s, :s], (512, 512), interpolation=cv2.INTER_AREA); g = cv2.GaussianBlur(im, (0, 0), 1)
    def cut(a):                                                           # along the second axis
        best = min((np.abs(a[:, x:x + 10] - a[:, x + p:x + p + 10]).mean() - p * .01, x, p) for p in range(230, 500, 2) for x in range(0, 502 - p, 4)); return best
    e, x, w = cut(g); e2, y, h = cut(g[:, x:x + w].transpose(1, 0, 2)); print('  period', w, h, 'edge difference %.1f %.1f' % (e + w * .01, e2 + h * .01))
    out = im[y:y + h, x:x + w].copy(); k = np.linspace(0, 1, 10)
    out[:, :10] = im[y:y + h, x + w:x + w + 10] * (1 - k)[None, :, None] + out[:, :10] * k[None, :, None]
    t = im[y + h:y + h + 10, x:x + w]; out[:10] = t * (1 - k)[:, None, None] + out[:10] * k[:, None, None]
    return out
def walls(n):
    top = cv2.resize(repeat(D + f'wallt-{n}.jpg'), (512, 512), interpolation=cv2.INTER_CUBIC)
    f = repeat(D + f'wallf-{n}.jpg'); f = cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA); f = np.hstack([f, f])[:64]
    f = f * np.linspace(1.08, .86, 64)[:, None, None]                     # lit from above
    save(np.vstack([top, f]), f'walls-{n}', 80)
def liquid(n): save(cv2.resize(repeat(D + f'liquid-{n}.jpg'), (512, 512), interpolation=cv2.INTER_CUBIC), f'liquid-{n}', 78)
for a in sys.argv[1:] or [f'{k}-{n}' for n in range(1, 6) for k in ('build', 'walls')] + ['liquid-1', 'liquid-4', 'liquid-5', 'events', 'bridge']:
    k, _, n = a.partition('-')
    if k == 'build': cells(a, 3, 2, 300)
    elif k == 'walls': walls(n)
    elif k == 'liquid': liquid(n)
    elif k == 'events': cells(a, 4, 2, 200)
    elif k == 'bridge': cells(a, 2, 1, 256)
