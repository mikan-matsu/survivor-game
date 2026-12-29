"""Cut a Stitch sheet of 8 characters or objects (two rows of four) into art/<name>.webp: 4 x 2 cells.
Characters: 160 px cells with a dark rim. Scenery (name props-*): 240 px cells, no rim.
usage: python3 tools/enemy_sheet.py in.jpg name [numbers (0-7) to mirror, e.g. 1,4 or -] [x,y of a hole to clear | x,y,r of a pale round part to keep]..."""
import sys, os
import cv2, numpy as np
from PIL import Image
from cutlib import cutout, fit
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'
src, name = sys.argv[1:3]
flip = {int(i) for i in sys.argv[3].split(',') if i != '-'} if len(sys.argv) > 3 else set()
props = name.startswith('props')
CELL, RIM = (240, 0) if props else (160, 3); FIT, GROUND = CELL - 14, CELL - 6
c = cutout(src, [tuple(map(int, h.split(','))) for h in sys.argv[4:]], name); H, W = c.shape[:2]
n, lab, st, cen = cv2.connectedComponentsWithStats((c[..., 3] > 38).astype(np.uint8))
own = np.full(n, -1)
for i in range(1, n):
    if st[i][4] >= 60: own[i] = int(cen[i][1] // (H / 2)) * 4 + int(cen[i][0] // (W / 4))
sheet = np.zeros((CELL * 2, CELL * 4, 4), np.float32)
for k in range(8):
    m = own[lab] == k; ys, xs = np.where(m); assert len(ys), f'nothing in cell {k}'
    p = (c * m[..., None])[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    y, x = k // 4 * CELL, k % 4 * CELL
    sheet[y:y + CELL, x:x + CELL] = fit(p[:, ::-1] if k in flip else p, FIT, FIT, CELL, CELL, GROUND, RIM)
p = R + f'art/{name}.webp'
Image.fromarray(sheet.round().astype(np.uint8), 'RGBA').save(p, quality=86, method=6); print(name, os.path.getsize(p) // 1024, 'KB')
