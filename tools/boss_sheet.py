"""Boss: resting pose + attack pose -> art/boss-<n>.webp, two 440 px cells. usage: python3 tools/boss_sheet.py N [a|b,x,y hole]..."""
import sys, os
import cv2, numpy as np
from PIL import Image
from cutlib import cutout, fit
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'
n, C = sys.argv[1], 440; cells = []
for v in 'ab':
    holes = [tuple(map(int, h.split(',')[1:])) for h in sys.argv[2:] if h[0] == v]
    c = cutout(R + f'docs/design/stitch/boss-{n}{v}.jpg', holes, f'boss-{n}{v}')
    k, lab, st, _ = cv2.connectedComponentsWithStats((c[..., 3] > 38).astype(np.uint8))
    c = c * np.isin(lab, [i for i in range(1, k) if st[i][4] >= 150])[..., None]
    ys, xs = np.where(c[..., 3] > 38); cells.append(c[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
sheet = np.hstack([fit(c, C - 14, C - 14, C, C, C - 7, 4) for c in cells]); p = R + f'art/boss-{n}.webp'
Image.fromarray(sheet.round().astype(np.uint8), 'RGBA').save(p, quality=84, method=6); print('boss', n, os.path.getsize(p) // 1024, 'KB')
