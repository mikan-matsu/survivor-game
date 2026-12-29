"""Stitch ground picture -> art/ground-<n>.webp, a 768 px tile that repeats without a seam. usage: python3 tools/ground_tile.py N"""
import sys, os
import cv2, numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'
n, S = sys.argv[1], 768
im = cv2.imread(R + f'docs/design/stitch/ground-{n}.jpg').astype(np.float32); h, w = im.shape[:2]; m = min(h, w)
im = im[(h - m) // 2:(h + m) // 2, (w - m) // 2:(w + m) // 2]; b = int(m * .04); im = cv2.resize(im[b:-b, b:-b], (S, S), interpolation=cv2.INTER_AREA)
MEAN = {'1': (100, 192, 128)}               # BGR: the meadow came out greyish
low = cv2.GaussianBlur(im, (0, 0), 90, borderType=cv2.BORDER_REFLECT); im = im - low + np.array(MEAN.get(n, low.mean((0, 1))))      # even light, so the repeat does not show
d = np.minimum(np.arange(S), S - 1 - np.arange(S)) / S; e = np.minimum(d[:, None], d[None, :])
k = np.clip((e - .06) / .10, 0, 1)[..., None]; k = k * k * (3 - 2 * k)
out = im * k + np.roll(im, (S // 2, S // 2), (0, 1)) * (1 - k)          # the rolled copy is continuous over the edge
p = R + f'art/ground-{n}.webp'; cv2.imwrite(p, out.clip(0, 255).astype(np.uint8), [cv2.IMWRITE_WEBP_QUALITY, 78]); print('ground', n, os.path.getsize(p) // 1024, 'KB')
