"""Shared: cut Stitch sticker pictures (white border on light grey paper) out of their background."""
import cv2, numpy as np
from PIL import Image
def cutout(src, holes=(), name=''):
    """holes: (x, y) = closed-off white to clear, (x, y, r) = pale round part to keep. Returns premultiplied RGBA floats."""
    im = np.asarray(Image.open(src).convert('RGB')).astype(np.float32); H, W = im.shape[:2]
    light = ((im.min(2) > 165) & (im.max(2) - im.min(2) < 14)).astype(np.uint8)
    n, lab = cv2.connectedComponents(cv2.erode(light, np.ones((3, 3), np.uint8)), connectivity=4)   # eroded: a thin gap in an outline does not leak
    grow = lambda m: cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & (light > 0)
    bg = lab == lab[4, 4]
    for i in range(1, n):                          # closed-off white: listed, so a person can say which ones are holes
        m = lab == i
        if (lab[4, 4] != i) and m.sum() > 25 and im[m].mean() > 246:
            ys, xs = np.where(m); j = len(ys) // 2; print(f'{name}: closed white at {xs[j]},{ys[j]} area {m.sum()}')
    for h in holes:
        if len(h) == 3: continue
        bg |= lab == lab[h[1], h[0]] if lab[h[1], h[0]] else False
    bg = grow(bg)
    for x, y, r in (h for h in holes if len(h) == 3): bg &= np.hypot(*(np.indices((H, W)) - np.array([y, x])[:, None, None])) > r
    near = cv2.dilate(bg.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(bool) & ~bg
    ink, white = np.array([88, 45, 35], np.float32), np.array([253, 253, 253], np.float32)
    a = np.ones((H, W), np.float32)
    a[near] = np.clip(np.linalg.norm(im - white, axis=2) / np.linalg.norm(ink - white), 0, 1)[near]; a[bg] = 0
    rgb = im.copy(); rgb[near] = np.clip((im - white * (1 - a[..., None])) / np.maximum(a[..., None], .08), 0, 255)[near]
    return np.dstack([rgb * a[..., None], a * 255])
def fit(c, w, h, cw, ch, ground, rim=0):
    """Scale a premultiplied cut-out into w x h, stand it on the ground line of a cw x ch cell, add a dark rim."""
    s = min(w / c.shape[1], h / c.shape[0]); c = cv2.resize(c.astype(np.float32), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    f = np.zeros((ch, cw, 4), np.float32); hh, ww = c.shape[:2]; x = (cw - ww) // 2; f[ground - hh:ground, x:x + ww] = c
    if rim:
        r = np.max([cv2.warpAffine(f[..., 3], np.float32([[1, 0, rim * np.cos(t)], [0, 1, rim * np.sin(t)]]), (cw, ch)) for t in np.linspace(0, 2 * np.pi, 16, endpoint=False)], 0)
        k = r[..., None] * (1 - f[..., 3:] / 255); f = f + np.dstack([k / 255 * np.array([21, 10, 34]), k])
    f[..., :3] /= np.maximum(f[..., 3:] / 255, 1e-4)
    return f.clip(0, 255)
