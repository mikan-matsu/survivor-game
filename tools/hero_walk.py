"""Build art/hero-walk.webp from the Stitch pictures docs/design/stitch/hero-*.jpg.
8 x 8 cells: 16 walk frames for each view in the order of VIEWS (left-facing views are mirrored in the game).
Each picture is cut out of its white sticker border; each boot becomes a part that moves from the hip.
A cell is the game's hero box (64 x 84 units) at 2x. The printed orb positions go into HERO_ORB in index.html.
usage: python3 tools/hero_walk.py [PREVIEW_DIR]"""
import sys, os
import cv2, numpy as np
from PIL import Image
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'
N, CW, CH = 16, 128, 168
TALL = 139                     # hat top to soles, in cell pixels
AX, AY = 32 * 2, 76 * 2        # where the middle of the feet sits in a cell
INK = np.array([88, 38, 28], np.float32)
# feet = middle of the soles; hem = lower edge of the robe; boots = (left, right, stocking left, stocking right); toward: +1 walks to the viewer, -1 away, 0 sideways
VIEWS = [
    dict(src='hero-sticker', feet=(520, 878), orb=(723, 546), toward=0, hem=[(430, 816), (448, 820.5), (475, 824.5), (510, 826.5), (540, 826), (565, 823.5), (590, 819), (612, 812)], boots=[(430, 520, 447, 495), (520, 616, 536, 586)]),
    dict(src='hero-front', feet=(511, 898), orb=(725, 499), toward=1, hem=[(392, 809), (412, 817), (435, 823), (470, 828.5), (511, 830), (550, 829), (590, 823), (628, 812)], boots=[(400, 510, 435, 488), (510, 622, 534, 586)]),
    dict(src='hero-back', feet=(514, 877), orb=(718, 514), toward=-1, hem=[(405, 809), (425, 815), (445, 819.5), (480, 824), (514, 825.5), (550, 824), (585, 819), (622, 810)], boots=[(430, 514, 445, 494), (514, 600, 535, 584)]),
    dict(src='hero-bdiag', feet=(516, 875), orb=(721, 544), toward=0, hem=[(395, 806), (415, 814), (432, 819), (470, 824), (510, 825.5), (550, 822.5), (588, 817), (616, 808)], boots=[(425, 510, 433, 484), (522, 616, 534, 586)]),
]

def cutout(src):
    im = np.asarray(Image.open(R + f'docs/design/stitch/{src}.jpg').convert('RGB')).astype(np.float32)
    H, W = im.shape[:2]
    # paper, white border and its shadow are all light and grey: flood them from the edge
    light = ((im.min(2) > 165) & (im.max(2) - im.min(2) < 26)).astype(np.uint8)
    _, lab = cv2.connectedComponents(light, connectivity=4)
    bg = lab == lab[2, 2]
    near = cv2.dilate(bg.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3).astype(bool)
    white = np.array([253, 253, 253], np.float32)
    a = np.ones((H, W), np.float32)
    a[near] = np.clip(np.linalg.norm(im - white, axis=2) / np.linalg.norm(INK - white), 0, 1)[near]
    a[bg] = 0
    _, lab, st, _ = cv2.connectedComponentsWithStats((a > .1).astype(np.uint8))
    a[lab != 1 + st[1:, 4].argmax()] = 0        # drops the little stars
    rgb = im.copy()
    rgb[near] = np.clip((im - white * (1 - a[..., None])) / np.maximum(a[..., None], .08), 0, 255)[near]
    return np.dstack([rgb, a * 255])
def over(d, s):
    sa, da = s[..., 3:] / 255, d[..., 3:] / 255; o = sa + da * (1 - sa)
    return np.dstack([(s[..., :3] * sa + d[..., :3] * da * (1 - sa)) / np.maximum(o, 1e-4), o * 255])
def T(x, y): return np.array([[1, 0, x], [0, 1, y], [0, 0, 1.]])
def Rot(d): t = np.radians(d); return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1.]])
def about(p, m): return T(*p) @ m @ T(-p[0], -p[1])
def rim(f, r=2):                # the same dark rim as the enemies, so the hero stays readable in a crowd
    m = f[..., 3]; o = np.zeros_like(f); o[..., :3] = (21, 10, 34)
    for t in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        o[..., 3] = np.maximum(o[..., 3], cv2.warpAffine(m, np.float32([[1, 0, r * np.cos(t)], [0, 1, r * np.sin(t)]]), (CW, CH)))
    return over(o, f)

def walk(v):
    cut = cutout(v['src']); H, W = cut.shape[:2]
    fx, fy = v['feet']; top = np.where(cut[..., 3].max(1) > 128)[0][0]
    K = TALL / (fy - top); hem = v['hem']
    def mask(pts):
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(np.array(pts) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        return m.astype(np.float32) / 255
    def flat(c, m): o = np.zeros((H, W, 4), np.float32); o[..., :3] = c; o[..., 3] = m * 255; return o
    body = cut.copy(); body[..., 3] *= 1 - mask(hem + [(hem[-1][0] + 2, 920), (hem[0][0] - 2, 920)])
    ay = max(y for _, y in hem) - 2             # the boot starts here; above it a stocking goes up behind the robe
    def boot(x0, x1, l, r):
        b = cut.copy(); b[..., 3] *= mask([(x0, ay), (x1, ay), (x1, 920), (x0, 920)])
        s = over(flat(INK, mask([(l, 770), (r, 770), (r, ay + 8), (l, ay + 8)])), flat((104, 92, 84), mask([(l + 6, 770), (r - 6, 770), (r - 6, ay + 5), (l + 6, ay + 5)])))
        return over(s, b)
    boots = [(boot(*b), ((b[2] + b[3]) / 2, 770)) for b in v['boots']]
    SS = 4                      # draw big, then shrink: clean edges
    cell = np.diag([SS, SS, 1.]) @ T(AX, AY) @ np.diag([K, K, 1.]) @ T(-fx, -fy)
    def put(img, m):
        i = img.copy(); i[..., :3] *= i[..., 3:] / 255
        o = cv2.warpAffine(i, (cell @ m)[:2], (CW * SS, CH * SS), flags=cv2.INTER_LINEAR)
        o = cv2.resize(o, (CW, CH), interpolation=cv2.INTER_AREA)
        o[..., :3] /= np.maximum(o[..., 3:] / 255, 1e-3); return o
    def frame(k):
        p = k / N * 2 * np.pi; f = np.zeros((CH, CW, 4), np.float32)
        bob = 9 - 9 * abs(np.cos(p))            # lowest when the feet are far apart
        for (img, hip), q in zip(boots, (p, p + np.pi)):
            step, lift = np.sin(q), max(0, np.cos(q))
            if v['toward']:                     # the front foot is lower in the picture and a little bigger
                near = step * v['toward']; z = 1 + .07 * near
                m = T(0, near * 9 - lift * 26) @ about((hip[0], ay), np.diag([z, z, 1.]))
            else: m = T(step * 15, -lift * 24) @ about(hip, Rot(-step * 17))
            f = over(f, put(img, m))
        return rim(over(f, put(body, T(0, bob) @ about((fx, fy), Rot((2.4 if v['toward'] else 1.6) * np.sin(p))))))
    print(v['src'], 'orb', [round((v['orb'][0] - fx) * K / 2 * .9), round(((v['orb'][1] - fy) * K / 2 + 2) * .9)])
    return [frame(k) for k in range(N)]

frames = [f for v in VIEWS for f in walk(v)]
sheet = np.zeros((CH * 8, CW * 8, 4), np.float32)
for k, f in enumerate(frames):
    edge = max(f[0, :, 3].max(), f[-1, :, 3].max(), f[:, 0, 3].max(), f[:, -1, 3].max())
    assert edge < 3, f'frame {k} touches the cell edge ({edge})'
    y, x = k // 8 * CH, k % 8 * CW; sheet[y:y + CH, x:x + CW] = f
im = Image.fromarray(sheet.clip(0, 255).round().astype(np.uint8), 'RGBA')
os.makedirs(R + 'art', exist_ok=True)
im.save(R + 'art/hero-walk.webp', quality=84, method=6)
print('hero-walk.webp', os.path.getsize(R + 'art/hero-walk.webp') // 1024, 'KB')
if len(sys.argv) > 1:
    g = Image.new('RGBA', im.size, (91, 171, 82, 255)); g.alpha_composite(im); g.save(sys.argv[1] + '/walk.png')
