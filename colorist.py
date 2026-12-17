"""colorist: region-aware, flicker-free regrade and palette swap for animated takes (local, free).

Pipeline: segment.py (SAM 3 masks per region) -> look (a palette per region + global light) -> apply -> qa.

  python colorist.py look-from REF.(png|mp4) --masks MASKDIR -o look.json [--name autumn-dusk]
      Measure a look from a reference frame or take (its regions come from MASKDIR made by segment.py).
  python colorist.py look-new -o look.json --name winter --sky "#1b2a4a,#6f86b8,#e6eef8" --trees "#0e1a14,#2f4a3c" ...
      Hand-written look: each region is a gradient map, darkest colour first (classic colourist palette swap).
  python colorist.py apply TAKE.mp4 --masks MASKDIR --look look.json -o OUT.mp4 [--strength 1] [--light 0.6]
      [--protect characters] [--temp 0 --tint 0 --contrast 1 --sat 1]
  python colorist.py qa TAKE.mp4 OUT.mp4 --masks MASKDIR [-o qa_dir]
      Added flicker per region, protected-colour drift (dE), before/after sheet.

Why it doesn't flicker: every mapping is measured ONCE per shot (quantiles over sampled frames) and the same
function runs on every frame; masks are feathered in space and averaged over +-2 frames in time.
Regions are layered by priority (characters > fire > water > sky > trees > ground > rest), so each pixel's
weights sum to 1. Characters are protected by default: they only get the global light, so the characters'
costume and fur colours stay as drawn.
"""
import sys, json, warnings
warnings.filterwarnings("ignore")
import sys as _s, argparse, pathlib, subprocess, collections
import numpy as np
from PIL import Image, ImageFilter
from skimage import color
try:
    import cv2  # optional: ~4x faster Lab conversion and blurs; same results within 0.5 dE
except ImportError:
    cv2 = None
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import shots as shotlib

PRIORITY = ["characters", "fire", "dust", "water", "sky", "trees", "grass", "ground"]
# Any other region folder (your own prompts: "snow", "building", "car") is layered after fire and before water,
# in alphabetical order. Put a number in front of the name ("1_car") if you need a specific order.
NQ = 65  # quantiles per channel


# ---------- io ----------
def probe(src):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate,nb_frames", "-of", "json", src],
                         capture_output=True, text=True).stdout
    s = json.loads(out)["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    return int(s["width"]), int(s["height"]), float(num) / float(den)


def read_frames(src):
    yield from shotlib.frames(src)


def mask_regions(maskdir):
    md = pathlib.Path(maskdir)
    have = [d.name for d in md.iterdir() if d.is_dir() and not d.name.startswith("_") and any(d.glob("m*.png"))]
    known = [r for r in PRIORITY if r in have]
    extra = sorted(r for r in have if r not in PRIORITY)
    k = known.index("fire") + 1 if "fire" in known else (1 if "characters" in known else 0)
    return known[:k] + extra + known[k:]


def load_mask(maskdir, region, i, shape=None):
    """The stored mask (any size) as float 0..1; resized to shape only if shape is given."""
    f = pathlib.Path(maskdir) / region / f"m{i:05d}.png"
    if not f.exists():
        fs = sorted((pathlib.Path(maskdir) / region).glob("m*.png"))
        if not fs: return np.zeros(shape or (8, 8), np.float32)
        f = fs[min(i, len(fs) - 1)]
    m = np.asarray(Image.open(f).convert("L"), np.float32) / 255.0
    return _resize(m, shape) if shape else m


def _resize(m, shape):
    if m.shape == tuple(shape): return m
    if cv2 is not None: return cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.asarray(Image.fromarray(m).resize((shape[1], shape[0]), Image.BILINEAR), np.float32)


def _grow(m, px):
    k = int(px) * 2 + 1
    if k < 3: return m
    if cv2 is not None: return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(k)), np.float32) / 255.0


def _blur(m, sigma):
    if sigma <= 0.3: return m
    if cv2 is not None: return cv2.GaussianBlur(m, (0, 0), sigma)
    return np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(sigma)), np.float32) / 255.0


class Weights:
    """Feathered, temporally smoothed, priority-layered region weights per frame.
    Growing and feathering run at the stored mask size (cheap), then the result is scaled up to the frame."""
    def __init__(self, maskdir, regions, shape, feather=3.0, twin=2, shot_of=None, grow=None):
        self.md, self.regions, self.shape, self.feather, self.twin = maskdir, regions, shape, feather, twin
        self.shot_of = shot_of
        self.grow = feather * 2 if grow is None else grow   # frame pixels the protected character mask is grown by
        self.cache = {}

    def raw(self, r, i):
        k = (r, i)
        if k not in self.cache:
            m = load_mask(self.md, r, max(i, 0))
            s = m.shape[1] / self.shape[1]          # stored-mask pixels per frame pixel
            if r == "characters" and self.grow > 0:  # grow the protected area so its feathered edge sits outside the figure
                m = _grow(m, max(1, round(self.grow * s)))
            if self.feather > 0:
                m = _blur(m, self.feather * s)
            self.cache[k] = m                          # kept at stored size; scaled up once per frame in get()
            if len(self.cache) > 8 * max(1, len(self.regions)):
                for kk in list(self.cache)[:len(self.cache) // 2]: del self.cache[kk]
        return self.cache[k]

    def tight(self, r, i, sigma_frame_px=1.0):
        """The region's own mask (not grown), lightly softened, at frame size: where the figure really is."""
        m = load_mask(self.md, r, max(i, 0))
        s = m.shape[1] / self.shape[1]
        return _resize(_blur(m, sigma_frame_px * s), self.shape)

    def get(self, i, nframes):
        out, left = collections.OrderedDict(), np.ones(self.shape, np.float32)
        for r in self.regions:
            js = [j for j in range(i - self.twin, i + self.twin + 1) if 0 <= j < nframes
                  and (self.shot_of is None or self.shot_of[min(j, len(self.shot_of) - 1)] == self.shot_of[min(i, len(self.shot_of) - 1)])]
            m = _resize(np.mean([self.raw(r, j) for j in js], 0), self.shape)
            w = m * left; out[r] = w; left = left - w
        out["rest"] = left
        return out


# ---------- stats ----------
def lab(rgb_u8):
    x = rgb_u8.astype(np.float32) / 255.0
    return cv2.cvtColor(x, cv2.COLOR_RGB2Lab) if cv2 is not None else color.rgb2lab(x).astype(np.float32)


def unlab(L):
    if cv2 is not None:
        return cv2.cvtColor(np.ascontiguousarray(L, np.float32), cv2.COLOR_Lab2RGB)
    return color.lab2rgb(L)


def quantiles(px):  # px: N x 3 Lab
    q = np.linspace(0, 1, NQ)
    return [np.quantile(px[:, c], q).tolist() for c in range(3)] if len(px) > 50 else None


def count_frames(src):
    return sum(1 for _ in shotlib.frames(src, width=64))


def sample_region_px(src, maskdir, regions, nsample=24, thresh=0.6, shots=None, n=None):
    """Lab pixels per region, sampled from up to nsample frames of EACH shot. Streams the video once.
    Returns ({shot: {region: Nx3}}, n). With shots=None the whole video is one shot."""
    n = n or count_frames(src)
    shots = shots or [[0, n]]
    W0, H0, _ = probe(src); W = Weights(maskdir, regions, (H0, W0), feather=0, twin=0)
    want = {}
    for k, (s, e) in enumerate(shots):
        for i in np.linspace(s, max(s, e - 1), min(nsample, max(1, e - s))).astype(int): want[int(i)] = k
    px = {k: {r: [] for r in regions + ["rest"]} for k in range(len(shots))}
    for i, fr in enumerate(read_frames(src)):
        if i not in want: continue
        L = lab(fr); w = W.get(i, n)
        for r, m in w.items():
            sel = m > thresh
            if sel.sum() > 0:
                v = L[sel]
                if len(v) > 4000: v = v[np.random.default_rng(int(i)).choice(len(v), 4000, replace=False)]
                px[want[i]][r].append(v)
    return {k: {r: (np.concatenate(v) if v else np.zeros((0, 3))) for r, v in d.items()} for k, d in px.items()}, n


def pooled(per_shot):
    out = {}
    for d in per_shot.values():
        for r, v in d.items(): out.setdefault(r, []).append(v)
    return {r: np.concatenate(v) for r, v in out.items()}


# ---------- looks ----------
def hex2lab(h):
    h = h.strip().lstrip("#")
    rgb = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32)[None, None] / 255.0
    return lab((rgb * 255).round().astype(np.uint8))[0, 0]


def cmd_look_from(a):
    regions = mask_regions(a.masks)
    per, n = sample_region_px(a.ref, a.masks, regions, nsample=a.samples)
    px = pooled(per)  # a reference look pools every shot of the reference
    look = {"name": a.name or pathlib.Path(a.ref).stem, "from": a.ref, "regions": {}}
    for r, v in px.items():
        q = quantiles(v)
        if q: look["regions"][r] = {"mode": "quant", "q": q, "cover_px": int(len(v))}
    json.dump(look, open(a.o, "w")); print("look", a.o, "regions:", list(look["regions"]))


def cmd_look_new(a):
    look = {"name": a.name, "regions": {}}
    for r in PRIORITY + ["rest"]:
        v = getattr(a, r, None)
        if v: look["regions"][r] = {"mode": "gradient", "hex": [h for h in v.split(",") if h.strip()]}
    for spec in a.region or []:  # --region snow=#hex,#hex,...  (any region name segment.py produced)
        name, v = spec.split("=", 1)
        look["regions"][name.strip()] = {"mode": "gradient", "hex": [h for h in v.split(",") if h.strip()]}
    json.dump(look, open(a.o, "w"), indent=1); print("look", a.o, "regions:", list(look["regions"]))


def _limit(xg, yg, smax):
    """Cap a curve's slope at smax (anti-banding), then shift it so its middle stays where the mapping put it."""
    dx = np.diff(xg); dy = np.diff(yg)
    dy = np.clip(dy, -smax * dx, smax * dx)
    y2 = np.concatenate([[0.0], np.cumsum(dy)])
    mid = len(xg) // 2
    return y2 + (yg[mid] - y2[mid])


def build_maps(src_px, look, light, smax=2.0):
    """Per region: a function Lab(Nx3) -> Lab(Nx3), fixed for the whole shot. Every curve is slope-limited."""
    maps = {}
    qs = np.linspace(0, 1, NQ)
    for r, tgt in look["regions"].items():
        v = src_px.get(r)
        if v is None or len(v) < 50: continue
        sq = [np.quantile(v[:, c], qs) for c in range(3)]
        for c in range(3):
            sq[c] = np.maximum.accumulate(sq[c] + np.arange(NQ) * 1e-6)
        if tgt["mode"] == "quant":
            tq = [np.asarray(t) for t in tgt["q"]]
            curves = []
            for c in range(3):
                xg = np.linspace(sq[c][0] - 5, sq[c][-1] + 5, 256)
                yg = np.interp(xg, sq[c], tq[c])
                curves.append((xg, _limit(xg, yg, smax)))
            def f(x, curves=curves):
                y = np.empty_like(x)
                for c in range(3): y[:, c] = np.interp(x[:, c], *curves[c])
                y[:, 0] = light * y[:, 0] + (1 - light) * x[:, 0]
                return y
        else:  # gradient map on lightness rank: every channel is a curve of source L
            g = np.array([hex2lab(h) for h in tgt["hex"]]); g = g[np.argsort(g[:, 0])]
            gpos = np.linspace(0, 1, len(g))
            xg = np.linspace(sq[0][0] - 5, sq[0][-1] + 5, 256)
            rank = np.interp(xg, sq[0], qs)
            curves = [_limit(xg, np.interp(rank, gpos, g[:, c]), smax * (1 if c == 0 else 3)) for c in range(3)]
            def f(x, xg=xg, curves=curves):
                y = np.empty_like(x)
                for c in range(3): y[:, c] = np.interp(x[:, 0], xg, curves[c])
                y[:, 0] = light * y[:, 0] + (1 - light) * x[:, 0]
                return y
        maps[r] = f
    return maps


def global_grade(L, temp, tint, contrast, sat):
    if contrast != 1: L[..., 0] = 50 + (L[..., 0] - 50) * contrast
    if sat != 1: L[..., 1:] *= sat
    L[..., 2] += temp; L[..., 1] += tint
    np.clip(L[..., 0], 0, 100, out=L[..., 0])
    return L


def _blur_full(x, sigma):
    if cv2 is not None: return cv2.GaussianBlur(np.ascontiguousarray(x, np.float32), (0, 0), sigma)
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(x, sigma)


def decontaminate(L, G, wc, tight, amount=1.0):
    """Edge decontamination for protected characters.
    The protected area is a little larger than the figure (grown mask, soft or motion-blurred edges), so it also holds
    some of the ORIGINAL background, which then reads as a glow in the old colours. A pixel there is
    alpha * character + (1 - alpha) * background, so swap only the background part: add (1 - alpha) times the difference
    between the graded and the original background colour nearby. alpha comes from the tight (un-grown) mask."""
    H, W = wc.shape
    sig = max(4.0, 0.012 * W)
    bgw = np.clip(1.0 - wc, 0, 1)                       # pixels that are background (they got the full grade)
    den = _blur_full(bgw, sig) + 1e-4
    band = wc * (1.0 - np.clip(tight, 0, 1)) * amount   # protected, but not really the figure
    if band.max() < 1e-3: return G
    bo = np.stack([_blur_full(L[..., c] * bgw, sig) / den for c in range(3)], -1)   # original background nearby
    bn = np.stack([_blur_full(G[..., c] * bgw, sig) / den for c in range(3)], -1)   # graded background nearby
    # only pixels that actually look like the old background get corrected (never the figure's own edge colours)
    d = np.linalg.norm(L[..., 1:] - bo[..., 1:], axis=-1) + 0.5 * np.abs(L[..., 0] - bo[..., 0])
    band = band * np.clip(1.0 - d / 22.0, 0, 1)
    G += band[..., None] * (bn - bo) * np.array([0.8, 1, 1], np.float32)
    return G


def cmd_apply(a):
    look = json.load(open(a.look))
    regions = mask_regions(a.masks)
    protect = set(a.protect.split(",")) if a.protect else set()
    if "characters" in protect and "characters" not in regions:
        print("WARNING: no character masks in", a.masks, "- characters will be graded like the background "
              "(run segment.py --only characters first, or wait for it to finish)", file=sys.stderr)
    n = count_frames(a.take)
    shots = shotlib.load_or_detect(a.take, a.masks, a.shots) or [[0, n]]
    shot_of = shotlib.shot_index(shots, n)
    W_, H_, fps = probe(a.take)
    # Measurement windows: each shot is cut into stretches of about --window seconds. Every stretch is measured on its
    # own and mapped to the look, and frames blend between the two nearest stretches, so a long take that wanders
    # (camp, then a dust storm, then a river) gets curves that fit each moment, with no jumps and no per-frame pumping.
    win = max(1, int(round(a.window * fps))) if a.window > 0 else 0
    segs, seg_shot = [], []
    for k, (s0, e0) in enumerate(shots):
        nw = max(1, int(round((e0 - s0) / win))) if win else 1
        edges = np.linspace(s0, e0, nw + 1).astype(int)
        for j in range(nw):
            if edges[j + 1] > edges[j]: segs.append([int(edges[j]), int(edges[j + 1])]); seg_shot.append(k)
    print(f"{n} frames, {len(shots)} shot(s), {len(segs)} measurement window(s) of ~{a.window:g} s, blended", flush=True)
    per, _ = sample_region_px(a.take, a.masks, regions, shots=segs, n=n, nsample=a.samples)
    base = build_maps(pooled(per), look, a.light, a.max_slope)   # fallback for regions a window barely shows
    shot_pool = {}
    for j, k in enumerate(seg_shot): shot_pool.setdefault(k, {})[j] = per[j]
    shot_base = {k: build_maps({r: v for r, v in pooled(d).items() if len(v) >= 2000}, look, a.light, a.max_slope)
                 for k, d in shot_pool.items()}
    seg_maps = []
    for j in range(len(segs)):
        m = build_maps({r: v for r, v in per[j].items() if len(v) >= 2000}, look, a.light, a.max_slope)
        seg_maps.append({**base, **shot_base[seg_shot[j]], **m})
    centers = [(s0 + e0) / 2 for s0, e0 in segs]
    seg_of = np.zeros(n, int)
    for j, (s0, e0) in enumerate(segs): seg_of[s0:e0] = j
    # Characters standing inside dust/smoke/fog were drawn tinted by it. When the haze changes colour, carry the same
    # colour shift onto the protected characters, weighted by how much haze surrounds them, so they don't keep the old tint.
    haze = [r for r in (a.haze.split(",") if a.haze else []) if r in regions]
    haze_shift = []
    for j in range(len(segs)):
        d = {}
        for r in haze:
            v = per[j].get(r, np.zeros((0, 3)))
            if len(v) >= 500 and r in seg_maps[j]:
                d[r] = (seg_maps[j][r](v) - v).mean(0)   # mean Lab shift the look gives this haze here
        haze_shift.append(d)

    def blend_at(i):
        """(maps, haze shifts) for frame i: a linear blend of the two nearest windows of the same shot."""
        j = int(seg_of[min(i, n - 1)])
        k2 = j - 1 if i < centers[j] else j + 1
        if not (0 <= k2 < len(segs)) or seg_shot[k2] != seg_shot[j]:
            return seg_maps[j], haze_shift[j]
        lo_, hi_ = (k2, j) if k2 < j else (j, k2)
        t = float(np.clip((i - centers[lo_]) / max(1e-6, centers[hi_] - centers[lo_]), 0, 1))
        A, B = seg_maps[lo_], seg_maps[hi_]
        mp = {r: (lambda x, fa=A[r], fb=B.get(r, A[r]), t=t: (1 - t) * fa(x) + t * fb(x)) for r in A}
        hz = {}
        for r in set(haze_shift[lo_]) | set(haze_shift[hi_]):
            va, vb = haze_shift[lo_].get(r), haze_shift[hi_].get(r)
            hz[r] = va if vb is None else vb if va is None else (1 - t) * va + t * vb
        return mp, hz

    tmp = str(pathlib.Path(a.o).with_suffix(".noaudio.mp4"))
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W_}x{H_}",
                            "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", tmp],
                           stdin=subprocess.PIPE)
    Wt = Weights(a.masks, regions, (H_, W_), feather=a.feather, twin=2, shot_of=shot_of, grow=a.grow)
    for i, fr in enumerate(read_frames(a.take)):
        maps, hz_now = blend_at(i)
        near = {}
        for r, sh in hz_now.items():   # how much of this haze surrounds each pixel (wide blur of its mask)
            m = Wt.raw(r, i)
            near[r] = (_resize(_blur(m, 0.03 * m.shape[1]), (H_, W_)).reshape(-1), sh)
        L = lab(fr); flat = L.reshape(-1, 3); out = np.zeros_like(flat)
        wts = Wt.get(i, n)
        for r, w in wts.items():
            wf = w.reshape(-1)
            sel = wf > 1e-3
            if not sel.any(): continue
            x = flat[sel]
            if r in maps and r not in protect:
                y = maps[r](x); s = a.strength
                y = s * y + (1 - s) * x
            else:
                y = x
                if r == "characters" and r in protect and near and a.haze_carry > 0:
                    y = y.copy()
                    for hz, (nf, sh) in near.items():
                        wgt = a.haze_carry * np.clip(nf[sel] * 2.0, 0, 1)
                        ab = sh[1:]; mag = float(np.linalg.norm(ab))
                        if mag < 1e-3: continue
                        u = ab / mag
                        # take the old haze cast out of the character (never past neutral), plus a little of the new haze
                        cast = np.clip(-(y[:, 1:] @ u), 0, mag)
                        y[:, 1:] += (wgt * cast)[:, None] * u[None, :] + (0.25 * wgt)[:, None] * ab[None, :]
                        y[:, 0] += 0.3 * wgt * sh[0]
            out[sel] += y * wf[sel, None]
        G = out.reshape(L.shape)
        if a.decontaminate > 0 and "characters" in protect and "characters" in regions:
            G = decontaminate(L, G, wts["characters"], Wt.tight("characters", i), a.decontaminate)
        if a.chroma_smooth > 0:  # gradient maps amplify compression noise in flat areas (sky); soften colour only, keep line detail
            for c in (1, 2):
                if cv2 is not None: G[..., c] = cv2.GaussianBlur(np.ascontiguousarray(G[..., c]), (0, 0), a.chroma_smooth)
                else:
                    from scipy.ndimage import gaussian_filter
                    G[..., c] = gaussian_filter(G[..., c], a.chroma_smooth)
        G = global_grade(G, a.temp, a.tint, a.contrast, a.sat)
        rgb = np.clip(unlab(G) * 255 + 0.5, 0, 255).astype(np.uint8)
        enc.stdin.write(rgb.tobytes())
        if i % 60 == 0: print(f"frame {i}/{n}", flush=True)
    enc.stdin.close(); enc.wait()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-i", a.take, "-map", "0:v", "-map", "1:a?",
                    "-c:v", "copy", "-c:a", "copy", a.o], check=True)
    pathlib.Path(tmp).unlink()
    json.dump({"look": a.look, "temp": a.temp, "tint": a.tint, "contrast": a.contrast, "sat": a.sat,
               "light": a.light, "protect": a.protect, "feather": a.feather, "grow": a.grow,
               "decontaminate": a.decontaminate, "haze": a.haze, "haze_carry": a.haze_carry, "window": a.window},
              open(a.o + ".settings.json", "w"), indent=1)   # qa reads this to tell intended changes from damage
    print("wrote", a.o)


def cmd_qa(a):
    regions = mask_regions(a.masks)
    n = min(count_frames(a.take), count_frames(a.out))
    shots = shotlib.load_or_detect(a.take, a.masks, getattr(a, "shots", "auto")) or [[0, n]]
    shot_of = shotlib.shot_index(shots, n)
    W0, H0, _ = probe(a.take); shape = (H0, W0)
    Wt = Weights(a.masks, regions, shape, feather=0, twin=0)
    means = {r: ([], [], []) for r in regions + ["rest"]}; prot = []
    sfile = pathlib.Path(a.out + ".settings.json")
    gs = json.load(open(sfile)) if sfile.exists() else None   # the global grade protected regions were meant to get
    pick = set(np.linspace(0, n - 1, 6).astype(int).tolist()); keep = {}
    for i, (fa, fb) in enumerate(zip(read_frames(a.take), read_frames(a.out))):  # streams both: two frames in memory
        if i >= n: break
        if i in pick: keep[i] = (fa.copy(), fb.copy())
        la, lb = lab(fa), lab(fb); w = Wt.get(i, n)
        interior = None
        if "characters" in w:
            cm = (Wt.raw("characters", i) > 0.5).astype(np.float32)
            if cv2 is not None: cm = cv2.erode(cm, np.ones((5, 5), np.uint8))
            for hz in ("dust", "fog", "smoke"):
                if hz in regions: cm = cm * (_blur(Wt.raw(hz, i), 0.03 * cm.shape[1]) < 0.1)
            interior = _resize(cm, shape) > 0.5
        for r, m in w.items():
            sel = m > 0.6
            if sel.sum() < 200: continue
            means[r][0].append(la[sel].mean(0)); means[r][1].append(lb[sel].mean(0)); means[r][2].append(i)
            if r == "characters" and interior is not None and interior.sum() > 200:
                ref = la[interior]
                if gs: ref = global_grade(ref[None].copy(), gs["temp"], gs["tint"], gs["contrast"], gs["sat"])[0]
                prot.append(float(np.linalg.norm(ref - lb[interior], axis=1).mean()))
    rep = {"frames": n, "shots": len(shots), "regions": {}}
    for r, (ma, mb, fi) in means.items():
        if len(ma) < 3: continue
        fi = np.array(fi)
        ok = (np.diff(fi) == 1) & (shot_of[fi[1:]] == shot_of[fi[:-1]])  # neighbouring frames of the same shot only
        if ok.sum() < 2: continue
        da = np.linalg.norm(np.diff(np.array(ma), axis=0), axis=1)[ok]
        db = np.linalg.norm(np.diff(np.array(mb), axis=0), axis=1)[ok]
        rep["regions"][r] = {"flicker_in": round(float(np.median(da)), 3), "flicker_out": round(float(np.median(db)), 3),
                             "added_flicker": round(float(np.median(db) - np.median(da)), 3),
                             "shift_dE": round(float(np.linalg.norm(np.mean(mb, 0) - np.mean(ma, 0))), 2)}
    if prot: rep["protected_dE"] = round(float(np.mean(prot)), 2)
    od = pathlib.Path(a.o or (str(pathlib.Path(a.out).with_suffix("")) + "_qa")); od.mkdir(parents=True, exist_ok=True)
    tw, thh = 424, int(424 * shape[0] / shape[1])
    th = lambda im: Image.fromarray(im).resize((tw, thh))
    sheet = Image.new("RGB", (tw * len(keep), thh * 2))
    for k, i in enumerate(sorted(keep)):
        sheet.paste(th(keep[i][0]), (k * tw, 0)); sheet.paste(th(keep[i][1]), (k * tw, thh))
    sheet.save(od / "before_after.jpg", quality=90)
    flags = [f"{r}: added flicker {v['added_flicker']}" for r, v in rep["regions"].items() if v["added_flicker"] > 1.0]
    if rep.get("protected_dE", 0) > 6: flags.append(f"protected characters moved dE {rep['protected_dE']}")
    rep["flags"] = flags; rep["pass"] = not flags
    json.dump(rep, open(od / "qa.json", "w"), indent=1); print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("look-from"); p.add_argument("ref"); p.add_argument("--masks", required=True)
    p.add_argument("-o", required=True); p.add_argument("--name"); p.add_argument("--samples", type=int, default=24)
    p = sp.add_parser("look-new"); p.add_argument("-o", required=True); p.add_argument("--name", default="custom")
    for r in PRIORITY + ["rest"]: p.add_argument("--" + r)
    p.add_argument("--region", action="append", help="any other region: name=#dark,...,#light (repeatable)")
    p = sp.add_parser("apply"); p.add_argument("take"); p.add_argument("--masks", required=True)
    p.add_argument("--look", required=True); p.add_argument("-o", required=True)
    p.add_argument("--strength", type=float, default=1.0); p.add_argument("--light", type=float, default=0.6)
    p.add_argument("--protect", default="characters"); p.add_argument("--feather", type=float, default=3.0)
    p.add_argument("--max-slope", dest="max_slope", type=float, default=2.0)
    p.add_argument("--chroma-smooth", dest="chroma_smooth", type=float, default=1.2)
    p.add_argument("--temp", type=float, default=0); p.add_argument("--tint", type=float, default=0)
    p.add_argument("--contrast", type=float, default=1); p.add_argument("--sat", type=float, default=1)
    p.add_argument("--shots", default="auto", help="auto (masks/shots.json, else detect) | none | shots.json")
    p.add_argument("--window", type=float, default=4.0, help="seconds per measurement window inside a shot, blended (0 = one per shot)")
    p.add_argument("--samples", type=int, default=16, help="frames sampled per measurement window")
    p.add_argument("--grow", type=float, default=None, help="px the protected character mask is grown (default 2 x feather); lower = thinner leftover edge")
    p.add_argument("--decontaminate", type=float, default=1.0, help="replace the old background left around protected characters (0 = off)")
    p.add_argument("--haze", default="dust", help="regions whose colour change carries onto protected characters inside them")
    p.add_argument("--haze-carry", dest="haze_carry", type=float, default=0.8, help="0 = off, 1 = full shift")
    p = sp.add_parser("qa"); p.add_argument("take"); p.add_argument("out"); p.add_argument("--masks", required=True)
    p.add_argument("-o"); p.add_argument("--shots", default="auto")
    a = ap.parse_args()
    {"look-from": cmd_look_from, "look-new": cmd_look_new, "apply": cmd_apply, "qa": cmd_qa}[a.cmd](a)


if __name__ == "__main__":
    main()
