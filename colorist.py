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

PRIORITY = ["characters", "fire", "water", "sky", "trees", "ground"]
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
    W, H, fps = probe(src)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", src, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         stdout=subprocess.PIPE)
    n = W * H * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n: break
        yield np.frombuffer(b, np.uint8).reshape(H, W, 3)


def mask_regions(maskdir):
    md = pathlib.Path(maskdir)
    return [r for r in PRIORITY if (md / r).is_dir() and any((md / r).glob("m*.png"))]


def load_mask(maskdir, region, i, shape):
    f = pathlib.Path(maskdir) / region / f"m{i:05d}.png"
    if not f.exists():
        fs = sorted((pathlib.Path(maskdir) / region).glob("m*.png"))
        if not fs: return np.zeros(shape, np.float32)
        f = fs[min(i, len(fs) - 1)]
    im = Image.open(f).convert("L")
    if im.size != (shape[1], shape[0]): im = im.resize((shape[1], shape[0]), Image.NEAREST)
    return np.asarray(im, np.float32) / 255.0


class Weights:
    """Feathered, temporally smoothed, priority-layered region weights per frame."""
    def __init__(self, maskdir, regions, shape, feather=3.0, twin=2):
        self.md, self.regions, self.shape, self.feather, self.twin = maskdir, regions, shape, feather, twin
        self.cache = {}

    def raw(self, r, i):
        k = (r, i)
        if k not in self.cache:
            m = load_mask(self.md, r, max(i, 0), self.shape)
            if r == "characters" and self.feather > 0:  # grow the protected area so its feathered edge sits outside the figure
                g = int(self.feather * 2) * 2 + 1
                m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(g)), np.float32) / 255.0
            if self.feather > 0:
                m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(
                    ImageFilter.GaussianBlur(self.feather)), np.float32) / 255.0
            self.cache[k] = m
            if len(self.cache) > 64 * max(1, len(self.regions)):
                for kk in list(self.cache)[:len(self.cache) // 2]: del self.cache[kk]
        return self.cache[k]

    def get(self, i, nframes):
        out, left = collections.OrderedDict(), np.ones(self.shape, np.float32)
        for r in self.regions:
            js = [j for j in range(i - self.twin, i + self.twin + 1) if 0 <= j < nframes]
            m = np.mean([self.raw(r, j) for j in js], 0)
            w = m * left; out[r] = w; left = left - w
        out["rest"] = left
        return out


# ---------- stats ----------
def lab(rgb_u8):
    return color.rgb2lab(rgb_u8.astype(np.float32) / 255.0)


def quantiles(px):  # px: N x 3 Lab
    q = np.linspace(0, 1, NQ)
    return [np.quantile(px[:, c], q).tolist() for c in range(3)] if len(px) > 50 else None


def sample_region_px(src, maskdir, regions, nsample=24, thresh=0.6):
    frames = list(read_frames(src))
    n = len(frames); pick = np.linspace(0, n - 1, min(nsample, n)).astype(int)
    shape = frames[0].shape[:2]; W = Weights(maskdir, regions, shape, feather=0, twin=0)
    px = {r: [] for r in regions + ["rest"]}
    for i in pick:
        L = lab(frames[i]); w = W.get(i, n)
        for r, m in w.items():
            sel = m > thresh
            if sel.sum() > 0:
                v = L[sel]
                if len(v) > 4000: v = v[np.random.default_rng(int(i)).choice(len(v), 4000, replace=False)]
                px[r].append(v)
    return {r: (np.concatenate(v) if v else np.zeros((0, 3))) for r, v in px.items()}, n


# ---------- looks ----------
def hex2lab(h):
    h = h.strip().lstrip("#")
    rgb = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32)[None, None] / 255.0
    return color.rgb2lab(rgb)[0, 0]


def cmd_look_from(a):
    regions = mask_regions(a.masks)
    px, n = sample_region_px(a.ref, a.masks, regions, nsample=a.samples)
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


def cmd_apply(a):
    look = json.load(open(a.look))
    regions = mask_regions(a.masks)
    protect = set(a.protect.split(",")) if a.protect else set()
    if "characters" in protect and "characters" not in regions:
        print("WARNING: no character masks in", a.masks, "- characters will be graded like the background "
              "(run segment.py --only characters first, or wait for it to finish)", file=sys.stderr)
    src_px, n = sample_region_px(a.take, a.masks, regions)
    maps = build_maps(src_px, look, a.light, a.max_slope)
    W_, H_, fps = probe(a.take)
    tmp = str(pathlib.Path(a.o).with_suffix(".noaudio.mp4"))
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W_}x{H_}",
                            "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", tmp],
                           stdin=subprocess.PIPE)
    Wt = Weights(a.masks, regions, (H_, W_), feather=a.feather, twin=2)
    for i, fr in enumerate(read_frames(a.take)):
        L = lab(fr); flat = L.reshape(-1, 3); out = np.zeros_like(flat)
        for r, w in Wt.get(i, n).items():
            wf = w.reshape(-1)
            sel = wf > 1e-3
            if not sel.any(): continue
            x = flat[sel]
            if r in maps and r not in protect:
                y = maps[r](x); s = a.strength
                y = s * y + (1 - s) * x
            else:
                y = x
            out[sel] += y * wf[sel, None]
        G = out.reshape(L.shape)
        if a.chroma_smooth > 0:  # gradient maps amplify compression noise in flat areas (sky); soften colour only, keep line detail
            from scipy.ndimage import gaussian_filter
            for c in (1, 2): G[..., c] = gaussian_filter(G[..., c], a.chroma_smooth)
        G = global_grade(G, a.temp, a.tint, a.contrast, a.sat)
        rgb = np.clip(color.lab2rgb(G) * 255 + 0.5, 0, 255).astype(np.uint8)
        enc.stdin.write(rgb.tobytes())
        if i % 60 == 0: print(f"frame {i}/{n}", flush=True)
    enc.stdin.close(); enc.wait()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-i", a.take, "-map", "0:v", "-map", "1:a?",
                    "-c:v", "copy", "-c:a", "copy", a.o], check=True)
    pathlib.Path(tmp).unlink()
    print("wrote", a.o)


def cmd_qa(a):
    regions = mask_regions(a.masks)
    A = list(read_frames(a.take)); B = list(read_frames(a.out)); n = min(len(A), len(B))
    shape = A[0].shape[:2]; Wt = Weights(a.masks, regions, shape, feather=0, twin=0)
    means = {r: ([], []) for r in regions + ["rest"]}; prot = []
    for i in range(n):
        la, lb = lab(A[i]), lab(B[i]); w = Wt.get(i, n)
        for r, m in w.items():
            sel = m > 0.6
            if sel.sum() < 200: continue
            means[r][0].append(la[sel].mean(0)); means[r][1].append(lb[sel].mean(0))
            if r == "characters": prot.append(float(np.linalg.norm(la[sel] - lb[sel], axis=1).mean()))
    rep = {"frames": n, "regions": {}}
    for r, (ma, mb) in means.items():
        if len(ma) < 3: continue
        da = np.linalg.norm(np.diff(np.array(ma), axis=0), axis=1)
        db = np.linalg.norm(np.diff(np.array(mb), axis=0), axis=1)
        rep["regions"][r] = {"flicker_in": round(float(np.median(da)), 3), "flicker_out": round(float(np.median(db)), 3),
                             "added_flicker": round(float(np.median(db) - np.median(da)), 3),
                             "shift_dE": round(float(np.linalg.norm(np.mean(mb, 0) - np.mean(ma, 0))), 2)}
    if prot: rep["protected_dE"] = round(float(np.mean(prot)), 2)
    od = pathlib.Path(a.o or (str(pathlib.Path(a.out).with_suffix("")) + "_qa")); od.mkdir(parents=True, exist_ok=True)
    pick = np.linspace(0, n - 1, 6).astype(int)
    th = lambda im: Image.fromarray(im).resize((424, int(424 * shape[0] / shape[1])))
    tw, thh = 424, int(424 * shape[0] / shape[1])
    sheet = Image.new("RGB", (tw * 6, thh * 2))
    for k, i in enumerate(pick):
        sheet.paste(th(A[i]), (k * tw, 0)); sheet.paste(th(B[i]), (k * tw, thh))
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
    p = sp.add_parser("apply"); p.add_argument("take"); p.add_argument("--masks", required=True)
    p.add_argument("--look", required=True); p.add_argument("-o", required=True)
    p.add_argument("--strength", type=float, default=1.0); p.add_argument("--light", type=float, default=0.6)
    p.add_argument("--protect", default="characters"); p.add_argument("--feather", type=float, default=3.0)
    p.add_argument("--max-slope", dest="max_slope", type=float, default=2.0)
    p.add_argument("--chroma-smooth", dest="chroma_smooth", type=float, default=1.2)
    p.add_argument("--temp", type=float, default=0); p.add_argument("--tint", type=float, default=0)
    p.add_argument("--contrast", type=float, default=1); p.add_argument("--sat", type=float, default=1)
    p = sp.add_parser("qa"); p.add_argument("take"); p.add_argument("out"); p.add_argument("--masks", required=True)
    p.add_argument("-o")
    a = ap.parse_args()
    {"look-from": cmd_look_from, "look-new": cmd_look_new, "apply": cmd_apply, "qa": cmd_qa}[a.cmd](a)


if __name__ == "__main__":
    main()
