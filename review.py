"""review: the close-up "editor's eye" pass on a graded take. It finds edge halos and fringes automatically and shows
you the worst spots zoomed in, original next to graded.

  python review.py take.mp4 graded.mp4 --masks masks/ [-o review_dir] [--frames 8] [--top 6]

What it measures, around every protected character (the problems a whole-frame QA number misses):
- **halo** (old colour left around a figure): the ring just outside the figure didn't take the colour change its
  surroundings took. The original background shows through as a glow, e.g. orange sunset around a rabbit in a snow look.
- **fringe** (new colour pushed too far): the ring took MORE change than its surroundings, e.g. a cyan outline.
Only ring pixels that look like the background in the original are scored, so the figure's own outline doesn't count.

For each sampled frame it scores a grid of cells. The worst cells across the take are cut out at 3x, original over
graded, into review_dir/edges.jpg with a label (halo/fringe, dE, frame). review.json holds the numbers.
edge_score = mean edge mismatch of the worst 10% of cells. Lower is better; use it to compare versions of a grade.
Default --limit 18 is calibrated on ONE test shot (orange halos: 22.9; fixed with decontamination: 15.5), so treat
pass/fail as a hint and LOOK at edges.jpg either way. Busy scenes where characters and background share colours
(an orange hound on orange ground) score some figure pixels as background, which inflates the number.

Typical fixes (see README, "Limits, gotchas and how to fix them"):
  halo   -> keep --decontaminate on (default), lower --grow / --feather, or re-segment characters with a tighter prompt
  fringe -> lower --decontaminate (e.g. 0.6) or --haze-carry, raise the background similarity gate, check the region masks
"""
import sys, json, pathlib, argparse
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import shots as shotlib
from colorist import lab, load_mask, _resize, cv2, probe, mask_regions


def ring(m, r_in, r_out):
    k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_in + 1, 2 * r_in + 1))
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_out + 1, 2 * r_out + 1))
    a = cv2.dilate(m, k1); b = cv2.dilate(m, k2)
    return a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("take"); ap.add_argument("graded"); ap.add_argument("--masks", required=True)
    ap.add_argument("-o"); ap.add_argument("--frames", type=int, default=8); ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--region", default="characters"); ap.add_argument("--limit", type=float, default=18.0)
    ap.add_argument("--no-seams", dest="seams", action="store_false", help="skip the seam / wrong-colour-patch check")
    a = ap.parse_args()
    if cv2 is None: sys.exit("review.py needs opencv-python-headless")
    W, H, _ = probe(a.take)
    n = min(sum(1 for _ in shotlib.frames(a.take, width=64)), sum(1 for _ in shotlib.frames(a.graded, width=64)))
    pick = set(np.linspace(0, n - 1, min(a.frames, n)).astype(int).tolist())
    px = max(2, round(W / 480))                    # ring widths scale with resolution (2 px at 848, 4 px at 1920)
    cell = max(48, W // 20)
    bg_regions = [r for r in mask_regions(a.masks) if r not in (a.region, "fire")]
    cells, per_frame = [], []
    keep = {}
    for i, (fo, fg) in enumerate(zip(shotlib.frames(a.take), shotlib.frames(a.graded))):
        if i not in pick: continue
        m = (load_mask(a.masks, a.region, i, (H, W)) > 0.5).astype(np.uint8)
        if m.sum() < 100: continue
        lo, lg = lab(fo), lab(fg)
        near, far = ring(m, 3 * px, 9 * px)
        # background = pixels a background region (ground, sky, trees, water, dust...) actually claims. Character parts
        # the character mask missed are claimed by none of them, so they are never mistaken for background.
        bgm = np.zeros((H, W), np.uint8)
        for r in bg_regions: bgm |= (load_mask(a.masks, r, i, (H, W)) > 0.5).astype(np.uint8)
        bgm_near = cv2.dilate(bgm, np.ones((2 * px + 1, 2 * px + 1), np.uint8))
        rng = (near > 0) & (m == 0) & (bgm_near > 0)  # just outside the figure (where halos live)
        out = (far > 0) & (near == 0) & (bgm > 0)     # the real background beyond it
        if out.sum() < 100 or rng.sum() < 50: continue
        # compare each ring pixel with the SAME background region nearby (sky edge vs sky, tree edge vs trees), so a
        # figure in front of a skyline isn't flagged just because sky and trees changed differently
        sig = 6 * px
        mis = np.zeros((H, W), np.float32); along = np.ones((H, W), np.float32); looks_bg = np.zeros((H, W), bool)
        for r in bg_regions:
            rm = (load_mask(a.masks, r, i, (H, W)) > 0.5)
            o_r = out & rm
            if o_r.sum() < 50: continue
            w = o_r.astype(np.float32); den = cv2.GaussianBlur(w, (0, 0), sig) + 1e-4
            bo = np.stack([cv2.GaussianBlur(lo[..., c] * w, (0, 0), sig) / den for c in range(3)], -1)
            bg = np.stack([cv2.GaussianBlur(lg[..., c] * w, (0, 0), sig) / den for c in range(3)], -1)
            near_r = cv2.dilate(rm.astype(np.uint8), np.ones((2 * px + 1, 2 * px + 1), np.uint8)) > 0
            sel = rng & near_r & (den > 0.05) & (np.linalg.norm(lo[..., 1:] - bo[..., 1:], axis=-1) < 14)
            if sel.sum() < 10: continue
            d_ring = lg - lo; d_bg = bg - bo; diff = d_ring - d_bg
            m_r = np.sqrt(0.25 * diff[..., 0] ** 2 + diff[..., 1] ** 2 + diff[..., 2] ** 2)
            a_r = (d_ring[..., 1:] * d_bg[..., 1:]).sum(-1) / (np.linalg.norm(d_bg[..., 1:], axis=-1) ** 2 + 1e-3)
            upd = sel & (~looks_bg | (m_r < mis))           # a pixel near two regions: keep the better match
            mis[upd] = m_r[upd]; along[upd] = a_r[upd]; looks_bg |= sel
        if looks_bg.sum() < 30: continue
        frame_scores = []
        for y in range(0, H - cell + 1, cell // 2):
            for x in range(0, W - cell + 1, cell // 2):
                sel = looks_bg[y:y + cell, x:x + cell]
                if sel.sum() < 20: continue
                v = float(np.percentile(mis[y:y + cell, x:x + cell][sel], 75))
                kind = "halo" if float(np.median(along[y:y + cell, x:x + cell][sel])) < 1.0 else "fringe"
                cells.append((v, i, x, y, kind)); frame_scores.append(v)
        per_frame.append({"frame": i, "edge_dE_p90": round(float(np.percentile(mis[looks_bg], 90)), 2)})
        keep[i] = (fo.copy(), fg.copy())
    # ---- seams: colour edges the GRADE created where the original has none (wrong-colour patches, mask seams) ----
    seam_cells, seam_frames = [], []
    if a.seams:
        for i, (fo, fg) in enumerate(zip(shotlib.frames(a.take), shotlib.frames(a.graded))):
            if i not in pick: continue
            lo, lg = lab(fo), lab(fg)
            def grad(L):
                g = 0
                for c, wgt in ((0, 0.5), (1, 1.0), (2, 1.0)):
                    gx = cv2.Sobel(L[..., c], cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(L[..., c], cv2.CV_32F, 0, 1, ksize=3)
                    g = g + wgt * np.sqrt(gx * gx + gy * gy)
                return cv2.GaussianBlur(g, (0, 0), px)
            gi, go = grad(lo), grad(lg)
            # the grade is allowed to scale contrast a little; a seam is an edge in the output well beyond the input's
            seam = np.clip(go - 1.6 * gi - 6.0, 0, None)
            seam_frames.append({"frame": i, "seam_px_pct": round(float((seam > 10).mean() * 100), 3)})
            for y in range(0, H - cell + 1, cell // 2):
                for x in range(0, W - cell + 1, cell // 2):
                    v = float(np.percentile(seam[y:y + cell, x:x + cell], 97))
                    if v > 0: seam_cells.append((v, i, x, y, "seam"))
            keep.setdefault(i, (fo.copy(), fg.copy()))
        seam_cells.sort(reverse=True)
    od = pathlib.Path(a.o or (str(pathlib.Path(a.graded).with_suffix("")) + "_review")); od.mkdir(parents=True, exist_ok=True)
    cells.sort(reverse=True)
    chosen = []
    for c in cells:                                   # top cells, not overlapping each other
        if all(c[1] != d[1] or abs(c[2] - d[2]) >= cell or abs(c[3] - d[3]) >= cell for d in chosen): chosen.append(c)
        if len(chosen) >= a.top: break
    z = 3; tw = cell * z
    sheet = Image.new("RGB", (tw * max(1, len(chosen)), tw * 2 + 22), (20, 20, 20))
    dr = ImageDraw.Draw(sheet)
    for k, (v, i, x, y, kind) in enumerate(chosen):
        fo, fg = keep[i]
        for row, f in enumerate((fo, fg)):
            crop = Image.fromarray(f[y:y + cell, x:x + cell]).resize((tw, tw), Image.NEAREST)
            sheet.paste(crop, (k * tw, 22 + row * tw))
        dr.text((k * tw + 4, 4), f"{kind} dE {v:.1f}  f{i} ({x},{y})", fill=(255, 90, 90) if v > a.limit else (200, 200, 200))
    sheet.save(od / "edges.jpg", quality=92)
    schosen = []
    for c in seam_cells:
        if all(c[1] != d[1] or abs(c[2] - d[2]) >= cell or abs(c[3] - d[3]) >= cell for d in schosen): schosen.append(c)
        if len(schosen) >= a.top: break
    if schosen:
        sh2 = Image.new("RGB", (tw * len(schosen), tw * 2 + 22), (20, 20, 20)); d2 = ImageDraw.Draw(sh2)
        for k, (v, i, x, y, kind) in enumerate(schosen):
            fo, fg = keep[i]
            for row, f in enumerate((fo, fg)):
                sh2.paste(Image.fromarray(f[y:y + cell, x:x + cell]).resize((tw, tw), Image.NEAREST), (k * tw, 22 + row * tw))
            d2.text((k * tw + 4, 4), f"seam {v:.0f}  f{i} ({x},{y})", fill=(255, 90, 90))
        sh2.save(od / "seams.jpg", quality=92)
    worst = chosen[0][0] if chosen else 0.0
    vals = sorted((c[0] for c in cells), reverse=True)
    edge_score = float(np.mean(vals[:max(1, len(vals) // 10)])) if vals else 0.0   # mean of the worst 10% of edge cells
    rep = {"frames_checked": len(per_frame), "edge_score": round(edge_score, 2), "worst_edge_dE": round(worst, 2), "limit": a.limit,
           "worst": [{"kind": c[4], "dE": round(c[0], 2), "frame": c[1], "x": c[2], "y": c[3]} for c in chosen],
           "per_frame": per_frame,
           "seam_px_pct": round(float(np.mean([f["seam_px_pct"] for f in seam_frames])), 3) if seam_frames else None,
           "seam_frames": seam_frames,
           "worst_seams": [{"score": round(c[0], 1), "frame": c[1], "x": c[2], "y": c[3]} for c in schosen],
           "pass": edge_score <= a.limit}
    json.dump(rep, open(od / "review.json", "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("frames_checked", "edge_score", "worst_edge_dE", "seam_px_pct", "pass")}, indent=1))
    if schosen: print("look at", od / "seams.jpg", "(colour edges the grade created: wrong-colour patches, mask seams)")
    print("look at", od / "edges.jpg")


if __name__ == "__main__":
    main()
