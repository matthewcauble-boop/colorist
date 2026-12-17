"""shots: find the hard cuts in a video so every shot is segmented and graded on its own.

  python shots.py cut.mp4 [-o shots.json] [--threshold 0.45] [--min-len 6]

Streams a 160 px wide copy through ffmpeg (so it works on any length or resolution) and compares each frame's
colour histogram with the previous one. A cut is a frame whose difference is above --threshold AND several times
the recent typical difference (so fast action and camera moves inside a shot don't count).
Output: {"frames": N, "shots": [[start, end), ...]} with end exclusive.
"""
import json, subprocess, argparse
import numpy as np


def probe(src):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate", "-of", "json", src],
                         capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    return int(s["width"]), int(s["height"]), float(num) / float(den)


def frames(src, width=None, height=None):
    """Yield RGB uint8 frames, optionally scaled. Streams: only one frame in memory at a time."""
    W, H, _ = probe(src)
    if width and not height: height = max(2, int(round(H * width / W / 2)) * 2)
    w, h = (width, height) if width else (W, H)
    vf = ["-vf", f"scale={w}:{h}:flags=area"] if width else []
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", src, *vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         stdout=subprocess.PIPE, bufsize=w * h * 3 * 4)
    n = w * h * 3
    try:
        while True:
            b = p.stdout.read(n)
            if len(b) < n: break
            yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    finally:  # stop ffmpeg first if we left early, so it doesn't complain about a broken pipe
        if p.poll() is None:
            try: p.kill()
            except OSError: pass
        p.stdout.close(); p.wait()


def _hist(f):
    q = (f // 32).astype(np.int32)  # 8 levels per channel -> 512 bins
    h = np.bincount((q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]).ravel(), minlength=512).astype(np.float32)
    return h / h.sum()


def detect(src, threshold=0.45, min_len=6, ratio=4.0):
    d, prev = [0.0], None
    for f in frames(src, width=160):
        h = _hist(f)
        if prev is not None: d.append(0.5 * float(np.abs(h - prev).sum()))  # 0 = same, 1 = nothing shared
        prev = h
    d = np.array(d); n = len(d)
    cuts = [0]
    for i in range(1, n):
        local = np.median(d[max(1, i - 12):i]) if i > 1 else 0.0
        if d[i] > threshold and d[i] > ratio * max(local, 0.02) and i - cuts[-1] >= min_len:
            cuts.append(i)
    bounds = cuts + [n]
    return {"frames": n, "shots": [[bounds[k], bounds[k + 1]] for k in range(len(cuts))]}


def load_or_detect(src, maskdir=None, mode="auto"):
    """mode: 'auto' (masks/shots.json if present, else detect), 'none' (one shot), or a path to a shots.json."""
    import pathlib
    if mode == "none": return None
    if mode not in ("auto", None): return json.load(open(mode))["shots"]
    if maskdir and (pathlib.Path(maskdir) / "shots.json").exists():
        return json.load(open(pathlib.Path(maskdir) / "shots.json"))["shots"]
    return detect(src)["shots"]


def shot_index(shots, n):
    """frame -> shot number, for n frames."""
    idx = np.zeros(n, int)
    if shots:
        for k, (s, e) in enumerate(shots): idx[s:min(e, n)] = k
        last = shots[-1][1]
        if last < n: idx[last:] = len(shots) - 1
    return idx


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("-o")
    ap.add_argument("--threshold", type=float, default=0.45); ap.add_argument("--min-len", type=int, default=6)
    a = ap.parse_args()
    r = detect(a.src, a.threshold, a.min_len)
    print(f"{r['frames']} frames, {len(r['shots'])} shots:", r["shots"])
    if a.o: json.dump(r, open(a.o, "w"), indent=1)
