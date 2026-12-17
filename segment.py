"""colorist segment: SAM 3 text-prompted region masks for a whole video (local GPU, free).

  python segment.py video.mp4 masks_dir [--regions regions.json] [--stride 2] [--max-side 640]
                    [--chunk 60] [--shots auto|none|shots.json] [--only sky,ground]

regions.json = {"sky": "sky", "trees": "trees and forest", ...}; default = DEFAULT_REGIONS below.
For live action, protect people with e.g. {"characters": "person"}.

Writes masks_dir/<region>/m00000.png (one mask per source frame), masks_dir/shots.json and masks_dir/segment.json.

Works on any length and resolution:
- SAM runs on a copy scaled so its long side is --max-side (default 640). Masks are saved at that size and
  colorist.py scales them back up (smoothly) to the full frame.
- Frames are streamed from ffmpeg and processed in chunks of --chunk SAM frames (default 60), so memory stays flat however long
  the video is. Each chunk re-finds the regions from the text prompts.
- Hard cuts are detected first (shots.py); SAM tracking never runs across a cut.
- --stride N runs SAM on every Nth frame and copies each mask to the frames in between (about N times faster;
  fine for backgrounds, which barely move between neighbouring frames).
"""
import sys, time, json, pathlib, argparse
import numpy as np, torch
from PIL import Image
from transformers import Sam3VideoModel, Sam3VideoProcessor
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import shots as shotlib

DEFAULT_REGIONS = {
    "sky": "sky",
    "trees": "trees and forest",
    "grass": "meadow",      # tall grass / fields: SAM does not count them as "ground"
    "ground": "ground",
    "water": "river water",
    "fire": "campfire flames",
    "dust": "dust cloud and smoke",
    "characters": "cartoon animal character",
}

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("out")
ap.add_argument("--regions"); ap.add_argument("--stride", type=int, default=2)
ap.add_argument("--only", help="comma list of region names to (re)run")
ap.add_argument("--max-side", dest="max_side", type=int, default=640)
ap.add_argument("--chunk", type=int, default=60, help="SAM frames per tracking session (memory bound)")
ap.add_argument("--shots", default="auto", help="auto | none | path to shots.json")
a = ap.parse_args()
regions = json.load(open(a.regions)) if a.regions else DEFAULT_REGIONS
if a.only: regions = {k: v for k, v in regions.items() if k in a.only.split(",")}
out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)

W0, H0, fps = shotlib.probe(a.src)
sc = min(1.0, a.max_side / max(W0, H0))
W, H = (max(2, int(round(W0 * sc / 2)) * 2), max(2, int(round(H0 * sc / 2)) * 2)) if sc < 1 else (W0, H0)

if a.shots == "auto":
    sh = shotlib.detect(a.src)
elif a.shots == "none":
    n0 = sum(1 for _ in shotlib.frames(a.src, width=64)); sh = {"frames": n0, "shots": [[0, n0]]}
else:
    sh = json.load(open(a.shots))
json.dump(sh, open(out / "shots.json", "w"), indent=1)
n = sh["frames"]
print(f"{n} frames {W0}x{H0} -> SAM at {W}x{H}, {len(sh['shots'])} shot(s), stride {a.stride}, chunk {a.chunk}", flush=True)

# chunks: lists of source frame indices SAM looks at, never crossing a shot boundary
chunks = []
for s, e in sh["shots"]:
    idx = list(range(s, e, a.stride))
    for k in range(0, len(idx), a.chunk):
        chunks.append((idx[k:k + a.chunk], e))

t0 = time.time()
model = Sam3VideoModel.from_pretrained("facebook/sam3").to("cuda", dtype=torch.bfloat16).eval()
proc = Sam3VideoProcessor.from_pretrained("facebook/sam3")
info = {"src": a.src, "frames": n, "size": [W0, H0], "sam_size": [W, H], "stride": a.stride, "chunk": a.chunk,
        "shots": len(sh["shots"]), "load_s": round(time.time() - t0, 1), "regions": {}}
stats = {r: {"s": 0.0, "cover": [], "empty": 0} for r in regions}
for r in regions: (out / r).mkdir(exist_ok=True)

stream = shotlib.frames(a.src, width=W if sc < 1 else None, height=H if sc < 1 else None)
pos, cur = 0, None
for ci, (idx, shot_end) in enumerate(chunks):
    want = set(idx); frames = []
    while len(frames) < len(idx):          # advance the stream to collect this chunk's frames
        f = next(stream)
        if pos in want: frames.append(np.array(f))
        pos += 1
    for name, prompt in regions.items():
        t1 = time.time()
        sess = proc.init_video_session(video=frames, inference_device="cuda", processing_device="cpu",
                                       video_storage_device="cpu", dtype=torch.bfloat16)
        sess = proc.add_text_prompt(inference_session=sess, text=prompt)
        got = {}
        with torch.inference_mode():
            for o in model.propagate_in_video_iterator(inference_session=sess):
                m = proc.postprocess_outputs(sess, o)["masks"]
                got[o.frame_idx] = m.any(0).cpu().numpy() if len(m) else np.zeros((H, W), bool)
        d = out / name
        for j, src_i in enumerate(idx):
            mask = got.get(j, np.zeros((H, W), bool))
            c = float(mask.mean()); stats[name]["cover"].append(c); stats[name]["empty"] += int(c == 0)
            im = Image.fromarray((mask * 255).astype(np.uint8))
            for k in range(src_i, min(src_i + a.stride, shot_end)):
                im.save(d / f"m{k:05d}.png")
        stats[name]["s"] += time.time() - t1
        del sess; torch.cuda.empty_cache()
    print(f"chunk {ci + 1}/{len(chunks)} done (frames {idx[0]}-{idx[-1]}), {time.time() - t0:.0f} s", flush=True)
stream.close()

for r, s in stats.items():
    info["regions"][r] = {"prompt": regions[r], "s": round(s["s"], 1),
                          "mean_cover": round(float(np.mean(s["cover"])) if s["cover"] else 0.0, 4),
                          "empty_frames": s["empty"]}
    print(r, info["regions"][r], flush=True)
# SAM often calls a big orange dust cloud "flames" too. Where dust and fire overlap, it is dust (fire stays protected,
# dust takes the look), so subtract the dust mask from the fire mask.
if (out / "fire").is_dir() and (out / "dust").is_dir() and ("fire" in regions or "dust" in regions):
    for ff in sorted((out / "fire").glob("m*.png")):
        df = out / "dust" / ff.name
        if not df.exists(): continue
        f_ = np.array(Image.open(ff).convert("L")); d_ = np.array(Image.open(df).convert("L"))
        if (f_ > 127).any() and ((f_ > 127) & (d_ > 127)).any():
            Image.fromarray(np.where(d_ > 127, 0, f_).astype(np.uint8)).save(ff)
    print("fire: removed pixels that are also dust", flush=True)
info["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
info["total_s"] = round(time.time() - t0, 1)
json.dump(info, open(out / "segment.json", "w"), indent=1)
print("done", info["total_s"], "s")
