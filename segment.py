"""colorist segment: SAM 3 text-prompted region masks for a whole take (local GPU, free).
Run with a Python that has torch (CUDA) + transformers >= 5 (SAM 3):
  python segment.py take.mp4 masks_dir [--regions regions.json] [--stride 2]
regions.json = {"sky": "sky", "trees": "trees and forest", ...}; default = DEFAULT_REGIONS below.
Writes masks_dir/<region>/m00000.png (one L mask per source frame) + masks_dir/segment.json.
--stride N runs SAM on every Nth frame and copies each mask to the frames in between (2x faster;
fine for backgrounds, which barely move between neighbouring frames)."""
import sys, time, json, pathlib, subprocess, argparse
import numpy as np, torch
from PIL import Image
from transformers import Sam3VideoModel, Sam3VideoProcessor

DEFAULT_REGIONS = {
    "sky": "sky",
    "trees": "trees and forest",
    "ground": "ground",
    "water": "river water",
    "fire": "fire and flames",
    "characters": "cartoon animal character",
}

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("out")
ap.add_argument("--regions"); ap.add_argument("--stride", type=int, default=2)
ap.add_argument("--only", help="comma list of region names to (re)run")
a = ap.parse_args()
regions = json.load(open(a.regions)) if a.regions else DEFAULT_REGIONS
if a.only: regions = {k: v for k, v in regions.items() if k in a.only.split(",")}
out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
raw = out / "_frames"; raw.mkdir(exist_ok=True)
if not any(raw.glob("f*.png")):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", a.src, str(raw / "f%05d.png")], check=True)
files = sorted(raw.glob("f*.png")); n = len(files)
idx = list(range(0, n, a.stride))
frames = [np.array(Image.open(files[i]).convert("RGB")) for i in idx]
H, W = frames[0].shape[:2]
print(f"{n} frames, SAM on {len(idx)} (stride {a.stride}), {W}x{H}", flush=True)

t0 = time.time()
model = Sam3VideoModel.from_pretrained("facebook/sam3").to("cuda", dtype=torch.bfloat16).eval()
proc = Sam3VideoProcessor.from_pretrained("facebook/sam3")
info = {"src": a.src, "frames": n, "stride": a.stride, "size": [W, H], "load_s": round(time.time() - t0, 1), "regions": {}}
for name, prompt in regions.items():
    t1 = time.time(); d = out / name; d.mkdir(exist_ok=True)
    sess = proc.init_video_session(video=frames, inference_device="cuda", processing_device="cpu",
                                   video_storage_device="cpu", dtype=torch.bfloat16)
    sess = proc.add_text_prompt(inference_session=sess, text=prompt)
    got = {}
    with torch.inference_mode():
        for o in model.propagate_in_video_iterator(inference_session=sess):
            m = proc.postprocess_outputs(sess, o)["masks"]
            got[o.frame_idx] = m.any(0).cpu().numpy() if len(m) else np.zeros((H, W), bool)
    cover = []
    for j, src_i in enumerate(idx):
        mask = got.get(j, np.zeros((H, W), bool)); cover.append(float(mask.mean()))
        im = Image.fromarray((mask * 255).astype(np.uint8))
        for k in range(src_i, min(src_i + a.stride, n)):
            im.save(d / f"m{k:05d}.png")
    info["regions"][name] = {"prompt": prompt, "s": round(time.time() - t1, 1),
                             "mean_cover": round(float(np.mean(cover)), 4),
                             "empty_frames": int(sum(c == 0 for c in cover))}
    print(name, info["regions"][name], flush=True)
    del sess; torch.cuda.empty_cache()
info["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
json.dump(info, open(out / "segment.json", "w"), indent=1)
print("done", round(time.time() - t0, 1), "s")
