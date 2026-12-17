# colorist

A region-aware colour grader for animated footage. It changes palettes and matches colour across shots without
flicker, and it keeps the characters' colours as drawn.

It runs locally and is free. It was built for AI-generated animated takes (Kling, Seedance and similar models), where every
take comes back in a slightly different season, time of day or grade, and a plain LUT either misses the problem or
tints the characters along with everything else.

```
take.mp4 ──► segment.py ──► masks/<region>/m00000.png ...      (SAM 3, text-prompted, per frame)
                 │
look.json ◄── look-from ref.png / look-new --sky "#..,#.." ...  (a palette per region)
                 │
take.mp4 + masks + look ──► colorist.py apply ──► graded.mp4  ──► colorist.py qa ──► report + before/after sheet
```

## How it works

1. **Segment.** `segment.py` uses SAM 3 with text prompts to track six regions through the whole take: sky, trees,
   ground, water, fire and characters. It writes one mask per frame per region. `--stride 2` runs SAM on every second
   frame, which is about twice as fast; background masks barely change from one frame to the next.
2. **Look.** A look is a JSON palette per region. You can make one two ways:
   - `look-from` measures a reference frame or clip and stores 65 quantiles per Lab channel per region. Use it for
     "make it look like this".
   - `look-new` writes gradient maps by hand, darkest colour first. This is the classic colourist palette swap.
3. **Apply.**
   - The source is measured once per shot, and one fixed curve is built per region and channel. The same curve runs
     on every frame, so it can't flicker.
   - Every curve is slope-limited, so it can't band.
   - Masks are feathered (about 3 px) and averaged over ±2 frames. Regions are layered by priority (characters > fire >
     water > sky > trees > ground > rest), so each pixel's weights add up to 1.
   - Protected regions (characters by default) get only the global grade. Their mask is grown first, so no colour
     bleeds onto their edges.
   - Global controls: `--temp`, `--tint`, `--contrast`, `--sat`. `--light 0..1` sets how much of the look's lightness
     is taken; the default 0.6 keeps the drawing's own shading.
   - `--chroma-smooth` softens colour noise only, never the line work.
4. **QA.** For each region it reports flicker before and after, the colour shift (ΔE), and how far protected colours
   drifted. It also writes a before/after sheet. It fails when the grade adds more than 1.0 ΔE of flicker, or when
   protected colours drift by more than 6 ΔE.

## Install

```
pip install -r requirements.txt          # grading: numpy, scipy, scikit-image, pillow
pip install torch --index-url https://download.pytorch.org/whl/cu128   # segmentation: a CUDA build of torch
pip install "transformers>=5.0"
```

- ffmpeg must be on your PATH.
- SAM 3 (`facebook/sam3` on Hugging Face) is a gated model. Request access, then `huggingface-cli login` or set `HF_TOKEN`.
- Segmentation needs a GPU; peak memory is about 5 GB at 848x480. Grading runs on the CPU.

## Use

```
python segment.py take.mp4 masks/ --stride 2                  # all six regions
python segment.py take.mp4 masks/ --only ground               # re-run one region
python segment.py take.mp4 masks/ --regions my_regions.json   # your own prompts: {"sky": "sky", "snow": "snow"}

python colorist.py look-from ref.mp4 --masks ref_masks/ -o look.json --name hero-look
python colorist.py look-new -o look.json --name dusk \
    --sky "#1e2347,#4b4a7e,#b77a86,#eaa877" --trees "#0e1f17,#22402a,#557343" \
    --ground "#1d2c19,#3c5a2b,#7a9049,#c4bd7c" --water "#1a2340,#3e4f7a,#a7a9c6,#e0b09c"

python colorist.py apply take.mp4 --masks masks/ --look look.json -o graded.mp4 [--light 0.6] [--protect characters,fire]
python colorist.py qa take.mp4 graded.mp4 --masks masks/
```

To match a whole sequence, measure one look from the hero take and apply it to every take. Audio is copied through
untouched. Sample looks are in `looks/`.

## Measured (RTX 3060 12 GB, 848x480)

- SAM 3 takes about 25-35 s per region on a 5 s take at stride 2. Characters are slower, 65-110 s. A 30 s take with
  six regions takes about 10-15 minutes.
- Apply runs at about 5 frames per second, so a 30 s take takes about 2.5 minutes.
- In the first test (a green take regraded to golden autumn, plus a hand-written winter look), QA passed. Added
  flicker stayed under 0.35 ΔE in every region, and protected characters moved about 3.2 ΔE.

## Limits and gotchas

- **It changes colour and light, never shapes.** Broad-leaf trees stay broad-leaf. If the drawing is wrong, regenerate
  the shot.
- **Prompts matter.** "grass and ground" found nothing; "ground" worked. Anything left unmasked falls into `rest`.
- **Let segmentation finish before applying.** If the character masks are missing, the characters get graded like the
  background and come out tinted. `apply` warns when that happens.
- **Narrow-range skies.** A sky with very little spread in lightness gets a flatter gradient because of the slope limit.
  Raise `--max-slope` (for example to 3) for more spread, at a higher risk of banding.
- **Fire and glows** take the look too unless you protect them: `--protect characters,fire`.

## Claude Code agent

`agent/colorist.md` is a Claude Code subagent that runs this method from start to finish: segment, build the look,
apply, QA, then a side-by-side. To use it, copy it to `~/.claude/agents/` and point the paths at your install.

## Licences of the parts

- SAM 3 weights: Meta's SAM License.
- transformers: Apache-2.0.
- scikit-image, numpy, scipy and pillow: BSD-style licences.
