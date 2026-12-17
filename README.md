# colorist

A region-aware colour grader for animated footage. It changes palettes and matches colour across shots without
flicker, and it keeps the characters' colours as drawn.

It works on any video, whether cartoon or live action, at any length or resolution, and it runs locally for free. It was built for AI-generated animated takes (Kling, Seedance and similar models), where every
take comes back in a slightly different season, time of day or grade, and a plain LUT either misses the problem or
tints the characters along with everything else.

```
take.mp4 ──► segment.py ──► masks/<region>/m00000.png ...      (SAM 3, text-prompted, per frame)
                 │
look.json ◄── look-from ref.png / look-new --sky "#..,#.." ...  (a palette per region)
                 │
take.mp4 + masks + look ──► colorist.py apply ──► graded.mp4  ──► colorist.py qa ──► report + before/after sheet
                                                                └► review.py   ──► edge halos/fringes, zoomed sheet
```

## How it works

0. **Shots.** `shots.py` finds the hard cuts by comparing colour histograms on a 160 px copy, which takes about a second per
   minute of video. Segmentation and grading then treat each shot on its own: SAM tracking never runs across a cut,
   and the masks are never averaged across one. Every shot is measured separately and mapped to the same look, so a
   cut that jumps from a bright exterior to a dark interior still lands on one consistent grade.
1. **Segment.** `segment.py` uses SAM 3 with text prompts to track six regions through the whole take: sky, trees,
   ground, water, fire, dust and characters. Dust is subtracted from fire, because SAM often calls an orange dust cloud
   "flames": the campfire stays protected while the dust takes the look. Any extra region you prompt for (for example
   "snow" or "building") is graded too: `look-new --region snow=#hex,...`. It writes one mask per frame per region. `--stride 2` runs SAM on every second
   frame, which is about twice as fast; background masks barely change from one frame to the next.
   - **Any resolution:** SAM runs on a copy whose long side is 640 px (`--max-side`). Masks are stored at that size and
     scaled back up smoothly when grading, so a 4K file costs about the same GPU time as a 720p one.
   - **Any length:** frames are streamed from ffmpeg and tracked in chunks of 60 SAM frames (`--chunk`; crowded scenes with many characters can run out of a 12 GB GPU at 240), so memory
     stays flat. Each chunk finds its regions again from the text prompts.
   - **Live action:** pass your own prompts, for example `{"characters": "person", "sky": "sky", "trees": "trees"}`.
2. **Look.** A look is a JSON palette per region. You can make one two ways:
   - `look-from` measures a reference frame or clip and stores 65 quantiles per Lab channel per region. Use it for
     "make it look like this".
   - `look-new` writes gradient maps by hand, darkest colour first. This is the classic colourist palette swap.
3. **Apply.**
   - The source is measured in windows of about 4 s inside each shot (`--window`), and one curve per region and channel
     is built for each window. Every frame blends the curves of its two nearest windows, so a long take that wanders
     (camp, dust storm, river) gets curves that fit each moment, while nothing pumps frame to frame. `--window 0`
     measures once per shot. On the 3-shot test, 1 s windows added less flicker than one curve per shot (0.26 vs 0.39 ΔE).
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
pip install -r requirements.txt          # grading: numpy, scipy, scikit-image, pillow, opencv (opencv is optional but ~3x faster)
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
python segment.py film.mp4 masks/ --shots none                # one continuous shot: don't split at whip-pans or flashes
python shots.py film.mp4 -o shots.json                        # just list the cuts (edit the file, then pass --shots shots.json)

python colorist.py look-from ref.mp4 --masks ref_masks/ -o look.json --name hero-look
python colorist.py look-new -o look.json --name dusk \
    --sky "#1e2347,#4b4a7e,#b77a86,#eaa877" --trees "#0e1f17,#22402a,#557343" \
    --ground "#1d2c19,#3c5a2b,#7a9049,#c4bd7c" --water "#1a2340,#3e4f7a,#a7a9c6,#e0b09c"

python colorist.py apply take.mp4 --masks masks/ --look look.json -o graded.mp4 [--light 0.6] [--protect characters,fire]
python colorist.py qa take.mp4 graded.mp4 --masks masks/
```

Grading and QA stream the video one frame at a time, so a feature-length file never has to fit in RAM.
To match a whole sequence, measure one look from the hero take and apply it to every take. Audio is copied through
untouched. Sample looks are in `looks/`.

## Measured (RTX 3060 12 GB)

- **Cut detection:** about 1 s per minute of video.
- **Segmentation (SAM 3 at 640 px, stride 2):**
  - About 25-35 s per region per 5 s of video. Characters are slower, 65-110 s.
  - A 30 s take with six regions takes about 10-15 minutes.
  - Source resolution barely matters: SAM always sees the 640 px copy. Peak GPU memory is about 5 GB.
- **Grading:**
  - About 10 frames per second at 480p and about 2 at 1080p, on the CPU with OpenCV.
  - A 3-shot 1080p test clip (264 frames) graded in 2.2 minutes.
  - Memory stays flat at any length, because frames are streamed.
- **Quality:**
  - On the 3-shot 1080p test, QA passed with at most 0.39 ΔE of added flicker in any region, and the protected
    characters moved 4.2 ΔE.
  - In the first test (a green take regraded to golden autumn, plus a hand-written winter look), QA passed with
    under 0.35 ΔE of added flicker and the characters moving about 3.2 ΔE.

## Review every grade (the close-up pass)

`python review.py take.mp4 graded.mp4 --masks masks/` zooms into the edges of every protected character and finds
halos (old colour left around a figure), fringes (a correction pushed too far) and region bleed (one region's colour
inside another). It writes `edges.jpg` and an `edge_score`. **[REVIEW.md](REVIEW.md)** is the full loop: what to look
for, what causes each artefact, and the fix. Every fix in this repo came out of that loop.

## Recipe that works (tested on one shot, graded dusk green, fall and snow)

```
python segment.py shot.mp4 masks/                       # sky, trees, ground, water, fire, dust, characters
python colorist.py apply shot.mp4 --masks masks/ --look looks/snow.json -o snow.mp4 \
    --protect characters,fire --feather 1.5 --grow 2 --light 0.85 --temp -5
python colorist.py qa shot.mp4 snow.mp4 --masks masks/
python review.py shot.mp4 snow.mp4 --masks masks/
```
- `looks/dusk-green.json`, `looks/fall.json` and `looks/snow.json` cover every region, including `dust` and `rest`.
  When you write your own look, give **every** region a palette, `rest` included (see below).
- Cool looks (dusk, snow) read better with a small negative `--temp` (-3 to -5). Protected characters only receive this
  global grade, so it is what moves them into the new light.

## Limits, gotchas and how to fix them

| What you see | Why | Fix |
|---|---|---|
| Tents, barrels, docks, smoke or riverbanks go grey or flat | Everything no region claims falls into `rest`, and a neutral `rest` palette greys it out | Give `rest` warm material tones (canvas, wood), e.g. `#2a2420,#7a6a55,#d9c9a8`, or prompt for the object as its own region |
| A dust or smoke cloud keeps its old colour | SAM labels an orange dust cloud as "flames", and fire is protected | Already handled: `dust` is segmented and subtracted from `fire`. Make sure your look has a `dust` palette |
| Characters inside dust or fog keep the old tint (grey wolves stay orange) | They were drawn tinted by the haze, and protection keeps that tint | Already handled: `--haze dust` (default) carries the haze's colour change onto protected characters it surrounds, never pushing them past neutral. Tune with `--haze-carry` (0 off, 1 full); add `fog` or `smoke` regions to `--haze` if you segment them |
| A thin rim of the old colour around characters | The protected mask is grown so background colour never bleeds onto a figure, and that ring keeps the old colour | Lower `--grow` (default 2 x `--feather`) and `--feather`. Values of 1.5-2 px at 1080p are a good balance. Zero brings back a faint bleed onto edges |
| Characters come out grey or tinted like the background | Character masks missing: segmentation not finished, or the prompt found nothing | `apply` warns. Wait for segmentation, or re-run `--only characters` with another prompt ("animal", "person") |
| Fast-moving, motion-blurred characters pick up background colour | SAM loses heavily smeared figures for a frame or two | Check the QA sheet; re-run characters with a broader prompt or raise `--feather` |
| A cut is reported where there isn't one | A flash, a full-frame splash or something sweeping across the lens | Harmless (both sides get the same look); use `--shots none` for a one-take film |
| The season looks painted on (snow on cracked mud) | It changes colour and light, never what's drawn | Regenerate the shot if the shapes must change |
| Patches of the wrong colour, see-through characters, ghost edges in fast action | Masks made every Nth frame (`--stride`) lag moving figures and dust; one curve for a long wandering take misfits parts of it | For fast or chaotic footage segment every frame at full size: `--stride 1 --max-side <width>` (about 3x slower). Keep `--window` at a few seconds |
| A narrow-range sky comes out flat | The slope limit stops banding | Raise `--max-slope` to 3 (some banding risk) |
| A field of tall grass or wheat keeps its old colour or goes pale | SAM does not call tall grass "ground", so the field falls into `rest` | `grass` is a default region with the prompt "meadow" (tested: "tall grass field" missed the field; "meadow" caught it all). Give your look a `grass` palette |
| "grass and ground" finds nothing | SAM prompts are literal | Use short nouns: "ground", "sky", "trees and forest" |

## Claude Code agent

`agent/colorist.md` is a Claude Code subagent that runs this method from start to finish: segment, build the look,
apply, QA, then a side-by-side. To use it, copy it to `~/.claude/agents/` and point the paths at your install.

## Licence

The code is MIT-licensed (see `LICENSE`). The models and libraries it uses keep their own licences:

- SAM 3 weights: Meta's SAM License.
- transformers: Apache-2.0.
- scikit-image, numpy, scipy and pillow: BSD-style licences.
