# Reviewing a grade: the colourist's close-up pass

QA numbers say whether a grade flickers and whether protected colours drifted. They don't catch what a picky viewer
sees: a glow around a character, a cyan outline, a purple sky blob in a yellow tree. This is the pass that does, and it
is how every fix in this repo was found. Do it on every grade before anyone else sees it.

## The loop

1. **Grade**, then run both checks:
   ```
   python colorist.py qa     take.mp4 graded.mp4 --masks masks/     # flicker, protected-colour drift, before/after sheet
   python review.py          take.mp4 graded.mp4 --masks masks/     # edges + seams: halos, fringes, wrong-colour patches
   ```
2. **Look at the whole frame first** (`graded_qa/before_after.jpg`, or a 2x2 of looks). Ask: does anything read as
   pasted on, like a cloud, a glow or a patch that doesn't belong to the new season or time of day? Anything that
   keeps the *old* colour in a place where the new look should be?
3. **Then zoom** (`graded_review/edges.jpg`: the worst edge spots across the take, 3x, original above, graded below).
   Name each problem with the table below, then fix its cause, not the symptom.
4. **Re-grade and compare.** `review.py`'s `edge_score` (the mean of the worst 10% of edge cells, in ΔE) should go down,
   QA should still pass, and the zoomed sheet should look clean. If a fix creates a new artefact (a halo fixed into a
   fringe), back it off.
5. **Write down what you learned** (a new row below, or a new default) so the next take doesn't repeat it.

## What you'll see, and what causes it

| You see | Name | Cause | Fix |
|---|---|---|---|
| A glow of the old colour hugging a character (orange around a rabbit in a snow scene) | **halo** | The protected area is a little bigger than the figure (grown mask, soft or motion-blurred edges), and keeps the old background inside it | `--decontaminate` (on by default) swaps only the background's share of those edge pixels; lower `--grow` / `--feather` |
| A thin cyan/blue (or other complementary) outline | **fringe** | A correction pushed past neutral: the figure's own edge was treated as background, or haze carry was too strong | Lower `--decontaminate` (0.6) or `--haze-carry`; check the character mask isn't too tight |
| Characters inside dust or fog keep the old tint | **haze tint** | They were drawn tinted by the haze; protection keeps the tint | `--haze dust` (default) carries the haze's change onto them, capped at neutral |
| A dust or smoke cloud keeps its old colour | **protected haze** | SAM called the cloud "flames", and fire is protected | `dust` is segmented and subtracted from `fire` automatically; the look needs a `dust` palette |
| Patches of one region's colour inside another (purple sky blobs in yellow trees) | **region bleed** | Two region masks overlap or are blotchy along their border, so each gets the other's palette | Re-run the weaker region with a simpler prompt (`--only trees`); give neighbouring regions palettes closer in value; raise `--feather` |
| A whole field stays the old colour or goes pale | **unclaimed area** | No region claims it, so it falls into `rest` | Find a prompt that claims it: test 3-4 words on a 3 s clip (`segment.py clip.mp4 m --regions p.json`), e.g. "meadow" for fields |
| Tents, wood, smoke or banks go flat grey | **grey rest** | Unclaimed pixels use `rest`, and the palette is neutral | Warm `rest` palette, or segment the object as its own region |
| Fast-moving figures pick up background colour | **lost figure** | SAM drops heavily smeared figures for a frame or two | Broader character prompt; look at the frames QA picked |
| The campfire or a light flickers | **protected flicker** | A correction varies frame to frame on a protected region | Corrections that vary should touch characters only (fixed in `apply`) |

## Seams: the check for wrong-colour patches

`review.py` also looks for **colour edges the grade created where the original has none**: the outline of a patch
that got the wrong palette (half a fire-lit area grey and half orange, a pink blob in the sky). It writes `seams.jpg`
(the worst spots, zoomed) and `seam_px_pct` (the share of pixels on such seams). On the first full battle grade, made
from masks every third frame, the share was 2.7%, and the sheet showed exactly the patches a viewer complained about.
Any visible seam is a fail. Fix the masks (stride 1, a better prompt) rather than the palette.

## How reliable the automatic checks are

- QA measures protected drift on character interiors only, away from haze and edges, and allows for the global grade
  you asked for (`--temp` etc. are read from `graded.mp4.settings.json`, written by `apply`).
- `review.py`'s `edge_score` is a **comparison number**. It was calibrated on one test shot: halos left in scored 22.9,
  and the same shot with decontamination scored 15.5, so the default limit is 18. In scenes where characters and the
  background share colours (an orange hound on orange ground), some figure pixels pass as background and inflate it.
  On skylines it also picks up region bleed, which is a real defect but not a halo. **Always open `edges.jpg`.**
