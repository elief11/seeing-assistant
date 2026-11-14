# Step 4 (bonus) – Image enhancement, explained (what, how, and why this tool)

The project PDF lists as a bonus: *"Image pre-processing: improving blurry or dark images before
analysis."* Step 4 adds exactly that, between the camera and the frame selector of Step 3.

**Why it matters for a blind user:** they cannot see that the room is dark or that the photo is
soft. Without enhancement, the assistant would silently throw those frames away (Step 3 rejects
them as "blurry" or "nothing to see"), and later the OCR would fail to read text in them.

---

## Where it fits: two fixes at two different moments

```
camera frame ──► FIX LIGHTING ──► frame selector (Step 3) ──► kept? ──► SHARPEN ──► save
                 (if dark)         sharp? informative? new?             (if soft)   + save original
                                                                                     for before/after
```

| Fix | When | Why at that moment |
|---|---|---|
| **Fix lighting** (dark frames) | **Before** the selector decides | A dark photo has weak edges and low contrast, so the selector would wrongly reject it. Fixing first gives it a fair chance. |
| **Sharpen** (soft frames) | **After** the selector decided to keep the frame | Sharpening raises the sharpness score. Done before the decision, it would let shaky frames cheat the blur check. Done after, it only helps OCR read text. |

This ordering is the main design idea of Step 4, and a good thing to explain at the demo.

---

## Files

| File | Role |
|---|---|
| `server/app/enhancer.py` | The image processing: contrast stretch, gamma, CLAHE, unsharp mask |
| `server/app/recorder.py` | Calls `fix_lighting` before the selector and `sharpen` after; saves the original as `*.orig.jpg` when a frame was enhanced |
| `server/app/config.py` | `ENHANCE` (on/off), `DARK_LEVEL`, `SHARPEN_BELOW`, `SHARPEN_AMOUNT` |
| `dashboard/index.html` | "Enhancement" row in the selector panel, ✨ tags in the gallery, a **before / after** comparison |
| `tests/test_enhancer.py` | 9 new tests |

---

## Fix 1 – Dark frames: contrast stretch → denoise → gamma → CLAHE

Applied when the mean grey level is below `DARK_LEVEL = 90` (and above 10: a completely black
frame, like a covered lens, has nothing to recover).

### 1. Linear contrast stretch (global)
A dark photo uses only a narrow band of grey levels, for example 0–50 out of 0–255.
The stretch maps the darkest 1 % of pixels to 0 and the brightest 1 % to 255:

```
new = (old − low) × 255 / (high − low)        low, high = 1st and 99th percentile
```

Percentiles instead of min/max, so one bright lamp doesn't block the stretch.

### 2. Denoise with a bilateral filter (edge-preserving)
Dark photos are grainy (the camera amplifies its sensor signal). Brightening makes the grain
much stronger, and to the Laplacian, grain looks like "sharp detail". The **bilateral filter**
averages each pixel only with neighbours of a *similar colour*: flat areas (where grain lives)
are smoothed, while real edges (door / wall) stay sharp. A plain Gaussian blur would remove the
grain but also the edges.

It runs **after** the stretch on purpose: in a dark frame, a real edge is only a small brightness
difference, so the filter can't tell it from grain. Once stretched, edges are big differences
and grain is still a small one.

### 3. Gamma correction (global, only if still dark)
`new = 255 × (old / 255) ^ γ`, with γ < 1. It lifts the dark tones a lot and the bright tones a
little. γ is computed so that the average grey level moves to about 128, and kept between 0.3 and 1.
Implemented with a **look-up table** (`cv2.LUT`): the 256 possible results are computed once, then
applied to every pixel, which is very fast.

### 4. CLAHE (local)
**Contrast Limited Adaptive Histogram Equalization.** The image is cut into 8 × 8 tiles and the
contrast is improved *inside each tile*, so a dark corner gets brighter without burning a bright
window. The "contrast limit" (clip limit 2.0) stops it from amplifying noise too much.
It is applied to the **L** (lightness) channel of the **LAB** colour space, so colours don't change.

### What we learned while building it
The first version used only gamma + CLAHE. Tests showed the problem: a dark frame came back
**bright but flat** (brightness 125, but contrast only 13 instead of the original 35), and the
selector still rejected it as blurry. Gamma lights the shadows but doesn't spread the squeezed
grey levels back out. Adding the **contrast stretch** first fixed it:

| Simulated dark room (20 % light) | Brightness | Contrast | Sharpness | Decision |
|---|---|---|---|---|
| Dark frame, no enhancement | 26 | 7 | 4 | ❌ blurry |
| Gamma + CLAHE only (first version) | 125 | 13 | 16 | ❌ blurry |
| **Stretch + gamma + CLAHE** (final) | 127 | 46 | 147 | ✅ kept |
| Same scene in normal light (reference) | 133 | 35 | 94 | ✅ kept |

**Lesson 2 – found with real phone frames, not in the synthetic tests.**
The first real test in a dark room kept **all 7** dark frames, even the clearly motion-blurred
ones. Comparing before/after showed why: brightening amplified the camera's grain, and the grain
fooled the blur check (one blurry frame went from sharpness 28 to 143). The synthetic test images
had no grain, so the tests had missed it. Adding the **bilateral denoise** fixed it:

| Real dark frame | What it shows | Before the fix | After the fix |
|---|---|---|---|
| 195006-547 | Doorway + laptop screen, fairly sharp | kept (172) | ✅ kept (122) |
| 195145-987 | Laptop screen while moving, blurry | kept (112) ✗ | ❌ blurry (87) |
| 195141-220 | Doorway while walking, very blurry | kept (143) ✗ | ❌ blurry (14) |
| 4 other frames | Taken while moving | all kept ✗ | all ❌ blurry (36 – 66) |

We compared three denoising methods on these frames. A **median filter** removed the grain but
also the real edges (it wrongly rejected the sharp frame: 61). **NL-means** worked but took
~600 ms per frame (too slow for 3 frames/s). The **bilateral filter** was correct on every frame
and takes ~35 ms. We also tested the order: denoising *before* the stretch blurred the weak edges
of dark frames (a clean dark test frame dropped to 86 and was rejected); *after* the stretch it kept 147.

**Honest limit:** synthetic grain (random noise added to test images) still fools the blur check,
because real phone video is already smoothed by the phone's processing and by video compression,
so its grain behaves differently. The real-frame results above are the reference. Note that
frame 987 scored 87, close to the cutoff of 90: in very dark rooms the blur decision is less
certain. That's acceptable for this project: Step 7 must answer "I'm not sure" when the evidence
is weak, and dark frames are weak evidence.

**Safety check:** a shaky dark frame without grain scores 30 – 44 after enhancement, far below the
cutoff of 90 → still rejected. This is an automatic test.

### Why these methods?

| Method | Why / why not |
|---|---|
| **Contrast stretch** ✅ | Simplest way to use the full 0–255 range again; one line in OpenCV |
| **Bilateral filter** ✅ | Removes grain but keeps edges; correct on all real dark frames; ~35 ms |
| Median filter | Removes grain but also softens real edges (rejected a sharp frame) |
| NL-means denoising | Good quality but ~600 ms per frame: too slow |
| **Gamma correction** ✅ | Brightens shadows without burning highlights; one look-up table |
| **CLAHE** ✅ | Fixes uneven lighting (dark corners, bright window) region by region; built into OpenCV |
| Plain histogram equalization | Works on the whole image at once: over-brightens noise and burns bright areas |
| Just adding brightness (+50 to every pixel) | Brightens but doesn't add contrast; white areas get clipped |
| AI low-light enhancement (e.g. Zero-DCE, EnlightenGAN) | Better results, but needs a trained model and a GPU; too slow for 3 frames/s on a laptop CPU |

---

## Fix 2 – Soft frames: unsharp mask

Applied to **kept** frames whose sharpness is below `SHARPEN_BELOW = 150`. Very sharp frames don't need it.

```
sharpened = original + amount × (original − blurred copy)        amount = 0.6
```

`(original − blurred)` contains only the fine details (the edges). Adding a bit more of it back
makes edges stand out, for example the letters on a sign, which helps OCR in Step 5.

| Method | Why / why not |
|---|---|
| **Unsharp mask** ✅ | Classic, gentle, one Gaussian blur + one weighted sum; strength is easy to control |
| Laplacian sharpening kernel | Similar effect but harsher, amplifies noise more |
| Deconvolution (Wiener filter) | Can partly undo blur, but needs to know the exact blur (direction, length); unknown for a walking user |
| AI deblurring / super-resolution | Needs a GPU model, too slow here |

**Limit, said honestly:** strong motion blur cannot be undone. Those frames stay rejected by Step 3,
and the next sharp frame (a third of a second later) is used instead.

---

## Before / after and the on/off switch

- When a frame is enhanced, the untouched camera frame is saved next to it as `….orig.jpg`.
  The dashboard shows the newest pair side by side ("Enhancement: before / after").
  The 30-minute deletion removes both files.
- `ENHANCE=0` in `.env` turns Step 4 off, to compare results with and without it (useful for the
  "test results" deliverable: e.g. how many frames are kept in a dark room with and without enhancement).

---

## Tools used in this step

| Tool | Used for | Why this one |
|---|---|---|
| **OpenCV** | `convertScaleAbs` (stretch), `bilateralFilter` (denoise), `LUT` (gamma), `createCLAHE`, LAB conversion, `GaussianBlur` + `addWeighted` (unsharp mask) | All classic enhancement methods built in, fast on CPU, already installed |
| **NumPy** | Percentiles for the stretch, building the gamma table | OpenCV images are NumPy arrays |
| **pytest** | 9 tests with simulated dark rooms (every pixel × 0.2) and simulated shake (Gaussian blur) | Exact, repeatable conditions, unlike real lighting |

No new library was needed.

---

## How to test it with the phone

1. Restart the server (Terminal 1: Ctrl + C, ↑, Enter).
2. Stream from the phone, then **turn off the room light** (keep a little light, e.g. from the hallway).
3. On the dashboard: the selector's "Enhancement" row shows `brightened`, gallery frames get a
   ✨ tag, and the **before / after** panel shows the camera frame next to the enhanced one.
4. Optional comparison: put `ENHANCE=0` in a `.env` file, restart, and repeat. Dark frames are now
   skipped. Note the numbers for your test results.

---

## Likely questions at the demo (with short answers)

**What does CLAHE do?**
It improves contrast region by region (8 × 8 tiles), with a limit so noise isn't amplified too much. A dark corner gets brighter without burning a bright window.

**Why not just increase the brightness?**
Adding brightness doesn't add contrast, and it clips bright areas to white. The stretch spreads the grey levels; gamma lifts the shadows; CLAHE fixes uneven light.

**Why brighten before the selector but sharpen after?**
Dark frames would be wrongly rejected, so we fix them first. Sharpening raises the sharpness score, so doing it first would let blurry frames cheat the blur check.

**Can you fix motion blur?**
Not really: strong motion blur loses information. We reject those frames and use the next sharp one, a third of a second later. Mildly soft frames get an unsharp mask.

**Doesn't enhancement amplify noise?**
Yes, and our first real test showed it: the grain fooled the blur check and blurry dark frames were kept. We added an edge-preserving bilateral filter after the contrast stretch; on the real frames, only the sharp one is now kept. CLAHE's clip limit also limits noise.

**Why a bilateral filter and not a median or NL-means filter?**
We measured all three on real dark frames: median also destroyed real edges, NL-means was 17× slower (~600 ms), bilateral was correct on every frame in ~35 ms.

**Why not use an AI model for low-light enhancement?**
It needs a GPU and is too slow for 3 frames per second on a laptop. The classic methods run in milliseconds and are enough for OCR and object detection.

**How do you show it works?**
The before/after panel on the dashboard, the on/off switch (`ENHANCE`) to compare, and automatic tests: a simulated dark frame goes from rejected (contrast 7) to kept (contrast 46).
