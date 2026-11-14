# Step 3 – Frame selection, explained (what, how, and why this tool)

The phone sends **15 frames per second** (900 per minute). Most of them are blurry (the user
is walking) or nearly identical (the user is standing still). Saving all of them would fill the
database with junk, make searches slow, and give the AI bad pictures to describe.

Step 3 keeps only frames that are **sharp, informative and new**, and saves them to disk with
their time and scores. This is the core **image processing** part of the project.

---

## The pipeline

```
 stream.py                    recorder.py (3 times per second)                       disk
 ─────────                    ───────────────────────────────                        ────
 newest frame ──► 1. too dark / too bright?  ── yes ──► skip ("too dark")
                  2. blurry?                 ── yes ──► skip ("blurry")
                  3. nothing to see?         ── yes ──► skip ("nothing to see")
                  4. same as last saved?     ── yes ──► skip ("same as last saved")
                  all passed  ─────────────────────────► save  20261114-153012-250.jpg
                                                               20261114-153012-250.json (time + scores)
                  every 30 s: delete frames older than 30 minutes (ground rule)
```

The order goes from the simplest problem to the most specific one, and the **first failed check
becomes the reason** shown on the dashboard. That makes the system easy to tune and to explain.

---

## Files

| File | Role |
|---|---|
| `server/app/frame_selector.py` | The image processing: sharpness, informativeness, fingerprint, and the keep/skip decision |
| `server/app/recorder.py` | Background thread: takes the newest frame 3×/s, asks the selector, saves good frames, deletes old ones |
| `server/app/config.py` | All cutoffs, changeable in `.env` without touching code |
| `server/app/main.py` | New route `/api/frames` (list of saved frames) and `/frames/...` (the JPEG files) |
| `dashboard/index.html` | New panels: "Frame selector" (live scores vs cutoffs) and "Saved frames" (gallery) |
| `tests/test_frame_selector.py`, `tests/test_recorder.py` | 12 new automatic tests |

---

## Check 1 – Is it sharp? (variance of the Laplacian)

**Idea:** a sharp photo has **hard edges** (brightness changes suddenly between neighbouring
pixels). Motion blur turns them into **soft gradients**.

**How:**
1. Shrink the frame to 640 px wide and convert it to grey.
2. Apply the **Laplacian** filter: it compares each pixel with its 4 neighbours.
   Flat area → ≈ 0. Hard edge → a large positive or negative value.
3. Take the **variance** of the result: high = many hard edges = sharp. Low = blurry.

```
Laplacian kernel:   0   1   0
                    1  -4   1
                    0   1   0
```

**Cutoff:** `SHARPNESS_MIN = 90`, chosen from real measurements with the phone:

| Situation | Sharpness measured |
|---|---|
| Phone held still (room, door, wardrobe) | 100 – 165 |
| Phone shaking | about 50 – 90 (typically 70) |
| First starting value used | 50 → too low: 24 frames saved in 10 s while shaking, many of them blurry |
| Final cutoff | **90**, between the two groups |

Synthetic test images: sharp checkerboard = 6160, the same blurred = 4, a plain wall = 0.

**Why the Laplacian, not another method?**

| Method | Why not chosen |
|---|---|
| **Variance of the Laplacian** ✅ | One OpenCV line, ~1 ms per frame, the classic method for blur detection |
| Sobel / gradient magnitude (Tenengrad) | Works well too, but needs two filters (x and y) and more code for the same result |
| FFT (frequency analysis: blur removes high frequencies) | More accurate in theory, but slower and harder to explain and tune |
| A deep-learning blur classifier | Needs a trained model and a GPU; overkill for this check |

**Why shrink to 640 px first?** It is ~4× faster, and the score no longer depends on the
camera's resolution, so one cutoff works for every phone.

---

## Check 2 – Is there anything to see? (brightness, contrast, edge density)

Three cheap measures on the grey 640-px image:

| Measure | How | Rejects | Cutoff |
|---|---|---|---|
| **Brightness** | Mean grey level (0 = black, 255 = white) | Lens covered, pocket, pointing at a lamp | 25 – 235 |
| **Contrast** | Standard deviation of grey levels | One flat colour (blank wall, ceiling) | ≥ 20 |
| **Edge density** | Fraction of pixels marked as edges by the **Canny** edge detector | Surfaces with no objects or text | ≥ 1 % |

The edge cutoff is deliberately low (1 %): a closed door on a plain wall has few edges, but it
is exactly what a blind user needs to know about.

**Why Canny for edges?** It is the standard edge detector (smoothing, gradient, thin edges,
two thresholds to remove noise), it is built into OpenCV, and it gives clean, thin edges, so
"percentage of edge pixels" is meaningful. Sobel alone gives thick, noisy edges.

**Why not use OCR or object detection here already?** They are 100–1000× slower. These cheap
checks remove the obvious junk first; Step 5 adds the stronger signals "contains text" and
"contains objects" to the frames that survive.

---

## Check 3 – Is it new? (perceptual hash: dHash + Hamming distance)

**Idea:** give every saved frame a **fingerprint** of 64 bits. Similar pictures get almost the
same fingerprint; different scenes get very different ones.

**How dHash (difference hash) works:**
1. Convert to grey and shrink to **9 × 8 pixels** (all fine detail disappears, only the layout stays).
2. In each row, compare every pixel with its right neighbour: brighter? → 1, else → 0.
3. 8 rows × 8 comparisons = **64 bits** = the fingerprint.

**Comparing two frames:** count how many of the 64 bits differ (**Hamming distance**).
0 = identical scene. Our cutoff: **at least 10 different bits** → it's a new scene, keep it.
The frame is compared with the **last saved** frame, not the previous one, so a slow pan still
produces a new saved frame every time the view has changed enough.

Test: the same image → 0 bits; the same image a bit brighter → under 10; two different scenes → 10 or more.

**Why dHash, not another method?**

| Method | Why not chosen |
|---|---|
| **dHash** ✅ | Tiny (64 bits), very fast, ignores small brightness/size changes, easy to store in the database |
| Pixel difference (MSE between frames) | A small camera shake or lighting change looks like a "new" scene |
| SSIM (structural similarity) | Better quality measure, but much slower and needs both full images kept |
| Colour histogram | Ignores layout: two different rooms with the same colours look identical |
| AI embeddings (CLIP) | Great for meaning, but heavy; we will use them in Step 6 for *search*, not for this quick check |

---

## Saving and deleting (recorder.py)

- **3 checks per second** (`PROCESS_FPS = 3`) instead of all 15: a scene never changes
  meaningfully in 1/3 s, and it leaves CPU for OCR and AI in later steps.
- Each kept frame is saved as **JPEG** (quality 85: ~10× smaller than PNG, no visible loss for
  OCR) plus a **JSON** file with its time and scores. Step 6 will load these into the database.
- File names are the time (`20261114-153012-250.jpg`), so sorting by name = sorting by time.
- **Retention:** every 30 s, frames older than `FRAME_RETENTION_MINUTES` (30) are deleted.
  This implements the ground rule "keep only what you need and delete old frames".

**Why JSON files now, and not the database yet?** Step 3 stays small and testable on its own.
The JSON format is exactly what the database will import in Step 6.

**Why a separate thread?** The selector works continuously, independently of web requests. The
web server stays responsive, and the dashboard just reads the latest results.

---

## Tools used in this step

| Tool | Used for | Why this one |
|---|---|---|
| **OpenCV** (`cv2`) | Resize, grey conversion, Laplacian, Canny, JPEG encoding | Already used in Step 2; every classic image processing function in one fast library |
| **NumPy** | Mean, standard deviation, counting edge pixels, bit comparisons | OpenCV images *are* NumPy arrays, so no conversion is needed |
| **Python `json`** | Saving the scores next to each frame | Built in; human-readable; easy to import into the database later |
| **Python `threading`** | The recorder runs in the background | Built in; simple; the image work releases Python's lock inside OpenCV |
| **pytest** | 12 new tests with synthetic images | Synthetic images (checkerboard, random shapes, flat grey) have known answers, so the tests are exact |

**Why no extra library (like `imagehash` or `scikit-image`)?** Everything takes a few lines with
OpenCV and NumPy, which are already installed. Writing dHash ourselves (6 lines) also shows we
understand it.

---

## How to tune the cutoffs

The dashboard's **Frame selector** panel shows, for the latest frame, each score next to its
cutoff, the decision, and how many frames were skipped for each reason.

1. Hold the phone still on something interesting → note the sharpness.
2. Walk or shake the phone → note the sharpness.
3. Set `SHARPNESS_MIN` between the two numbers in a `.env` file, and restart the server.

Same method for the other cutoffs. Too many frames saved? Raise `NOVELTY_MIN_BITS`.
Interesting things skipped as "nothing to see"? Lower `EDGE_DENSITY_MIN` or `CONTRAST_MIN`.

---

## Likely questions at the demo (with short answers)

**Why not save every frame?**
900 frames per minute, mostly blurry or duplicates: the database would be huge, searches slow, and the AI would get bad pictures.

**How do you detect blur?**
Variance of the Laplacian. The Laplacian highlights edges; a sharp image has strong edges, so a high variance. Blur makes it drop close to 0.

**What is a perceptual hash?**
A small fingerprint (64 bits) that stays almost the same for similar images. We count the different bits (Hamming distance) to know if the scene changed.

**Why compare with the last *saved* frame and not the previous frame?**
During a slow pan, each frame differs only a little from the previous one, so we would never save anything. Comparing with the last saved frame catches the total change.

**Why check only 3 frames per second?**
The scene doesn't change meaningfully in a third of a second, and it saves CPU for OCR and AI.

**How did you choose the cutoffs?**
Starting values from tests with synthetic images, then tuned with real phone measurements shown live on the dashboard. Example: sharpness was 100–165 with the phone still and about 70 while shaking, so the cutoff went from 50 to 90. All cutoffs are settings in `.env`.

**First real test result?**
In about 2 minutes the selector checked 364 frames and saved 24 (93 % discarded), most of them as "same as last saved". After raising the blur cutoff to 90, blurry frames taken while shaking are skipped too.

**How do you respect the privacy rules?**
Only selected frames are stored, frames older than 30 minutes are deleted automatically, and there is no face recognition anywhere.

**What happens to dark frames?**
For now they are skipped as "too dark". In Step 4 (bonus) we will try to enhance them (CLAHE, gamma correction) before deciding.
