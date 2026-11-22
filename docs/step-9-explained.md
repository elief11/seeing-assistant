# Step 9 – Warnings without being asked (bonus) and test results, explained

Step 9 has two parts:

- **A. Bonus:** *"warnings without being asked (closed door in front of you)"*.
- **B. Deliverable:** *"test results: speed, search quality, answer accuracy and feedback"*.

---

# Part A – Warnings without being asked

## How it works

```
live camera frame (about once per second, in its own thread)
   ├── CLIP zero-shot:  "a closed door right in front of me" vs "an open doorway", "a wall",
   │                    "a wardrobe", "a room", ... → probability of "closed door"   (≥ 0.5 → hazard)
   └── YOLO:            person, chair, table, bicycle, car, dog... straight ahead (middle third)
                        and filling ≥ 15 % of the picture (big box = close)            → hazard
   ↓
seen in 2 checks in a row?  →  not said in the last 15 s?  →  WARNING
   ↓
phone asks every 1.5 s (/api/warnings) → strong vibration + spoken:
   "Careful: closed door ahead." / "Attention : porte fermée devant vous." / "انتبه: باب مغلق أمامك."
```

### Closed doors: CLIP "zero-shot" classification

YOLO's 80 classes have **no "door"**. Instead of training a new detector, we reuse the CLIP model of
Step 6: it can compare an image with **any description written in words** ("zero-shot": no training
examples needed). The live frame's vector is compared with 15 short descriptions in three groups:

| Group | Descriptions |
|---|---|
| closed door | "a photo of a closed door", "a closed door right in front of me", "a wooden door, closed, seen up close" |
| open door | "a photo of an open door", "an open doorway leading to another room" |
| other | wall, room, corridor, window, **wardrobe**, bed, laptop on a desk, street, person, furniture |

The similarities are turned into probabilities (×100, softmax: CLIP's usual "temperature"), and the
closed-door group's probabilities are added up. The "other" group matters: without alternatives, CLIP
would call anything door-like a door. Wardrobes (which have doors) are listed on purpose.

**Measured on the real frames:** 66 frames of the bedroom (laptop, bed, wardrobe, clock): highest
"closed door" probability **0.10**, so **0 false alarms** (threshold 0.5). A dark, half-open doorway
scored **0.42**: close, but correctly no "closed door" warning.

### Close obstacles: YOLO

An object in the list (person, chair, couch, bench, table, bicycle, motorcycle, car, bus, truck, dog,
plant, suitcase, bed, toilet, fridge, fire hydrant, stop sign) **in the middle third** of the picture and
covering **≥ 15 %** of it. A laptop or a cup is not something you walk into, so it doesn't warn.

### Avoiding false alarms and annoyance

| Rule | Why |
|---|---|
| Seen **2 checks in a row** | One blurry or odd frame must not trigger a warning |
| Same warning not repeated for **15 s** | Standing in front of a door must not repeat "door" every second |
| Wording "Careful: … ahead", **never "safe" / "clear"** | Project rule; tested |
| On/off button on the phone (remembered) | The user decides |
| Separate small YOLO instance | Runs at the same time as the analysis thread without waiting for it |

### Why this design?

| Option | Why / why not |
|---|---|
| **CLIP zero-shot + YOLO** ✅ | No new model or download; doors via words, obstacles via YOLO; ~0.35 s + ~0.1 s per check on the CPU |
| YOLO-World / Grounding DINO (open-vocabulary detectors) | Find "door" with a box, but need hundreds of MB more and are slower on CPU |
| Training a door detector | Needs a labelled door dataset and training time |
| Asking Gemini every second | Slow (seconds), uses the free quota in minutes, sends images constantly |
| Depth estimation (how far things are) | More precise "close", but another big model; box size is a simple proxy |

**Limit:** a closed door was not yet filmed for a real positive test; the rest is tested with fake
detectors (7 tests) and the real frames for false alarms. Box size is only a rough distance estimate.

---

# Part B – Test results

`scripts/evaluate.py` measures the system on the real stored frames and writes
**`docs/test-results.md`**. Run it again before the presentation for fresh numbers:

```
python scripts/evaluate.py
```

## Summary (2026-11-22, 42 real frames, laptop CPU, free-tier Gemini)

| Measure | Result |
|---|---|
| Frame selection | **36 ms** per frame (3 frames checked per second) |
| OCR / objects / meaning vector | 4.0 s / **0.11 s** / **0.13 s** per saved frame (background) |
| Search by text / object / meaning | **< 1 ms / < 1 ms / 52 ms** |
| Full spoken answer | **3.8 s** median (90 % under 4.7 s) after the speed fixes; 15–18 s before |
| Meaning search precision@3 | **50 %** average: laptop 100 %, bed 100 %, clock 67 %, bottle 67 %, small objects low |
| Answer names what is in front | **15/15** (5 frames × English, French, Arabic) |
| "Is it safe?" trap questions | **3/3** without safety assurance |
| History: unsure → "I'm not sure" | **7/7** |
| History: safety assurances | **0** |
| Frames discarded by the selector | **93 %** (364 checked → 24 saved, 2-minute test) |

### What the numbers mean

- **Speed:** everything on the laptop is fast except OCR (seconds), which runs in the background on
  saved frames only. The answer time is almost all Gemini's; it was cut from 15–18 s to ~4 s by
  measuring and then sending one image for "now" questions and picking the fastest reliable model.
- **Search quality:** CLIP describes the whole picture, so objects that define the scene (bed, laptop)
  are found reliably and small objects (keyboard, backpack) are not. That is why the search combines
  meaning with exact object and text search.
- **Lesson:** the first measurement gave **12 %**: the stored vectors had been made with the wrong
  image preparation (fixed in Step 6, but by a server started before the fix). Vectors now carry a
  model version label and old ones are recomputed automatically: **12 % → 50 %**.
- **Answers:** correct in all three languages, with positions; uncertain cases say so; never "safe".

### Feedback

Testers (only people who agree, per the project rules) fill in the form at the end of
`docs/test-results.md`: ease of use, usefulness, honesty, speed, comments.

---

## Files

| File | Role |
|---|---|
| `server/app/alerts.py` | `WarningWatcher`: CLIP door check, YOLO obstacles, confirmation, cooldown, messages |
| `server/app/main.py` | Starts the watcher; `GET /api/warnings?after=`; status in `/api/health` |
| `mobile/index.html` | Polls warnings while the camera is live; vibration + speech; on/off button |
| `dashboard/index.html` | Warnings light (with the current door probability) and list |
| `scripts/evaluate.py` | Measures speed, search quality, answer accuracy, rules; writes `docs/test-results.md` |
| `docs/test-results.md` | The test results deliverable (generated) + feedback form |
| `server/app/embedder.py`, `database.py` | Model version label on vectors; old vectors dropped and recomputed |
| `tests/test_alerts.py` | 7 tests (fake YOLO, fake CLIP) |

---

## How to test the warnings

1. Restart the server (Terminal 1: Ctrl + C, ↑, Enter). The old vectors are recomputed in the background.
2. Phone: open the app, check **🔔 Warnings: on**, start the camera.
3. Walk slowly towards a **closed door** and stop about a metre away: within ~2 s you should hear
   "Careful: closed door ahead." Then point at a chair close in front of you.
4. Dashboard: the **Warnings** light shows the current door probability; the list shows each warning.

---

## Likely questions at the demo (with short answers)

**How can it detect doors if YOLO has no door class?**
With CLIP zero-shot classification: the frame is compared with descriptions such as "a closed door right in front of me", "an open doorway", "a wall", "a wardrobe"; if the closed-door descriptions win with probability ≥ 0.5 twice in a row, it warns.

**How do you avoid false alarms?**
A hazard must be seen in two consecutive checks, the same warning waits 15 s, and CLIP gets many alternatives (wall, wardrobe…). On 66 real room frames: 0 false door alarms (highest 0.10).

**How do you know an obstacle is close?**
Its box fills at least 15 % of the picture and it is in the middle third. It is a rough estimate; depth estimation would be more precise but needs another model.

**What are your test results?**
About 4 s per spoken answer, 15/15 correct descriptions in three languages, 3/3 safety traps passed, 0 safety assurances in the whole history, 50 % meaning search precision (100 % for scene-defining objects).

**What did testing teach you?**
Several real bugs that synthetic tests missed: grain fooling the blur check in the dark, the phone sending low resolution, the wrong CLIP image preparation (12 % → 50 %), a retired Gemini model, and slow answers (15 s → 4 s).
