# Step 5 – Reading text (OCR) and finding objects, explained (what, how, and why this tool)

The project asks the system to *"read signs and labels (OCR) and spot objects in each frame"*.
After Step 3 keeps only the good frames, Step 5 adds to each of them:

- **the text it contains**: "EXIT", "Room 204", "Sortie de secours", Arabic signs…
- **the objects it contains**: person, chair, laptop, bottle, bus…
- **where** each one is: left / ahead / right, and how much of the picture it fills (big = probably close)

This is what will let the assistant answer *"What was written on the door I just passed?"*
(Step 6 stores it in the database, Step 7 uses it to answer).

---

## The pipeline

```
recorder (Step 3) saves a good frame ──► queue ──► analysis thread (Step 5)
                                                     │  1. EasyOCR: find text boxes (once)
                                                     │  2. EasyOCR: read letters (Latin reader;
                                                     │     Arabic reader only for unsure boxes)
                                                     │  3. YOLO: find objects
                                                     ▼
                                     adds "analysis": {text, objects, timing} to the frame's .json
                                                     ▼
                                     dashboard shows 📝 text and 📦 objects under each saved frame
```

The models are slow (seconds, not milliseconds), so they run in **their own background thread**,
only on frames the selector kept (about one every few seconds), never on all 15 frames per second.
When the server starts, frames that weren't analysed yet are added to the queue automatically.

---

## Files

| File | Role |
|---|---|
| `server/app/analyzer.py` | `Analyzer` (loads the models, analyses one image) and `AnalysisWorker` (background thread + queue) |
| `server/app/recorder.py` | After saving a frame, calls `on_saved(name)` → the frame goes into the analysis queue |
| `server/app/config.py` | OCR languages, confidence thresholds, detection size, max text boxes, YOLO model |
| `server/app/main.py` | Starts/stops the analysis thread; `/api/health` reports its status |
| `dashboard/index.html` | 📝 text and 📦 objects under each saved frame; status line with timings |
| `models/` | The downloaded AI models (not in Git: ~600 MB) |
| `tests/test_analyzer.py` | 11 tests, using a **fake analyzer** and fake readers so they run in milliseconds |

---

## Part 1 – Reading text with EasyOCR

OCR on photos ("scene text") works in two stages:

1. **Detection** – *where* is text? The **CRAFT** neural network looks at the whole image and outputs
   boxes around words and lines. It doesn't care about the language.
2. **Recognition** – *what* does it say? A **CRNN** network (convolutional layers to see the shapes
   of letters + a recurrent layer to read them in order) reads the letters inside each box.

EasyOCR can only combine languages of the same script in one recognition model, so we use two
readers: **English + French** (Latin script) and **Arabic + English**.

### Making it fast enough on a laptop CPU (measured)

The first working version took **9.2 s** per frame. We measured each stage:

| Stage | Drawn sign (3 boxes) | Screenshot full of text (60 boxes) |
|---|---|---|
| Detection | 4.3 s | 5.4 s |
| Latin recognition | 0.4 s | 10.7 s (~0.18 s per box) |
| Arabic recognition | 1.4 s | 20.9 s (~0.35 s per box) |

Four changes, each based on these numbers:

| Change | Why | Effect |
|---|---|---|
| **Detect once**, let both readers read the same boxes | `readtext()` per reader ran detection twice | −50 % |
| **Detection image 960 px** instead of EasyOCR's default 2560 (made for scanned pages) | Tested 1280 / 960 / 800 / 640: same text read down to 800; at 640 it misread ("Seeinc") and split "Room 204" | detection 3.7 s → 2.0 s |
| **At most 15 text boxes**, biggest first (later 10, see below) | Signs and labels are the big text; a screen full of tiny print isn't the use case | caps the worst case |
| **Arabic reader only for boxes the Latin reader was unsure of** (< 70 % confidence) | Arabic script gives the Latin reader low confidence; "EXIT" read at 97 % doesn't need a second opinion | saves ~0.35 s per confident box |

Result:

| Test image | Before | After | Text read |
|---|---|---|---|
| Drawn sign | 9.2 s | **2.6 s** | EXIT (97 %), Room 204 (100 %), Sortie de secours (87 %) |
| Screenshot with 60 text boxes | 35.7 s | **7.7 s** | The main labels |
| Dark camera frame without text | 2.1 s | **1.1 s** | Nothing (correct) |

### Lesson from the first real test with the phone
Filming the laptop screen (small, slightly blurry text), the queue grew to **27 frames waiting** and
OCR took **12.8 s** per frame. Measuring each stage on those real frames showed the cause: the
Latin reader was unsure about almost every box, so every box went to the Arabic reader, which
couldn't read blurry English either. **Arabic retries alone took 11–17 s per frame.**

Three changes:

| Change | Why |
|---|---|
| **Probe first**: the Arabic reader tries only the 2 biggest unsure boxes; it reads the rest only if it finds **Arabic letters** (Unicode U+0600–U+06FF) with ≥ 70 % confidence | Blurry text makes both readers fail. Confidence alone wasn't a good enough signal: the Arabic reader once gave 87 % to a blurry English "E;" |
| **At most 10 text boxes** instead of 15 | ~0.2 s saved per box on busy scenes |
| **Newest frame first** (last-in-first-out queue) | When frames arrive faster than they can be analysed, what is in front of the user *now* matters most; the backlog is done when the scene calms down |

Result on the same real frames (CPU free): **4.2–4.6 s** instead of **17–21 s**.
(The first frame after loading always takes longer: a one-time warm-up of the models.)

### Why EasyOCR?

| Option | Why / why not |
|---|---|
| **EasyOCR** ✅ | Deep learning, made for **photos** (tilted, coloured, uneven light). Supports English, French **and Arabic**. Pure `pip install`. |
| Tesseract | Very good on **scanned documents**, weak on photos of signs; needs a separate Windows program installed |
| PaddleOCR | Accurate and fast, but its framework (PaddlePaddle) doesn't support Python 3.14 yet, and Arabic support is weaker |
| Cloud OCR (Google Vision, Azure) | Excellent, but costs money, needs internet, and sends the camera images to a company (privacy) |
| A vision-language model for everything | Possible (Step 7 uses one), but slower and less exact for reading text letter by letter |

**Honest limits:** EasyOCR's Arabic model is an older generation (bigger, slower, less accurate than its
Latin model). We could not test it on a real Arabic sign yet (a drawn test image was rendered without
joined letters): to do with the phone.

---

## Part 2 – Finding objects with YOLO

**YOLO** ("You Only Look Once") looks at the image **once** and predicts all object boxes and their
classes in a single pass of a neural network. That's why it's fast: **~0.1–0.4 s per frame on a laptop CPU**.

We use **YOLO11n** ("nano", 5.6 MB), pre-trained on the **COCO** dataset: 80 everyday classes such as
person, chair, couch, bed, dining table, laptop, tv, bottle, cup, car, bus, bicycle, dog, cat, traffic light…

For each object we keep: label, confidence (≥ 35 %), position (left / ahead / right from the box centre)
and the fraction of the image it covers (a big box usually means close).

Test on YOLO's sample photos: **bus** ahead (94 %), four **people** left / ahead / right (62–89 %);
two **people** and a **tie** (45 %).

### Why YOLO11n?

| Option | Why / why not |
|---|---|
| **YOLO11 nano** ✅ | Fastest current YOLO; runs on a laptop CPU at a few frames per second; one line to use with the `ultralytics` library |
| Bigger YOLO (s / m / l) | More accurate, but 3–10× slower on CPU |
| Faster R-CNN | Accurate but much slower (two-stage detector) |
| Open-vocabulary models (YOLO-World, Grounding DINO) | Can find any object named in words ("door", "stairs"), but much heavier; a candidate for the bonus warnings in Step 9 |
| Cloud vision APIs | Cost, internet, privacy |

**Honest limit:** COCO has **no "door", "stairs" or "sign" class**. Doors are important for a blind user;
for now, the vision-language model in Step 7 can describe them from the image, and Step 9 (bonus
warnings) may add an open-vocabulary detector for doors.

**License note:** Ultralytics is AGPL-3.0, fine for a university project; a commercial product would need a licence.

---

## Privacy (ground rules)

- YOLO says "person", but **nothing identifies who** the person is: **no face recognition**.
- Text and objects are stored in the frame's `.json`, which is **deleted with the frame after 30 minutes**.
- Everything runs **on the laptop**: no image is sent to an online service.

---

## Installation notes (what happened, useful for the report)

- **PyTorch supports Python 3.14** (version 2.15, CPU build), so no older Python was needed.
- The home connection kept dropping during the big downloads, and `pip` can't resume a broken
  download. Solution: list every file needed (`pip install --dry-run --report`), download each one with
  `curl -C -` (resumes after a drop), verify its SHA-256 fingerprint, then install offline
  (`pip install --no-index --find-links`). The models were downloaded the same way and checked against
  their official MD5 fingerprints.
- The GPU (NVIDIA Quadro P620, 2 GB) is not used: the CPU build is simpler to install and fast enough here.

---

## Tools used in this step

| Tool | Used for | Why this one |
|---|---|---|
| **EasyOCR** (CRAFT + CRNN) | Reading text in English, French, Arabic | Made for photos, supports our 3 languages, pip-installable |
| **Ultralytics YOLO11n** | Finding objects | Fastest modern detector, pre-trained on 80 everyday objects |
| **PyTorch** (CPU) | Runs both neural networks | Required by both libraries |
| **Python `queue` + `threading`** | Background analysis, one frame at a time | Built in; keeps the web server and the frame selector responsive |
| **pytest** with a fake analyzer | 7 tests in milliseconds | Tests our logic (queue, storage, merging, positions) without loading 600 MB of models |

---

## How to test it with the phone

1. Restart the server (Terminal 1: Ctrl + C, ↑, Enter). The first analysis takes ~25 s more (loading the models).
2. Stream from the phone and point it at text (a book cover, a printed sign, a label) and at objects (chair, laptop, bottle).
3. On the dashboard, under each saved frame: 📝 the text read and 📦 the objects found, with their position.
   The "Text & object recognition" line shows how many frames were analysed and the timings.
4. Try a real Arabic sign or printed Arabic text, and note how well it's read.

---

## Likely questions at the demo (with short answers)

**How does OCR work?**
Two neural networks: CRAFT finds where the text is, then a CRNN reads the letters in each box.

**Why EasyOCR and not Tesseract?**
Tesseract is made for scanned documents; our input is phone photos of signs, tilted and unevenly lit. EasyOCR is trained for that and supports Arabic.

**How did you make it faster?**
We measured each stage, then: detect text once instead of twice, use a 960-px detection image, read only the biggest boxes, and ask the Arabic reader only about uncertain boxes. 9.2 s → 2.6 s on a test sign. Then real phone frames showed the Arabic retries were wasted on blurry text, so the Arabic reader now probes 2 boxes first and continues only if it finds Arabic letters: 17–21 s → about 4.5 s on those frames.

**What if frames arrive faster than they can be analysed?**
They wait in a last-in-first-out queue: the newest frame is analysed first, because it shows what is in front of the user now.

**Why does it run in a background thread?**
It takes seconds per frame. In the background it never blocks the video, the frame selector or the web server.

**What does YOLO do?**
It finds objects and their boxes in one pass of a neural network. We use the nano version because it runs on a laptop CPU in a fraction of a second.

**Can it detect doors?**
Not with the standard model: COCO has no door class. The vision-language model in Step 7 can still describe doors, and an open-vocabulary detector is an option for the bonus warnings.

**Does it recognize faces?**
No. It can say "person" and where, never who. That's a project rule.

**What if the camera sees no text?**
The detector finds no boxes, nothing is read, and the frame is stored with an empty text list (1.1 s on a dark frame).
