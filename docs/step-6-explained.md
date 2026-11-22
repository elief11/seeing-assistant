# Step 6 – The multimedia database, explained (what, how, and why this tool)

The project asks for a database that *"stores frames with text, objects and time, and finds them by
time or by meaning"*. Until Step 5, each frame was a `.jpg` and a `.json` file in a folder: fine to
keep, but impossible to search well. Step 6 adds a real database and four ways to search it:

| Search by | Example question (Step 7 will turn speech into these) | How |
|---|---|---|
| **Time** | "What was written on the door I just passed?" → frames with text, last minute | SQL with an index on `taken_at` |
| **Text read** | "Did I pass a sign saying EXIT?" | SQLite **FTS5** full-text index |
| **Object** | "Where did I see a chair?" | SQL with an index on `objects.label` |
| **Meaning** | "Where did I see a wardrobe?" (even if no word was read and YOLO has no such class) | **CLIP embeddings** + cosine similarity |

---

## The database: SQLite

One file, `server/data/media.db`, five tables:

```
frames ─┬─< texts        (one row per piece of text read: text, confidence, left/ahead/right)
        ├─< texts_fts    (full-text index of those texts: word → frames)
        ├─< objects      (one row per object found: label, confidence, left/ahead/right)
        └── embeddings   (one 512-number "meaning" vector per frame)

frames: name, taken_at (time), sharpness, brightness, contrast, edge_density,
        novelty_bits, dhash (fingerprint), enhanced, analysed_at, ocr_ms, objects_ms
```

- **Indexes** on time, frame and object label make those searches instant (a time query on the real
  frames: **0.9 ms**).
- **Foreign keys with `ON DELETE CASCADE`**: deleting a frame deletes its texts, objects and embedding.
  This is how the 30-minute retention rule reaches the database.
- **WAL mode** (write-ahead log): the dashboard can read while the analysis thread writes.
- The `.jpg` and `.json` files stay on disk: the image itself, and a readable backup. At start-up,
  `sync_with_folder()` makes the database match the folder (adds missing frames, removes deleted ones),
  so the database can always be rebuilt from the files.

### Why SQLite?

| Option | Why / why not |
|---|---|
| **SQLite** ✅ | Built into Python (nothing to install or run), one file, real SQL, indexes, foreign keys, transactions, and **FTS5 full-text search with Arabic and accents** |
| PostgreSQL (+ pgvector) | A real server: more powerful, vector index included, but a Windows service to install and manage. Worth it for many users or millions of frames, not for one user and a few hundred frames |
| MongoDB | Document store; no real advantage here, and also a server to install |
| Just the JSON files | No index, no full-text search, no time queries: every search would read every file |
| A vector database (Chroma, Milvus) | Only covers the "meaning" part; we also need time, text and objects |

---

## Search by text: FTS5 full-text index

FTS5 builds an **inverted index**: for every word, the list of texts that contain it, like the index
at the back of a book. We tested it with the project's three languages before choosing it:

| Query | Finds | Why |
|---|---|---|
| `exit` | "EXIT" | case-insensitive |
| `secour` | "Sortie de secours" | word starts match (`"secour"*`) |
| `cafe` | "Café Central" | accents removed (`remove_diacritics`) |
| `صيدلية` | "صيدلية النور" | Unicode-aware, Arabic works |
| `room 204` | "Room 204" | all words must be present |

Results are ranked with **BM25**, the classic search-engine score (rare words and short texts score
higher). The user's words are put in quotes, so symbols like `"; DROP TABLE` can't break the query
(tested).

---

## Search by meaning: CLIP embeddings

**CLIP** has two neural networks trained together on hundreds of millions of (image, caption) pairs:
an image encoder and a text encoder. Each turns its input into **512 numbers** (an "embedding"), and
the training makes an image and a sentence that describe the same thing **point in the same direction**.

To search, we encode the question ("a pharmacy") and compare it with every stored image vector using
**cosine similarity** (the angle between the vectors). Typical values: unrelated ≈ 0.1, related ≈
0.25–0.35. Frames below 0.2 are not shown.

Comparison is **brute force** (one matrix multiplication with NumPy). With the 30-minute retention
there are at most a few hundred frames, so it takes about a millisecond. A vector index (FAISS,
pgvector, HNSW) only pays off with hundreds of thousands of vectors.

### Why MobileCLIP2-S0?

| Option | Size | Why / why not |
|---|---|---|
| **MobileCLIP2-S0** (Apple, 2025) ✅ | 300 MB, 75 M parameters | Smallest CLIP in OpenCLIP, designed for phones: ~0.2 s per image, ~0.05 s per sentence on the laptop CPU |
| OpenAI CLIP ViT-B/32 | 600 MB | The classic; twice as big, slower |
| Multilingual CLIP (XLM-RoBERTa) | 1.4 GB+ | Understands French and Arabic questions directly, but far too big for our connection |
| A text-only embedding model on the OCR text | 90–470 MB | Only finds frames that contain text; CLIP also finds pictures (a bed, a door, a street) |

**Language note:** MobileCLIP's text encoder understands English. The other searches (text, objects)
already work in all languages, and in Step 7 the assistant will rewrite French or Arabic questions as
an English search phrase.

### Lesson: the model needs its own image preparation

The first test with the real weights gave **~0.1 similarity for everything**: "a laptop computer"
scored the same as "a pharmacy". The cause: the weights were loaded from a file, so OpenCLIP didn't
know how this model's images must be prepared and used OpenAI CLIP's colour normalisation
(mean 0.48, std 0.27). MobileCLIP2 was trained **without normalisation** (mean 0, std 1) and with a
different resize. Using the official settings (`open_clip.get_pretrained_cfg`) fixed it:

| Query (on the real frames) | Wrong preparation | Correct preparation | Top frames contain |
|---|---|---|---|
| a laptop computer | 0.10 | **0.27** | laptop |
| a keyboard | 0.10 | **0.25** | keyboard, laptop |
| a bedroom with a bed | 0.09 | **0.24** | bed |
| a clock on the wall | 0.08 | **0.28** (then 0.17 without a clock) | clock |
| a wooden wardrobe | 0.06 | **0.29** | the bedroom frames (YOLO has no "wardrobe": only meaning search finds them) |
| a busy street with cars *(never filmed)* | 0.05 | **0.09** → no result | – |
| a pharmacy *(never filmed)* | 0.10 | **0.16** → no result | – |

Real matches 0.24–0.29, things never filmed 0.09–0.16: the cutoff of **0.2** separates them.
Speed on the laptop CPU: **0.2 s per image** (in the analysis thread), **0.09 s per search query**.

**Download note:** at ~30 KB/s the 300 MB model takes hours. It downloads in the background (with
resume); the server checks for it and **switches meaning search on by itself** when it's complete, then
computes embeddings for the frames saved before (in the analysis thread, when it is idle).

---

## One combined search, one score

`/api/search?q=…&minutes=…` runs the text, object and meaning searches within the time window and
merges them:

```
score = text match (0..1)              exact words read: strongest evidence
      + 0.8 × object match (YOLO conf)
      + meaning match (0..1)            CLIP similarity, 0.15..0.35 stretched to 0..1
```

Every result lists **how it matched** (`text`, `object`, `meaning`), so the assistant (and the user)
can tell how solid the evidence is. This matters for Step 7: weak evidence → "I'm not sure".

### Results on the real frames

| Query | Results | Matched by |
|---|---|---|
| `bed` | 5 frames | object |
| `bottles` | 2 frames | object (plural understood) |
| `clock` | 6 frames | object |
| `44` | 3 frames | text read |
| frames with text, last hour | 4 frames in 0.9 ms | time + text |

---

## How a frame flows into the database

```
recorder saves frame      → frame_saved()     → row in frames, queued for analysis
analysis reads it         → frame_analysed()  → rows in texts, texts_fts, objects (+ embedding if CLIP is ready)
analysis thread is idle   → embed_missing_frames() → embeddings for older frames
30-minute cleanup         → db.delete_frame() → everything about the frame removed
server start              → db.sync_with_folder() → database matches the files
```

---

## Files

| File | Role |
|---|---|
| `server/app/database.py` | `MediaDB`: the tables, writing, the four searches, sync with the folder |
| `server/app/embedder.py` | `Embedder`: MobileCLIP2-S0, image → vector, sentence → vector |
| `server/app/search.py` | Combines the searches into one ranked result list |
| `server/app/main.py` | Connects recorder → database → analysis; `/api/search`, `/api/frames?minutes=&has_text=&label=` |
| `dashboard/index.html` | Search box with a time window; database statistics |
| `tests/test_database.py` | 15 tests: time, text (accents, Arabic, word starts, injection), objects, meaning, combined, delete, sync |

---

## Tools used in this step

| Tool | Used for | Why this one |
|---|---|---|
| **SQLite** (Python `sqlite3`) | The database | Built in, one file, SQL + indexes + foreign keys |
| **FTS5** (inside SQLite) | Full-text search of OCR text | Inverted index + BM25 ranking, handles accents and Arabic |
| **OpenCLIP** + **MobileCLIP2-S0** | Meaning vectors for images and questions | Smallest good CLIP, fast on CPU |
| **NumPy** | Cosine similarity (matrix product) | Brute force is enough at this scale |
| **pytest** | 15 tests with fake embeddings | Exact, fast, no model needed |

---

## How to test it

1. Restart the server (Terminal 1: Ctrl + C, ↑, Enter). The database is created and filled with the
   frames already on disk.
2. Stream from the phone for a minute (objects, a printed sign).
3. In the dashboard's **Search** box, try an object (`chair`, `bottle`, `person`), a word you showed
   (`exit`), and a time window ("last minute").
4. When the CLIP download finishes, the "Database" line says **meaning search ON**: then try
   descriptions such as `a bedroom`, `a street`, `a door`, `someone sitting`.

---

## Likely questions at the demo (with short answers)

**Why SQLite and not PostgreSQL?**
One user and at most a few hundred frames (30-minute retention): SQLite gives real SQL, indexes, foreign keys and full-text search with nothing to install. PostgreSQL would be the choice for many users or millions of frames.

**What is FTS5?**
SQLite's full-text search: an inverted index (word → texts) with BM25 ranking. It handles accents ("cafe" finds "Café") and Arabic.

**What is an embedding?**
A list of 512 numbers that describes what an image or a sentence means. CLIP is trained so an image and a sentence about the same thing get similar vectors; we compare them with cosine similarity.

**Why no vector index?**
A few hundred vectors are compared in about a millisecond with one matrix multiplication. Indexes like FAISS matter at hundreds of thousands.

**How are old frames deleted from the database?**
The 30-minute cleanup calls `delete_frame`; foreign keys with ON DELETE CASCADE remove its texts, objects and embedding.

**Can the user ask in French or Arabic?**
Text and object search work in any language already. CLIP's text encoder is English-only, so Step 7 rewrites the question in English for the meaning search.

**How do you know the search is good?**
15 automatic tests with known answers, plus checks on the real frames (bed, bottles, clock, the number 44). Search quality numbers (how often the right frame comes first) go in the test results deliverable.
