"""One search over the multimedia database: by text, by object and by meaning, within a time window.

    "pharmacy"            -> frames where OCR read "pharmacy"/"pharmacie"     (text)
                             frames where YOLO found ... (no such class)       (object)
                             frames that LOOK like a pharmacy                   (meaning, CLIP)
    "chair", minutes=1    -> frames of the last minute with a chair

Each result says which ways it matched and gets one score, so the best evidence comes first:

    score = text match (0..1)                    exact words read in the image: strongest evidence
          + 0.8 x object match (YOLO confidence) the detector saw that object
          + meaning match (0..1)                 CLIP similarity, rescaled (see _meaning_score)
"""
import time

from . import config


def search(db, query, embedder=None, minutes=None, limit=10, any_word=False, meaning_query=None):
    """any_word: a frame matches if its text contains ANY query word (for spoken-question keywords).
    meaning_query: sentence for the CLIP search, if different from query (e.g. the whole question)."""
    since = time.time() - minutes * 60 if minutes else None
    text_hits = db.search_text(query, since, any_word=any_word)
    object_hits = db.search_objects(query, since)

    meaning_hits = {}
    meaning_used = embedder is not None and embedder.available()
    if meaning_used:
        vector = embedder.text(meaning_query or query)
        model = getattr(embedder, "MODEL_ID", None)
        meaning_hits = {fid: sim for fid, sim in db.search_meaning(vector, since, model=model).items()
                        if sim >= config.MEANING_MIN_SIMILARITY}

    frames = db.frames_by_id(set(text_hits) | set(object_hits) | set(meaning_hits))
    results = []
    for fid, frame in frames.items():
        matched_by = [kind for kind, hits in (("text", text_hits), ("object", object_hits),
                                              ("meaning", meaning_hits)) if fid in hits]
        score = (text_hits.get(fid, 0)
                 + 0.8 * object_hits.get(fid, 0)
                 + _meaning_score(meaning_hits.get(fid)))
        results.append({**frame, "score": round(score, 3), "matched_by": matched_by,
                        "similarity": meaning_hits.get(fid)})
    results.sort(key=lambda r: (r["score"], r["time"]), reverse=True)
    return {"query": query, "minutes": minutes, "meaning_search": meaning_used, "results": results[:limit]}


def _meaning_score(similarity):
    """CLIP similarities are small numbers (unrelated ~0.1, related ~0.25-0.35): stretch 0.15..0.35 to 0..1."""
    if similarity is None:
        return 0.0
    return min(1.0, max(0.0, (similarity - 0.15) / 0.20))
