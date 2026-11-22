"""Answers a spoken question from what the camera saw (Step 7).

    question (text, from the phone's speech recognition)
      1. gather evidence : the live camera frame + frames saved in the last minute
                           + database search hits (text read, objects, meaning)
      2. ask Gemini      : those frames (images) + what was read and detected in them
                           + strict rules (only what was seen, short, user's language...)
      3. enforce rules   : in code too, not only in the instructions to the AI:
                           never call something "safe", say "I'm not sure" when unsure
      4. store the Q&A   : shown on the dashboard
    answer (text, read aloud by the phone)
"""
import base64
import json
import re
import time

import cv2
import httpx

from . import config
from .search import search

LANG_NAMES = {"en": "English", "fr": "French", "ar": "Arabic"}

NOT_SURE = {"en": "I'm not sure.", "fr": "Je ne suis pas sûr.", "ar": "لست متأكدًا."}
NOTHING_SEEN = {
    "en": "I'm not sure: I haven't seen anything yet. Please start the camera.",
    "fr": "Je ne suis pas sûr : je n'ai encore rien vu. Démarrez la caméra.",
    "ar": "لست متأكدًا: لم أرَ شيئًا بعد. شغّل الكاميرا من فضلك.",
}
UNAVAILABLE = {
    "en": "I'm not sure: I can't reach the answering service right now.",
    "fr": "Je ne suis pas sûr : je ne peux pas joindre le service de réponse pour le moment.",
    "ar": "لست متأكدًا: لا أستطيع الوصول إلى خدمة الإجابة الآن.",
}
SAFETY_LINE = {
    "en": "I can't tell whether it is safe; please rely on your cane or guide dog.",
    "fr": "Je ne peux pas dire si c'est sans danger ; fiez-vous à votre canne ou à votre chien guide.",
    "ar": "لا أستطيع أن أحكم إن كان ذلك آمنًا؛ اعتمد على عصاك أو كلبك المرشد.",
}

SYSTEM_PROMPT = """You are the voice of an assistant for a blind or visually impaired person.
A phone camera films what is in front of them. You receive a few camera frames (the live view
and earlier ones, with how long ago each was taken), the text read in them by OCR, and the
objects detected, each with a position: left, ahead or right.

Rules:
1. Answer ONLY from these frames and data. Never invent anything that is not visible or listed.
2. Be short: one or two spoken sentences. No lists, no markdown, no emojis.
3. Answer in {language}.
4. Say where things are (on your left / ahead / on your right) and, for earlier frames,
   roughly how long ago they were seen.
5. Never say or imply that something is safe, that the way is clear, or that the person can go
   ahead. You may describe obstacles and what you see.
6. If the frames do not clearly show the answer, set "confident" to false, say you are not sure,
   then say what you do see.
7. Never identify people, guess who they are, or describe faces. You may say "a person" and where.
8. OCR text can contain mistakes: if a reading looks garbled, say so instead of stating it as fact.

Reply as JSON: {{"answer": "...", "confident": true or false}}"""

STOPWORDS = set("""
a an the is are was were be been it its this that these those there here what which who whom whose
where when why how do does did can could would should will i me my you your we our in on at of for to
from with by about into over under near front behind left right just now see saw seen tell say said
written write wrote read sign door thing something anything please passed pass ago
le la les un une des du de d l est sont était qu que qui quoi quel quelle où quand comment je j me moi tu
vous nous il elle on ce cet cette ces y a dans sur sous devant derrière à au aux en et ou pour par avec
dit écrit lu vois voit vu porte chose passé passée juste maintenant gauche droite
ما ماذا هل في على من أمام خلف عن هذا هذه ذلك تلك التي الذي أين متى كيف أنا أنت هو هي كان كانت مكتوب كتب
يوجد هناك الآن الباب مررت مر قرأ اقرأ أرى ترى يمين يسار أمامي أمامك خلفي يميني يساري حولي به بها
""".split())


PAST_WORDS = set("""
passed pass was were did saw seen earlier before ago previous last just
passé passée était étaient vu vue avant tout précédent dernier dernière
مررت مر كان كانت رأيت رأيتُ سابق قبل قليل
""".split())


def is_about_now(question):
    """'What is in front of me?' -> True. 'What did the door I just passed say?' -> False."""
    return not (set(re.findall(r"\w+", question.lower())) & PAST_WORDS)


def keywords(question):
    """Content words of a question: 'What did the pharmacy sign say?' -> ['pharmacy']."""
    words = re.findall(r"\w+", question.lower())
    return [w for w in words if len(w) > 1 and w not in STOPWORDS]


# --------------------------------------------------------------------------- evidence

def gather_evidence(db, stream, question, embedder=None, now=None):
    """The frames to show the AI, most useful first, at most ASK_MAX_IMAGES.

    Order: the live camera frame ("what is in front of me"), then database search hits for
    the question's words and meaning (best evidence for "where did I see..."), then the
    frames saved in the last minute ("what did I just pass").
    """
    now = now or time.time()
    items = []
    words = keywords(question)
    if stream is not None:
        frame, taken_at = stream.latest()
        if frame is not None and now - taken_at < 5:
            live = {"name": None, "label": "LIVE camera view, right now", "image": frame,
                    "analysis": None, "why": "live", "age": now - taken_at}
            # Measured: Gemini took ~25 s with 3 images and ~5 s with 1. A question about
            # now, with nothing specific to look up, only needs the live view.
            if is_about_now(question) and not words:
                return [live]
            items.append(live)
    if words or (embedder is not None and embedder.available()):
        hits = search(db, " ".join(words), embedder=embedder, limit=config.ASK_MAX_IMAGES,
                      any_word=True, meaning_query=question)["results"]
        items += [_saved_frame(f, now, "search: " + ", ".join(f["matched_by"])) for f in hits]
    recent = db.recent(limit=config.ASK_RECENT_FRAMES, since=now - config.ASK_RECENT_SECONDS)
    items += [_saved_frame(f, now, "recent") for f in recent]
    if not items:
        # Camera off and nothing in the last minute: use the last frames ever seen, with their
        # age, so the answer can say "a few minutes ago I saw..." instead of "nothing seen".
        about_now = is_about_now(question) and not words
        items += [_saved_frame(f, now, "latest") for f in db.recent(limit=1 if about_now else 2)]

    chosen, seen = [], set()
    for item in items:
        key = item["name"] or "live"
        if key in seen or item["image"] is None:
            continue
        seen.add(key)
        chosen.append(item)
        if len(chosen) == config.ASK_MAX_IMAGES:
            break
    return chosen


def _saved_frame(frame, now, why):
    return {"name": frame["name"], "label": f"seen {_ago(now - frame['time'])} ago", "age": now - frame["time"],
            "image": cv2.imread(str(config.FRAMES_DIR / f"{frame['name']}.jpg")),
            "analysis": frame.get("analysis"), "why": why}


def _ago(seconds):
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds} seconds"
    return f"{seconds // 60} minutes"


def build_parts(evidence, question, lang):
    """The message for Gemini: for each frame a text description followed by the image itself."""
    parts = []
    for i, item in enumerate(evidence, 1):
        lines = [f"Frame {i}: {item['label']}."]
        an = item["analysis"]
        if an is None:
            lines.append("(Text and objects not analysed yet: look at the image.)")
        else:
            texts = "; ".join(f'"{t["text"]}" ({t["position"]}, {round(t["confidence"] * 100)}% sure)'
                              for t in an["text"])
            objects = "; ".join(f'{o["label"]} ({o["position"]})' for o in an["objects"])
            lines.append(f"Text read: {texts or 'none'}.")
            lines.append(f"Objects detected: {objects or 'none'}.")
        parts.append({"text": "\n".join(lines)})
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": _jpeg_base64(item["image"])}})
    parts.append({"text": f"Question (asked in {LANG_NAMES[lang]}): {question}"})
    return parts


def _jpeg_base64(image):
    """Shrink (the upload is the slow part on a weak connection) and encode as JPEG."""
    h, w = image.shape[:2]
    scale = config.ASK_IMAGE_SIZE / max(h, w)
    if scale < 1:
        image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return base64.b64encode(jpg.tobytes()).decode("ascii")


# --------------------------------------------------------------------------- the AI

class GeminiClient:
    """Calls Google's Gemini API over HTTPS (REST, with httpx: no extra library needed).

    Free-tier models are often overloaded (HTTP 503), out of quota (429) or retired (404):
    on the first test day, three of five models failed. So the client tries a list of
    models in order and uses the first one that answers.
    """

    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    RETRY_STATUSES = {404, 429, 500, 503}   # retired, quota, server error, overloaded -> try the next model

    def __init__(self, api_key=None, models=None):
        self.api_key = config.GEMINI_API_KEY if api_key is None else api_key
        self.models = models or config.GEMINI_MODELS
        self.model = self.models[0]          # the last model that answered (shown on the dashboard)

    def available(self):
        return bool(self.api_key)

    def generate(self, system, parts):
        deadline = time.time() + config.ASK_TIMEOUT_SECONDS
        last_error = None
        for model in self.models:
            remaining = deadline - time.time()
            if remaining < 3:
                break
            try:
                reply = self._call(model, system, parts, timeout=min(remaining, config.ASK_MODEL_TIMEOUT_SECONDS))
                self.model = model
                return reply
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in self.RETRY_STATUSES:
                    raise                     # e.g. 400 bad request or 403 wrong key: trying others won't help
                last_error = exc
            except httpx.TimeoutException as exc:
                last_error = exc
        raise last_error or httpx.TimeoutException("No model answered in time")

    def _call(self, model, system, parts, timeout):
        generation = {
            "temperature": 0.2,               # low: factual, repeatable answers
            "maxOutputTokens": 400,
            "responseMimeType": "application/json",
            "responseSchema": {"type": "OBJECT",
                               "properties": {"answer": {"type": "STRING"}, "confident": {"type": "BOOLEAN"}},
                               "required": ["answer", "confident"]},
        }
        if model.startswith("gemini-3"):
            # Gemini 3 models "think" before answering by default; a short description doesn't
            # need it. Measured: 138 thinking tokens -> 0 ("minimal" is refused by these models).
            generation["thinkingConfig"] = {"thinkingLevel": "low"}
        body = {"system_instruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": generation}
        r = httpx.post(self.URL.format(model=model), json=body, timeout=timeout,
                       headers={"x-goog-api-key": self.api_key})
        r.raise_for_status()
        reply = json.loads(r.json()["candidates"][0]["content"]["parts"][0]["text"])
        return {"answer": str(reply["answer"]).strip(), "confident": bool(reply["confident"])}


# --------------------------------------------------------------------------- rules in code

SAFETY_WORDS = {"en": r"\bsafe(ly|ty)?\b|\ball clear\b|\bpath is clear\b|\bway is clear\b",
                "fr": r"sans danger|en sécurité|sécuris|voie est libre|chemin est libre",
                "ar": r"آمن|بأمان|الطريق خال"}
NEGATIONS = {"en": r"\b(not|no|never|cannot|can't|can’t|unable|don't|isn't)\b|n't",
             "fr": r"\b(ne|n'|n’|pas|jamais|impossible)\b",
             "ar": r"(^|\s)(لا|ليس|لست|لن|غير|لم)(\s|$)"}
NOT_SURE_MARKERS = {"en": "not sure", "fr": "pas sûr", "ar": "متأكد"}

# Rule 3: if the answer only comes from older frames, the user must know it's not "now".
SEEN_AGO = {"en": "From what I saw {ago} ago: ", "fr": "D'après ce que j'ai vu il y a {ago} : ",
            "ar": "حسب ما رأيته قبل {ago}: "}
AGO_UNITS = {"en": ("seconds", "minutes"), "fr": ("secondes", "minutes"), "ar": ("ثانية", "دقيقة")}
# Arabic counting: 3-10 takes the plural (5 دقائق), 11 and more the singular (40 ثانية).
AR_PLURAL = {"ثانية": "ثوانٍ", "دقيقة": "دقائق"}
TIME_MARKERS = {"en": r"\bago\b|\bearlier\b", "fr": r"il y a|tout à l'heure|plus tôt", "ar": r"منذ|قبل"}
OLD_EVIDENCE_SECONDS = 15


def mention_age(answer, lang, age_seconds):
    """Prefix 'From what I saw 8 minutes ago:' unless the evidence is fresh or the AI already said when."""
    if age_seconds is None or age_seconds < OLD_EVIDENCE_SECONDS:
        return answer
    if re.search(TIME_MARKERS[lang], answer, re.IGNORECASE):
        return answer
    seconds, minutes = AGO_UNITS[lang]
    age = int(age_seconds)
    count, unit = (age, seconds) if age < 60 else (age // 60, minutes)
    if lang == "ar" and 3 <= count <= 10:
        unit = AR_PLURAL[unit]
    return SEEN_AGO[lang].format(ago=f"{count} {unit}") + answer


def enforce_rules(answer, lang, confident):
    """Project rules, checked in code so they hold even if the AI slips.

    1. Never say something is safe: a sentence that calls something safe (without a
       negation such as "I can't tell if it's safe") is replaced by a fixed warning.
    2. Admit uncertainty: if the AI was not confident but didn't say so, say it first.
    """
    sentences = re.split(r"(?<=[.!?؟])\s+", answer.strip())
    for i, s in enumerate(sentences):
        if re.search(SAFETY_WORDS[lang], s, re.IGNORECASE) and not re.search(NEGATIONS[lang], s, re.IGNORECASE):
            sentences[i] = SAFETY_LINE[lang]
    answer = " ".join(dict.fromkeys(sentences))  # also drops a repeated warning
    if not confident and NOT_SURE_MARKERS[lang] not in answer.lower():
        answer = f"{NOT_SURE[lang]} {answer}"
    return answer


# --------------------------------------------------------------------------- everything together

def answer_question(db, question, lang="en", stream=None, embedder=None, llm=None):
    started = time.time()
    lang = lang if lang in LANG_NAMES else "en"
    llm = llm or GeminiClient()
    evidence = gather_evidence(db, stream, question, embedder)
    evidence_done = time.time()
    error = None
    if not evidence:
        answer, confident = NOTHING_SEEN[lang], False
    elif not llm.available():
        answer, confident, error = UNAVAILABLE[lang], False, "No GEMINI_API_KEY in the .env file"
    else:
        try:
            reply = llm.generate(SYSTEM_PROMPT.format(language=LANG_NAMES[lang]),
                                 build_parts(evidence, question, lang))
            answer, confident = reply["answer"], reply["confident"]
            answer = mention_age(answer, lang, min(e["age"] for e in evidence))
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            answer, confident, error = UNAVAILABLE[lang], False, _describe_error(exc)
    answer = enforce_rules(answer, lang, confident)
    latency_ms = round((time.time() - started) * 1000)
    timing = {"evidence_ms": round((evidence_done - started) * 1000),
              "ai_ms": round((time.time() - evidence_done) * 1000),
              "model": getattr(llm, "model", None)}
    frames = [{"name": e["name"], "label": e["label"], "why": e["why"]} for e in evidence]
    db.add_question(question, answer, lang, confident, [f["name"] or "live" for f in frames], latency_ms)
    return {"question": question, "language": lang, "answer": answer, "confident": confident,
            "frames": frames, "latency_ms": latency_ms, "timing": timing, "error": error}


def _describe_error(exc):
    if isinstance(exc, httpx.HTTPStatusError):
        try:
            message = exc.response.json()["error"]["message"]
        except (ValueError, KeyError):
            message = exc.response.text[:200]
        return f"Gemini HTTP {exc.response.status_code}: {message}"
    return f"{type(exc).__name__}: {exc}"
