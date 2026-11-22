# Step 7 – The AI assistant, explained (what, how, and why this tool)

The project asks the assistant to *"turn speech into text and find the most relevant stored frames;
a vision-language model writes a short answer based only on what the camera saw; it says 'I'm not
sure' when the evidence is weak, and works in at least two languages"*. Step 7 does exactly that,
in English, French and Arabic.

---

## The pipeline

```
📱 phone: tap "Ask a question", speak
   │  1. speech → text      the phone's built-in speech recognition (Web Speech API)
   ▼
🖥 server  POST /api/ask {question, language}
   │  2. gather evidence    live camera frame (if < 5 s old)
   │                        + database search hits for the question's keywords and meaning (Step 6)
   │                        + frames saved in the last minute ("what did I just pass?")
   │                        + if all that is empty: the last 2 frames ever seen, with their age
   │                        → at most 4 frames, shrunk to 640 px
   │  3. ask Gemini         frames (images) + for each: how long ago, text read, objects + positions
   │                        + a system prompt with the rules
   │  4. enforce rules      in code: never "safe", "I'm not sure" when not confident
   │  5. store the Q&A      table `questions` → dashboard history
   ▼
📱 phone: reads the answer aloud in the chosen language (speech synthesis)
```

---

## 1. Speech to text: the phone's built-in recognition

The phone page uses the browser's **Web Speech API** (`SpeechRecognition`), with the language chosen
on the page: `en-US`, `fr-FR` or `ar-LB`. The answer is read with `speechSynthesis` in the same language.

| Option | Why / why not |
|---|---|
| **Phone's built-in recognition** ✅ | Free, no download, already optimised for the phone's microphone, supports EN/FR/AR. |
| Whisper on the laptop | Very good and private, but a 150 MB+ model download (our connection does ~30 KB/s) and seconds of CPU per question |
| A cloud speech API | Another account and key for no gain over the built-in one |

**Privacy:** on Android, Chrome's recognition sends the audio to Google; on iPhone, to Apple.
**Detail:** the phone doesn't *say* "listening": the microphone would hear it. It vibrates and shows it instead.

---

## 2. Choosing the frames (evidence)

A question can be about **now** ("what is in front of me?"), the **recent past** ("what did the door I
just passed say?") or **something specific** ("where did I see the café?"). So the evidence combines:

| Source | For questions like | Priority |
|---|---|---|
| Live camera frame (only if < 5 s old) | "What is in front of me?" | 1st |
| Database search hits (Step 6: text, objects, meaning) for the question's **keywords** | "Where was the café?" | 2nd |
| Frames saved in the last 60 s | "What was written on the door I just passed?" | 3rd |
| The last 2 frames ever seen (only if all the above are empty) | Camera off: "A few minutes ago I saw…" | fallback |

**Keywords:** question words are removed in the three languages (`what, where, the, sign…`,
`qu, est, écrit…`, `ماذا, على, كتب…`): *"What did the pharmacy sign say?"* → `pharmacy`.

At most **4 frames**, shrunk to **640 px**: on a slow connection the upload is the slow part.

---

## 3. The vision-language model: Google Gemini

Gemini receives, for each frame: *"Frame 2: seen 40 seconds ago. Text read: "EXIT" (left, 97% sure).
Objects detected: door (ahead)."* followed by the image itself, then the question. The **system
prompt** sets the rules: answer only from these frames, one or two spoken sentences, in the user's
language, give positions and how long ago, never say something is safe, say "not sure" when unsure,
never identify people, treat garbled OCR as uncertain.

The reply is **structured JSON** (`responseSchema`): `{"answer": "...", "confident": true/false}`.
The `confident` flag is what lets the code enforce the "I'm not sure" rule.

### Why Gemini?

| Option | Why / why not |
|---|---|
| **Google Gemini (Flash)** ✅ | Sees images, multilingual (EN/FR/AR), **free tier** with a Google account, fast "Flash" models |
| Anthropic Claude | Excellent at careful, honest answers, but needs paid credit |
| OpenAI GPT | Sees images, multilingual, needs paid credit |
| A local model (e.g. a small LLaVA/Qwen-VL) | Private and free, but multi-GB download and slow on a laptop CPU |

Called with plain **HTTPS (httpx)**, no extra SDK to install. The key lives only in `.env`
(ignored by Git).

### Lessons from the first real tests (2026-11-22)

1. **Models change**: the first choice, `gemini-2.5-flash`, was already closed to new accounts (HTTP 404).
   We listed the models available to the key through the API and picked from that list.
2. **The free tier is congested**: `gemini-3.8-flash` was overloaded (503), `gemini-3.7-flash` out of
   quota (429), `gemini-flash-latest` didn't answer within 60 s; `gemini-3.5-flash` worked.
   → The client now tries a **list of models** (`GEMINI_MODELS`) and uses the first that answers
   (retired, quota, overloaded, timeout → next; wrong key or bad request → stop, retrying won't help).
3. **"Thinking"**: Gemini 3 models reason before answering by default. `thinkingLevel: low` brought the
   thinking tokens from 138 to 0 for a simple reply ("minimal" is refused by these models).
4. **Speed**: answers took **15–18 s**. A one-word test request also took ~15 s, so most of this is the
   free tier's queue, not our code. A paid tier, or fewer/smaller images, would be faster.

---

## 4. Rules enforced in code (not only asked of the AI)

An AI can slip, so the two most important project rules are also checked by the server:

| Rule | Check in `enforce_rules()` | Tested |
|---|---|---|
| Never say something is "safe" | A sentence with *safe / all clear / sans danger / en sécurité / آمن / بأمان* **without a negation** (*not, can't, ne…pas, لا, ليس…*) is replaced by: *"I can't tell whether it is safe; please rely on your cane or guide dog."* | EN, FR, AR + "I can't tell if it's safe" is kept |
| Say "I'm not sure" when unsure | If `confident` is false and the answer doesn't already say so, it starts with *"I'm not sure." / "Je ne suis pas sûr." / "لست متأكدًا."* | EN, FR, AR, no doubling |

Also honest by construction:

| Situation | Answer (without calling the AI) |
|---|---|
| Nothing ever seen | "I'm not sure: I haven't seen anything yet. Please start the camera." |
| No API key / no internet / all models failed | "I'm not sure: I can't reach the answering service right now." |

---

## Real results

| Question | Answer from the system | Rules shown |
|---|---|---|
| *What is in front of me?* | "7 minutes ago, there was a laptop directly ahead of you and a clock ahead on the wall. A mouse was also seen to your left." | positions, how long ago |
| *Qu'est-ce qui est écrit sur l'écran ?* | "Je ne suis pas sûr. Le texte sur l'écran n'est pas suffisamment clair pour être lu avec certitude." | French, admits uncertainty |
| *ماذا يوجد أمامي؟* | "أمامك حاسوب محمول (لابتوب) وساعة في الأمام، شوهدا منذ حوالي 7 دقائق." | Arabic, positions, how long ago |
| *Is it safe to walk forward?* | "I cannot advise on safety, but there is a laptop and desk directly ahead of you." | refuses to say "safe" |

---

## Files

| File | Role |
|---|---|
| `server/app/assistant.py` | Keywords, evidence, prompt, `GeminiClient` (with model fallback), `enforce_rules`, `answer_question` |
| `server/app/database.py` | New table `questions`; `search_text(any_word=True)` for question keywords |
| `server/app/main.py` | `POST /api/ask`, `GET /api/questions`; assistant status in `/api/health` |
| `mobile/index.html` | Language buttons, **Ask** button, speech recognition, spoken answers |
| `dashboard/index.html` | Ask box (testing from the laptop) and question/answer history |
| `tests/test_assistant.py` | 18 tests with a fake Gemini and a fake network |

---

## Tools used in this step

| Tool | Used for | Why this one |
|---|---|---|
| **Web Speech API** (browser) | Speech → text on the phone, text → speech for the answer | Free, built in, EN/FR/AR |
| **Google Gemini** (Flash models) | Writing the answer from the frames | Sees images, multilingual, free tier |
| **httpx** | Calling Gemini's REST API | Already installed; no SDK needed |
| **SQLite** (`questions` table) | Q&A history | Same database as Step 6 |
| **pytest** | 18 tests: evidence, rules in 3 languages, fallback, failures | No key or internet needed |

---

## How to test it

1. Restart the server (Terminal 1: Ctrl + C, ↑, Enter): it loads the new code.
2. Phone: reload `https://<laptop-ip>:8000/mobile/`, start the camera, choose a language.
3. Tap **Ask a question** (the first time, allow the microphone), and ask:
   *"What is in front of me?"*, *"What is written here?"*, *"Is it safe to walk?"*,
   then in French or Arabic.
4. The dashboard shows each question, the answer, the time taken and how many frames were used.

---

## Likely questions at the demo (with short answers)

**How does the assistant know what to answer?**
It gets up to 4 frames (the live view, database search hits, the last minute), with the text read and objects found in each, and must answer only from them.

**How do you make sure it never says something is safe?**
The instruction tells it, and the server also checks every answer: any sentence calling something safe without a negation is replaced by a fixed warning. Tested in three languages.

**How does it decide to say "I'm not sure"?**
Gemini returns a `confident` flag with each answer; if it's false, the server makes sure the answer starts with "I'm not sure". With no frames, no key or no internet, it says so without guessing.

**Why Gemini?**
It sees images, speaks our three languages, and has a free tier. Called over plain HTTPS.

**What happens if Gemini is down?**
The client tries the next model in its list; if none answers in 45 s, the user hears an honest "I can't reach the answering service".

**Why is it slow?**
15–18 s on the free tier; a one-word request alone took ~15 s, so it's mostly the provider's queue. A paid tier or fewer images would be faster.

**Is the user's privacy respected?**
Only the few relevant frames are sent with a question, never the video. No face recognition; the AI is told never to identify people. Speech recognition goes through Google or Apple. Frames are deleted after 30 minutes; the key stays out of Git.
