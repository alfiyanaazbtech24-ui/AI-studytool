
import random
import re

import llm
from nlp_engine import extract_keywords, sentences, stopwords_for, tokenize


class NeedsLLM(Exception):
    """Raised when a feature requires an LLM that is unavailable."""


# ============================================================
# COMMON HELPERS
# ============================================================

def _ai_available():
    """Safely check whether an LLM is configured."""
    try:
        return bool(llm.available())
    except Exception:
        return False


def _clean_text(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return ""
    return str(value).strip()


def _extract_items(data, *keys):
    """
    Normalize AI responses.

    Supports:
    - Direct JSON arrays
    - {"questions": [...]}
    - {"cards": [...]}
    - {"items": [...]}
    - Other objects containing one list
    """
    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        for key in keys:
            value = data.get(key)
            if isinstance(value, list):
                return value

        lists = [
            value for value in data.values()
            if isinstance(value, list)
        ]

        if len(lists) == 1:
            return lists[0]

    return []


def _lecture_text(lec):
    if not isinstance(lec, dict):
        return ""

    return _clean_text(lec.get("transcript"))


def _lecture_sentences(lec):
    return [
        s.strip()
        for s in sentences(_lecture_text(lec))
        if len(tokenize(s)) >= 4
    ]


def _unique(items):
    result = []
    seen = set()

    for item in items:
        value = _clean_text(item)

        if not value:
            continue

        key = value.lower()

        if key not in seen:
            seen.add(key)
            result.append(value)

    return result


# ============================================================
# QUIZ GENERATION
# ============================================================

def _normalize_answer(answer, options):
    """Convert different AI answer formats into an option index."""

    if isinstance(answer, bool):
        return None

    if isinstance(answer, int):
        return answer if 0 <= answer < len(options) else None

    if isinstance(answer, float):
        return int(answer) if answer.is_integer() and 0 <= answer < len(options) else None

    if isinstance(answer, str):
        answer = answer.strip()

        # Numeric answer
        if answer.isdigit():
            index = int(answer)
            return index if 0 <= index < len(options) else None

        # Letter answer: A, B, C, D
        letter_match = re.fullmatch(r"[A-Fa-f]", answer)

        if letter_match:
            index = ord(answer.upper()) - ord("A")
            return index if index < len(options) else None

        # Answer text
        for i, option in enumerate(options):
            if answer.lower() == option.lower():
                return i

    return None


def _valid_quiz(items, expected=5):
    """Validate and normalize AI-generated quiz questions."""

    valid = []
    seen = set()

    for q in items if isinstance(items, list) else []:
        if not isinstance(q, dict):
            continue

        question = _clean_text(
            q.get("question") or q.get("q")
        )

        options = q.get("options") or q.get("choices")

        if not question or not isinstance(options, list):
            continue

        options = _unique(options)

        if not 2 <= len(options) <= 6:
            continue

        answer = q.get(
            "answer_index",
            q.get(
                "correct_index",
                q.get("correct_answer", q.get("answer"))
            )
        )

        answer_index = _normalize_answer(answer, options)

        if answer_index is None:
            continue

        key = question.lower()

        if key in seen:
            continue

        seen.add(key)

        valid.append({
            "question": question,
            "options": options,
            "answer_index": answer_index,
            "explanation": _clean_text(q.get("explanation"))
        })

        if len(valid) >= expected:
            break

    return valid


def make_quiz(lec, n=5):
    """
    Generate a quiz using AI first.
    Automatically falls back to offline generation if AI fails.
    """

    n = max(1, min(int(n), 20))

    if not _lecture_text(lec):
        raise ValueError("Lecture transcript is empty. Add lecture content first.")

    if _ai_available():
        try:
            data = llm.complete_json(
                "You are an expert educational quiz generator. " + _language_rule(lec) +
                "Create accurate multiple-choice questions using only "
                "the supplied lecture. Return valid JSON.",

                f"""
Generate exactly {n} multiple-choice questions.

Return ONLY a JSON array:

[
  {{
    "question": "What is the main purpose of ...?",
    "options": [
      "First option",
      "Second option",
      "Third option",
      "Fourth option"
    ],
    "answer_index": 0,
    "explanation": "Explain why this answer is correct."
  }}
]

STRICT RULES:
- Generate exactly {n} questions.
- Every question must have exactly 4 options.
- answer_index must be an integer between 0 and 3.
- Only one answer can be correct.
- Questions must be based on the lecture.
- Do not repeat questions.
- Do not return Markdown.
- Return valid JSON only.

LECTURE:
{_lecture_text(lec)[:12000]}
""",
                max_tokens=4000
            )

            items = _extract_items(
                data, "questions", "quiz", "items"
            )

            valid = _valid_quiz(items, n)

            if len(valid) == n:
                return valid

        except Exception as exc:
            print("AI quiz generation failed:", exc)

    # Always try offline generation after AI failure.
    try:
        return _offline_quiz(lec, n)
    except Exception as exc:
        raise ValueError(
            f"Quiz generation failed. Please add more lecture content. {exc}"
        ) from exc


def _offline_quiz(lec, n=5):
    """
    Build questions using actual lecture sentences,
    definitions and keywords.
    """

    rnd = random.Random(str(lec.get("id", "lecture")))

    definitions = lec.get("definitions") or []
    keywords = lec.get("keywords") or []
    pool = _lecture_sentences(lec)

    if len(pool) < 2:
        raise ValueError(
            "At least two meaningful lecture sentences are required."
        )

    questions = []
    used = set()

    # --------------------------------------------------------
    # 1. Definition-based questions
    # --------------------------------------------------------

    for definition in definitions:
        if len(questions) >= n:
            break

        if not isinstance(definition, dict):
            continue

        term = _clean_text(definition.get("term"))
        meaning = _clean_text(definition.get("definition"))

        if not term or not meaning:
            continue

        distractors = [
            _clean_text(d.get("definition"))
            for d in definitions
            if isinstance(d, dict)
            and d is not definition
            and _clean_text(d.get("definition"))
        ]

        distractors = _unique(distractors)

        if len(distractors) < 3:
            continue

        options = rnd.sample(distractors, 3) + [meaning]
        options = _unique(options)

        if len(options) != 4:
            continue

        rnd.shuffle(options)

        questions.append({
            "question": f"What is the meaning of '{term}'?",
            "options": options,
            "answer_index": options.index(meaning),
            "explanation": f"{term}: {meaning}"
        })

    # --------------------------------------------------------
    # 2. Keyword-based fill-in-the-blank questions
    # --------------------------------------------------------

    for sentence in pool:
        if len(questions) >= n:
            break

        for keyword in keywords:
            keyword = _clean_text(keyword)

            if not keyword or keyword.lower() in used:
                continue

            pattern = re.compile(
                r"(?<!\w)" + re.escape(keyword) + r"(?!\w)",
                re.IGNORECASE
            )

            if not pattern.search(sentence):
                continue

            distractors = [
                _clean_text(k)
                for k in keywords
                if _clean_text(k).lower() != keyword.lower()
            ]

            distractors = _unique(distractors)

            if len(distractors) < 3:
                continue

            distractors.sort(
                key=lambda x: abs(len(x) - len(keyword))
            )

            options = distractors[:3] + [keyword]
            options = _unique(options)

            if len(options) != 4:
                continue

            rnd.shuffle(options)

            questions.append({
                "question": (
                    "Fill in the blank: "
                    + pattern.sub("________", sentence, count=1)
                ),
                "options": options,
                "answer_index": options.index(keyword),
                "explanation": sentence
            })

            used.add(keyword.lower())
            break

    # --------------------------------------------------------
    # 3. Sentence comprehension questions
    # --------------------------------------------------------

    remaining = [
        s for s in pool
        if s.lower() not in used
    ]

    rnd.shuffle(remaining)

    for correct_sentence in remaining:
        if len(questions) >= n:
            break

        distractors = [
            s for s in pool
            if s.lower() != correct_sentence.lower()
        ]

        distractors = _unique(distractors)

        if len(distractors) < 3:
            continue

        options = rnd.sample(distractors, 3) + [correct_sentence]
        rnd.shuffle(options)

        questions.append({
            "question": "Which statement is supported by the lecture?",
            "options": options,
            "answer_index": options.index(correct_sentence),
            "explanation": correct_sentence
        })

    if len(questions) < n:
        raise ValueError(
            f"Not enough distinct lecture content to generate {n} questions. "
            f"Only {len(questions)} could be generated."
        )

    rnd.shuffle(questions)

    return questions[:n]


# ============================================================
# FLASHCARD GENERATION
# ============================================================

KINDS = (
    "overview",
    "concept",
    "terms",
    "example",
    "pitfall",
    "recap"
)


def _valid_deck(items, expected=7):
    valid = []
    seen = set()

    for card in items if isinstance(items, list) else []:
        if not isinstance(card, dict):
            continue

        title = _clean_text(card.get("title"))

        raw_points = card.get("points") or []

        if not isinstance(raw_points, list):
            continue

        points = _unique(raw_points)[:5]

        if not title or not points:
            continue

        if title.lower() in seen:
            continue

        seen.add(title.lower())

        kind = _clean_text(card.get("kind")).lower()

        if kind not in KINDS:
            kind = "concept"

        valid.append({
            "kind": kind,
            "title": title,
            "cue": _clean_text(card.get("cue")),
            "points": points,
            "trick": _clean_text(card.get("trick")) or None
        })

        if len(valid) >= expected:
            break

    return valid


def make_flashcards(lec, n=7):
    """Generate a revision deck with automatic offline fallback."""

    n = max(3, min(int(n), 15))

    if not _lecture_text(lec):
        raise ValueError("Lecture transcript is empty.")

    if _ai_available():
        try:
            data = llm.complete_json(
                 "You are an expert study-card creator. " + _language_rule(lec) +
                "Create useful revision cards using only lecture content.",

                f"""
Generate exactly {n} revision cards.

Return ONLY a JSON array:

[
  {{
    "kind": "overview",
    "title": "The big picture",
    "cue": "What is the main idea?",
    "points": [
      "First important point",
      "Second important point"
    ],
    "trick": "A useful memory trick"
  }}
]

Rules:
- Exactly {n} cards.
- First card: overview.
- Include core concepts and important terms.
- Include an example when possible.
- Include common mistakes or exam traps.
- Last card: recap.
- Each card must have 2 to 4 short points.
- Keep titles short.
- Do not invent lecture facts.
- Return valid JSON only.

LECTURE:
{_lecture_text(lec)[:12000]}
""",
                max_tokens=4000
            )

            items = _extract_items(
                data, "cards", "flashcards", "items"
            )

            valid = _valid_deck(items, n)

            if len(valid) >= 3:
                return valid

        except Exception as exc:
            print("AI flashcard generation failed:", exc)

    try:
        return _offline_deck(lec, n)
    except Exception as exc:
        raise ValueError(
            f"Flashcard generation failed: {exc}"
        ) from exc


def _offline_deck(lec, n=7):
    summary = lec.get("summary") or []
    definitions = lec.get("definitions") or []
    keywords = lec.get("keywords") or []
    pool = _lecture_sentences(lec)

    if not summary:
        summary = pool[:5]

    cards = []

    # Overview
    if summary:
        cards.append({
            "kind": "overview",
            "title": "The big picture",
            "cue": "What is the lecture mainly about?",
            "points": summary[:2],
            "trick": None
        })

    # Core concepts
    concept_points = summary[2:] or pool[2:8]

    for i in range(0, len(concept_points), 2):
        points = concept_points[i:i + 2]

        if not points:
            continue

        cards.append({
            "kind": "concept",
            "title": f"Core idea {i // 2 + 1}",
            "cue": "Explain this idea in your own words.",
            "points": points,
            "trick": None
        })

    # Key terms
    term_points = []

    for definition in definitions:
        if isinstance(definition, dict):
            term = _clean_text(definition.get("term"))
            meaning = _clean_text(definition.get("definition"))

            if term and meaning:
                term_points.append(f"{term}: {meaning[:180]}")

    if not term_points:
        term_points = keywords[:5]

    if term_points:
        cards.append({
            "kind": "terms",
            "title": "Important terms",
            "cue": "Can you define these without looking?",
            "points": term_points[:5],
            "trick": None
        })

    # Example
    example = next(
        (
            s for s in pool
            if re.search(
                r"for example|for instance|such as|e\.g\.",
                s,
                re.IGNORECASE
            )
        ),
        None
    )

    if example:
        cards.append({
            "kind": "example",
            "title": "Example to remember",
            "cue": "Where can this idea be applied?",
            "points": [example[:250]],
            "trick": None
        })

    # Pitfall
    pitfall = next(
        (
            s for s in pool
            if re.search(
                r"however|although|but|avoid|mistake|incorrect|not to",
                s,
                re.IGNORECASE
            )
        ),
        None
    )

    if pitfall:
        cards.append({
            "kind": "pitfall",
            "title": "Common mistake",
            "cue": "What should you be careful about?",
            "points": [pitfall[:250]],
            "trick": None
        })

    # Recap
    if keywords or summary:
        top = keywords[:5] or summary[:4]

        acronym = "".join(
            word[0].upper()
            for word in top
            if word and word[0].isalpha()
        )

        cards.append({
            "kind": "recap",
            "title": "Final recap",
            "cue": "What are the most important things to remember?",
            "points": top,
            "trick": (
                f"Memory hook: {acronym} = {', '.join(top)}"
                if len(acronym) >= 3 else None
            )
        })

    if len(cards) < 3:
        raise ValueError(
            "Not enough lecture content for flashcards. "
            "Add more lecture text and try again."
        )

    # Keep overview and recap when trimming.
    while len(cards) > n:
        index = len(cards) // 2

        if cards[index]["kind"] in ("overview", "recap"):
            index += 1

        if index >= len(cards) - 1:
            index = len(cards) - 2

        cards.pop(index)

    return cards


# ============================================================
# PODCAST GENERATION
# ============================================================

def make_podcast(lec, length="short"):
    """
    Generate a two-speaker podcast.
    Uses offline generation if the AI fails.
    """

    if not _lecture_text(lec):
        raise ValueError("Lecture transcript is empty.")

    turns_wanted = 8 if length == "short" else 14

    if _ai_available():
        try:
            data = llm.complete_json(
                 "You write friendly educational podcasts " + _language_rule(lec) +
                "between two speakers. Stay faithful to the lecture.",

                f"""
Create a two-person study podcast with approximately
{turns_wanted} dialogue turns.

Return ONLY a JSON array:

[
  {{
    "speaker": 1,
    "text": "What is the first important idea?"
  }},
  {{
    "speaker": 2,
    "text": "The first important idea is..."
  }}
]

Rules:
- Use speaker 1 and speaker 2.
- Speaker 1 asks questions.
- Speaker 2 explains concepts.
- Each turn should contain one or two sentences.
- Explain important terms and examples.
- Keep the conversation natural.
- Do not invent facts.
- Return valid JSON only.

LECTURE:
{_lecture_text(lec)[:12000]}
""",
                max_tokens=3500
            )

            items = _extract_items(
                data,
                "turns",
                "script",
                "conversation",
                "podcast",
                "items"
            )

            valid = []

            for turn in items:
                if not isinstance(turn, dict):
                    continue

                content = _clean_text(
                    turn.get("text") or turn.get("content")
                )

                if not content:
                    continue

                speaker = turn.get("speaker", 1)

                try:
                    speaker = int(speaker)
                except (TypeError, ValueError):
                    speaker = 1

                valid.append({
                    "speaker": 2 if speaker == 2 else 1,
                    "text": content
                })

            if len(valid) >= 4:
                return valid[:turns_wanted]

        except Exception as exc:
            print("AI podcast generation failed:", exc)

    try:
        return _offline_podcast(lec, turns_wanted)
    except Exception as exc:
        raise ValueError(
            f"Podcast generation failed: {exc}"
        ) from exc


def _offline_podcast(lec, turns_wanted=8):
    summary = lec.get("summary") or []
    definitions = lec.get("definitions") or []
    keywords = lec.get("keywords") or []

    if not summary:
        summary = _lecture_sentences(lec)[:6]

    turns = [
        {
            "speaker": 1,
            "text": f"Welcome back! Today we are learning about {lec.get('title', 'this topic')}."
        },
        {
            "speaker": 2,
            "text": "Great! Let's break the topic into simple ideas and understand them one by one."
        }
    ]

    prompts = [
        "What is the next important idea?",
        "Can you explain that in simpler words?",
        "Why is this concept important?",
        "Can you give us another important point?",
        "What should students remember?"
    ]

    for i, point in enumerate(summary[:6]):
        turns.append({
            "speaker": 1,
            "text": prompts[i % len(prompts)]
        })

        turns.append({
            "speaker": 2,
            "text": _clean_text(point)
        })

    for definition in definitions[:3]:
        if not isinstance(definition, dict):
            continue

        term = _clean_text(definition.get("term"))
        meaning = _clean_text(definition.get("definition"))

        if not term or not meaning:
            continue

        turns.append({
            "speaker": 1,
            "text": f"What does {term} mean?"
        })

        turns.append({
            "speaker": 2,
            "text": meaning
        })

    if keywords:
        turns.append({
            "speaker": 1,
            "text": "Which keywords should students remember?"
        })

        turns.append({
            "speaker": 2,
            "text": "The important terms are: " + ", ".join(keywords[:6]) + "."
        })

    turns.append({
        "speaker": 1,
        "text": "That was helpful! Let's quickly recap what we learned."
    })

    turns.append({
        "speaker": 2,
        "text": (
            "Remember the main concepts, understand the key terms, "
            "and practise with your quiz and flashcards."
        )
    })

    turns.append({
        "speaker": 1,
        "text": "That's a wrap! Thanks for listening."
    })

    # Keep the conversation balanced and within the requested length.
    if len(turns) > turns_wanted:
        turns = turns[:turns_wanted - 1] + [turns[-1]]

    return turns


# ============================================================
# STUDY CHAT
# ============================================================

def chat_reply(message, lec, history):
    message = _clean_text(message)

    if not message:
        return "Please enter a question."

    if _ai_available():
        system = (
            "You are a patient and helpful study assistant. " + _language_rule(lec or {}) +
            "Answer in the language used by the student. "
            "Keep explanations simple, clear and accurate."
        )

        if lec:
            system += (
                "\nBase answers on the lecture transcript. "
                "If the lecture does not cover something, "
                "clearly identify any additional general knowledge.\n\n"
                f"LECTURE: {lec.get('title', 'Lecture')}\n"
                f"{_lecture_text(lec)[:12000]}"
            )

        messages = []

        for item in (history or [])[-10:]:
            if not isinstance(item, dict):
                continue

            role = item.get("role")
            content = _clean_text(item.get("content"))

            if role in ("user", "assistant") and content:
                messages.append({
                    "role": role,
                    "content": content
                })

        if (
            not messages
            or messages[-1]["role"] != "user"
            or messages[-1]["content"] != message
        ):
            messages.append({
                "role": "user",
                "content": message
            })

        try:
            answer = llm.complete(system, messages, 1200)

            if answer and str(answer).strip():
                return str(answer).strip()

        except Exception as exc:
            print("AI chat failed:", exc)

    return _offline_chat(message, lec)


def _offline_chat(message, lec):
    if not lec:
        return (
            "Open a lecture first so I can answer from its content. "
            "For general AI-powered questions, configure your LLM."
        )

    if re.search(r"exam|question|quiz|test me", message, re.I):
        try:
            questions = _offline_quiz(lec, 3)

            return "\n\n".join(
                f"{i}. {q['question']}\n"
                f"Answer: {q['options'][q['answer_index']]}"
                for i, q in enumerate(questions, 1)
            )

        except ValueError as exc:
            return str(exc)

    summary = lec.get("summary") or []
    keywords = lec.get("keywords") or []

    if re.search(
        r"revise|important|focus|priority|remember",
        message,
        re.I
    ):
        return (
            "Important terms:\n"
            + ", ".join(keywords[:6])
            + "\n\nLecture summary:\n"
            + "\n".join("• " + s for s in summary[:4])
        )

    if re.search(
        r"simpl|easier|eli5|short version|tl;?dr",
        message,
        re.I
    ):
        return (
            "Here is the simple version:\n"
            + "\n".join("• " + s for s in summary[:4])
        )

    stop = stopwords_for(lec.get("language") or "en")

    query_words = {
        word.lower()
        for word in tokenize(message)
        if word.lower() not in stop
    }

    scored = []

    for sentence in _lecture_sentences(lec):
        words = {
            word.lower()
            for word in tokenize(sentence)
        }

        hits = len(query_words & words)

        if hits:
            score = hits / (len(words) ** 0.3)
            scored.append((score, sentence))

    if not scored:
        return (
            "I couldn't find this information in the lecture. "
            "Try asking about one of the lecture's keywords."
        )

    best = [
        sentence
        for _, sentence in sorted(
            scored,
            key=lambda item: item[0],
            reverse=True
        )[:3]
    ]

    return (
        "Here is what your lecture says:\n\n"
        + "\n\n".join("• " + s for s in best)
    )


# ============================================================
# DETAILED NOTES
# ============================================================

def _chunks(text, size=9000, limit=6):
    output = []
    current = ""

    for sentence in re.split(
        r"(?<=[.!?।॥])\s+|\n+",
        text
    ):
        if len(current) + len(sentence) > size and current:
            output.append(current.strip())
            current = ""

        current += sentence + " "

    if current.strip():
        output.append(current.strip())

    return output[:limit]


def _valid_notes(data):
    if not isinstance(data, dict):
        return [], [], []

    sections = []

    for section in data.get("sections") or []:
        if not isinstance(section, dict):
            continue

        heading = _clean_text(section.get("heading"))
        explanation = _clean_text(section.get("explanation"))

        points = _unique(section.get("points") or [])

        if heading and (explanation or points):
            sections.append({
                "heading": heading,
                "explanation": explanation,
                "points": points,
                "example": _clean_text(section.get("example"))
            })

    terms = []

    for term in data.get("key_terms") or []:
        if not isinstance(term, dict):
            continue

        name = _clean_text(term.get("term"))
        definition = _clean_text(term.get("definition"))

        if name and definition:
            terms.append({
                "term": name,
                "definition": definition
            })

    takeaways = _unique(data.get("takeaways") or [])

    return sections, terms, takeaways


def make_notes(lec):
    """Generate complete, structured study notes."""

    transcript = _lecture_text(lec)

    if not transcript:
        raise ValueError("Lecture transcript is empty.")

    if _ai_available():
        try:
            sections = []
            terms = []
            takeaways = []

            for part in _chunks(transcript):
                data = llm.complete_json(
                    "You are an expert educational note writer. " + _language_rule(lec) +
                    "Create detailed notes without losing important information.",

                    f"""
Return valid JSON with these keys:

{{
  "sections": [
    {{
      "heading": "Topic heading",
      "explanation": "Detailed explanation",
      "points": ["Important point 1", "Important point 2"],
      "example": "Example or empty string"
    }}
  ],
  "key_terms": [
    {{
      "term": "Important term",
      "definition": "Definition"
    }}
  ],
  "takeaways": [
    "Important exam point"
  ]
}}

Rules:
- Preserve all important lecture information.
- Explain concepts clearly.
- Include names, numbers, steps and examples.
- Do not invent information.
- Return JSON only.

LECTURE:
{part}
""",
                    6000
                )

                s, t, k = _valid_notes(data)

                sections.extend(s)
                terms.extend(t)
                takeaways.extend(k)

            if sections:
                unique_terms = []
                seen = set()

                for term in terms:
                    key = term["term"].lower()

                    if key not in seen:
                        seen.add(key)
                        unique_terms.append(term)

                return {
                    "engine": "ai",
                    "sections": sections,
                    "key_terms": unique_terms,
                    "takeaways": _unique(takeaways)[:10]
                }

        except Exception as exc:
            print("AI notes generation failed:", exc)

    return _offline_notes(lec)


def _offline_notes(lec):
    pool = _lecture_sentences(lec)

    if len(pool) < 3:
        raise ValueError(
            "This lecture is too short for detailed notes."
        )

    sections = []

    for i in range(0, len(pool), 5):
        group = pool[i:i + 5]

        keywords = extract_keywords(
            " ".join(group),
            lec.get("language") or "en",
            2
        )

        heading = (
            " & ".join(k.title() for k in keywords)
            if keywords else f"Part {i // 5 + 1}"
        )

        sections.append({
            "heading": heading,
            "explanation": group[0],
            "points": group[1:],
            "example": ""
        })

    terms = []

    for definition in lec.get("definitions") or []:
        if isinstance(definition, dict):
            term = _clean_text(definition.get("term"))
            meaning = _clean_text(definition.get("definition"))

            if term and meaning:
                terms.append({
                    "term": term,
                    "definition": meaning
                })

    for keyword in lec.get("keywords") or []:
        if len(terms) >= 12:
            break

        if any(
            item["term"].lower() == keyword.lower()
            for item in terms
        ):
            continue

        pattern = re.compile(
            r"(?<!\w)" + re.escape(keyword) + r"(?!\w)",
            re.I
        )

        match = next(
            (s for s in pool if pattern.search(s)),
            None
        )

        if match:
            terms.append({
                "term": keyword,
                "definition": match
            })

    return {
        "engine": "offline",
        "sections": sections,
        "key_terms": terms,
        "takeaways": (lec.get("summary") or [])[:5]
    }


# ============================================================
# STORY GENERATION
# ============================================================

STYLES = {"tea", "universe"}

LANG_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "kn": "Kannada"
}


def _podcast_text(lec):
    turns = lec.get("podcast") or []

    return "\n".join(
        f"Speaker {turn.get('speaker', 1)}: {turn.get('text', '')}"
        for turn in turns
        if isinstance(turn, dict)
    )


def make_story(lec, style="tea", universe="", language="same"):
    """Retell lecture concepts as a memorable story."""

    if style not in STYLES:
        raise ValueError("Unknown story style.")

    universe = _clean_text(universe)[:80]

    if style == "universe" and not universe:
        raise ValueError("Enter a movie or series for the story world.")

    if not _lecture_text(lec):
        raise ValueError("Lecture transcript is empty.")

    lang = (
        LANG_NAMES.get(language)
        or (language if language and language != "same" else None)
        or LANG_NAMES.get(lec.get("language") or "en", "English")
    )

    if not _ai_available():
        if style == "universe":
            raise NeedsLLM(
                "Movie and series stories require an AI model. "
                "Configure your LLM or try the tea-time story."
            )

        return _offline_tea_story(lec)

    if style == "tea":
        setting = (
            "a cosy chai conversation between two friends. "
            "Use everyday examples from home, family, kitchens and streets."
        )
    else:
        setting = (
            f"the fictional world of {universe}. "
            "Use original scenes and analogies. "
            "Do not reproduce copyrighted dialogue or scripts."
        )

    prompt = f"""
Retell this lecture as a memorable educational story.

Setting:
{setting}

Language: {lang}

Create 4 to 6 scenes.

Every important lecture concept must be represented accurately.

Return valid JSON:

{{
  "title": "Story title",
  "scenes": [
    {{
      "heading": "Scene heading",
      "text": "Story scene"
    }}
  ],
  "remember": [
    {{
      "concept": "Real concept",
      "as_story": "Story analogy"
    }}
  ],
  "moral": "One-line recap"
}}

LECTURE:
{_lecture_text(lec)[:9000]}

PODCAST:
{_podcast_text(lec)[:4000]}
"""

    try:
        data = llm.complete_json(
            "You are an expert teacher who explains difficult topics through stories. " + _language_rule(lec),
            prompt,
            3500
        )

        if not isinstance(data, dict):
            raise ValueError("AI returned an invalid story format.")

        scenes = []

        for scene in data.get("scenes") or []:
            if not isinstance(scene, dict):
                continue

            heading = _clean_text(scene.get("heading"))
            content = _clean_text(scene.get("text"))

            if content:
                scenes.append({
                    "heading": heading or "Story scene",
                    "text": content
                })

        if not scenes:
            raise ValueError("The AI returned no story scenes.")

        remember = []

        for item in data.get("remember") or []:
            if not isinstance(item, dict):
                continue

            concept = _clean_text(item.get("concept"))
            analogy = _clean_text(item.get("as_story"))

            if concept and analogy:
                remember.append({
                    "concept": concept,
                    "as_story": analogy
                })

        return {
            "engine": "ai",
            "style": style,
            "universe": universe if style == "universe" else "",
            "language": language,
            "title": _clean_text(data.get("title")) or lec.get("title", "Study story"),
            "scenes": scenes,
            "remember": remember,
            "moral": _clean_text(data.get("moral"))
        }

    except Exception as exc:
        if style == "tea":
            print("AI story generation failed; using offline mode:", exc)
            return _offline_tea_story(lec)

        raise ValueError(
            f"Story generation failed: {exc}"
        ) from exc


def _offline_tea_story(lec):
    turns = lec.get("podcast") or []

    points = [
        _clean_text(turn.get("text"))
        for turn in turns
        if isinstance(turn, dict) and turn.get("speaker") == 2
    ]

    points = [
        point for point in points
        if len(point) > 25
    ]

    if not points:
        points = (lec.get("summary") or [])[:6]

    if not points:
        points = _lecture_sentences(lec)[:6]

    if not points:
        raise ValueError(
            "Not enough lecture content to create a story."
        )

    openers = [
        "Okay, tell me the first thing.",
        "Hmm, and then?",
        "Wait, what comes next?",
        "That makes sense. What else?",
        "Go on, my tea is still hot."
    ]

    scenes = [{
        "heading": "Two cups of chai",
        "text": (
            "It was a peaceful evening. Anu and Meera sat on the balcony "
            f"with two cups of tea. Anu said, "
            f"\"I have to study {lec.get('title', 'this topic')}, "
            "but I cannot remember it.\" "
            "Meera smiled and replied, \"Let's understand it together.\""
        )
    }]

    for i in range(0, len(points), 2):
        chunk = points[i:i + 2]

        dialogue = [
            f"Anu: {openers[(i // 2) % len(openers)]}"
        ]

        dialogue.extend(
            f"Meera: {point}"
            for point in chunk
        )

        scenes.append({
            "heading": f"Chai break {i // 2 + 1}",
            "text": "\n".join(dialogue)
        })

        if len(scenes) >= 6:
            break

    keywords = (lec.get("keywords") or [])[:5]

    return {
        "engine": "offline",
        "style": "tea",
        "universe": "",
        "language": "same",
        "title": f"{lec.get('title', 'Lecture')}, over chai",
        "scenes": scenes,
        "remember": [
            {
                "concept": keyword,
                "as_story": "A concept Meera explained during their chai conversation."
            }
            for keyword in keywords
        ],
        "moral": (
            "Remember the important concepts: "
            + ", ".join(keywords)
            if keywords
            else "Understand the topic and explain it to a friend."
        )
    }
