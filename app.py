
# app.py
# Main Flask backend for StudySpace
# Supports text, audio, PDF, DOCX, lecture management and chat.

import os
import re
import tempfile
from pathlib import Path
from datetime import datetime, timezone

from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import database
import audio
import llm
import study_kit
import extract as document_extractor


# ==================================================
# 1. FLASK CONFIGURATION
# ==================================================

app = Flask(
    __name__,
    static_folder="static",
    static_url_path="/static"
)

app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024

ALLOWED_NOTE_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a"}

database.create_tables()


# ==================================================
# 2. TEXT PREPROCESSING
# ==================================================

def preprocess_text(text):
    if not isinstance(text, str):
        return ""

    return " ".join(text.split())


# ==================================================
# 3. SENTENCE SPLITTING
# ==================================================

def split_sentences(text):
    if not text or not text.strip():
        return []

    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text.strip())
        if sentence.strip()
    ]


# ==================================================
# 4. SUMMARY GENERATION
# ==================================================

def generate_summary(text, max_sentences=5):

    sentences = split_sentences(text)

    if not sentences:
        return ""

    if len(sentences) <= max_sentences:
        return " ".join(sentences)

    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            token_pattern=r"(?u)\b\w\w+\b"
        )

        matrix = vectorizer.fit_transform(sentences)

        scores = matrix.sum(axis=1).A1

        ranked = sorted(
            range(len(sentences)),
            key=lambda i: scores[i],
            reverse=True
        )

        selected = sorted(ranked[:max_sentences])

        return " ".join(sentences[i] for i in selected)

    except ValueError:
        return " ".join(sentences[:max_sentences])


# ==================================================
# 5. KEYWORD EXTRACTION
# ==================================================

def extract_keywords(text, top_n=10):

    if not text:
        return []

    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=500,
            token_pattern=r"(?u)\b\w\w+\b"
        )

        matrix = vectorizer.fit_transform([text.lower()])

        terms = vectorizer.get_feature_names_out()
        scores = matrix.toarray()[0]

        unwanted = {
            "like", "based", "using", "used", "use",
            "also", "one", "two", "many", "much",
            "make", "made", "get", "got", "new",
            "different", "example", "examples",
            "thing", "things", "way", "ways",
            "good", "great", "really", "often",
            "usually", "generally", "called",
            "including", "includes", "include"
        }

        candidates = []

        for term, score in zip(terms, scores):

            words = term.split()

            if any(word in unwanted for word in words):
                continue

            if score > 0:
                candidates.append((term, score))

        candidates.sort(
            key=lambda item: item[1],
            reverse=True
        )

        keywords = []

        for term, score in candidates:

            if len(term.split()) == 1 and any(
                term in phrase.split()
                for phrase in keywords
                if len(phrase.split()) == 2
            ):
                continue

            keywords.append(term)

            if len(keywords) >= top_n:
                break

        return keywords

    except ValueError:
        return []


# ==================================================
# 6. PDF EXTRACTION
# ==================================================

def extract_pdf_text(file_path):

    try:
        from pypdf import PdfReader

        reader = PdfReader(file_path)

        pages = []

        for page in reader.pages:
            page_text = page.extract_text() or ""

            if page_text.strip():
                pages.append(page_text)

        text = "\n".join(pages)

        if not text.strip():
            raise ValueError(
                "No readable text was found in the PDF. "
                "Scanned PDFs require OCR."
            )

        return text

    except ImportError:
        raise RuntimeError(
            "pypdf is not installed. Run pip install pypdf."
        )


# ==================================================
# 7. DOCX EXTRACTION
# ==================================================

def extract_docx_text(file_path):

    try:
        from docx import Document

        document = Document(file_path)

        paragraphs = [
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]

        # Include text inside tables as well.
        for table in document.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        paragraphs.append(cell.text)

        text = "\n".join(paragraphs)

        if not text.strip():
            raise ValueError(
                "No readable text was found in the DOCX file."
            )

        return text

    except ImportError:
        raise RuntimeError(
            "python-docx is not installed. "
            "Run pip install python-docx."
        )


# ==================================================
# 8. DOCUMENT EXTRACTION
# ==================================================

def extract_document_text(file_path):
    """Use the shared document extractor for PDF, DOCX, text and image files."""
    path = Path(file_path)
    return document_extractor.extract_text(path.read_bytes(), path.name)


# ==================================================
# 9. LECTURE DATABASE HELPERS
# ==================================================

def get_lecture_transcript(record):

    if not isinstance(record, dict):
        return ""

    lecture = record.get("lecture")

    if isinstance(lecture, dict):
        return lecture.get("transcript", "")

    return record.get("transcript", "")


def normalize_lecture(record):

    if not isinstance(record, dict):
        return {}

    lecture = record.get("lecture")

    if isinstance(lecture, dict):
        result = dict(lecture)
        for key, value in record.items():
            if key != "lecture":
                result[key] = value
        raw_summary = result.get("summary", "")
        if isinstance(raw_summary, str):
            result["summary"] = [line.strip(" •-*\t") for line in raw_summary.splitlines() if line.strip()]
        raw_keywords = result.get("keywords", []) or []
        result["keywords"] = [k.get("keyword", "") if isinstance(k, dict) else str(k) for k in raw_keywords]
        result["definitions"] = result.get("definitions") or []
        return result

    return record


def save_processed_lecture(title, text):

    text = preprocess_text(text)

    if not text:
        raise ValueError("No readable lecture content was found.")

    # Ollama is the only generative AI provider. Keep a transparent extractive
    # fallback when Ollama is not running; never pretend it was AI-generated.
    output_language = (request.form.get("output_language") or "same").strip() if request else "same"
    lang_instruction = ("Write in " + output_language + ".") if output_language.lower() not in ("same", "auto", "") else "Use the language of the source material."
    if llm.available():
        ai_summary = llm.complete(
            "You are a precise university-level study assistant. " + lang_instruction +
            " Summarize only the supplied lecture. Preserve technical terminology, definitions, equations, examples, names, dates and numerical values. "
            "Do not add unsupported facts. If audio transcription is unclear, do not guess.",
            [{"role": "user", "content": "Create a well-organized summary with the main ideas and supporting details.\n\nSOURCE:\n" + text[:24000]}],
            2400
        )
        summary = ai_summary
    else:
        summary = generate_summary(text)
    keywords = extract_keywords(text)

    lecture_id = database.save_lecture(
        title,
        text,
        summary,
        keywords
    )

    return {
        "id": lecture_id,
        "lecture_id": lecture_id,
        "title": title,
        "transcript": text,
        "summary": summary,
        "keywords": keywords,
        "definitions": [],
        "created_at": datetime.now(timezone.utc).isoformat()
    }


# ==================================================
# 10. QUESTION ANSWERING
# ==================================================

def answer_question(question, lecture_text):

    question = preprocess_text(question)
    lecture_text = preprocess_text(lecture_text)

    if not question or not lecture_text:
        return "Please provide a lecture and a question."

    sentences = split_sentences(lecture_text)

    if not sentences:
        return "There is no lecture content to search."

    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            token_pattern=r"(?u)\b\w\w+\b"
        )

        matrix = vectorizer.fit_transform(
            [question] + sentences
        )

        similarities = cosine_similarity(
            matrix[0:1],
            matrix[1:]
        ).flatten()

        ranked_indices = similarities.argsort()[::-1]

        relevant = []

        for index in ranked_indices[:3]:

            if similarities[index] > 0.05:
                relevant.append(sentences[index])

        if relevant:
            return " ".join(relevant)

        return "I couldn't find a relevant answer in this lecture."

    except ValueError:
        return "I couldn't find a relevant answer in this lecture."


# ==================================================
# 11. HOMEPAGE
# ==================================================

@app.route("/", methods=["GET"])
def home():

    return app.send_static_file("index.html")


# ==================================================
# 12. BACKEND HEALTH CHECK
# ==================================================

@app.route("/health", methods=["GET"])
def health():
    configured = llm.available()

    if request.args.get("check") == "1":
        ok, message = llm.check()
    elif configured:
        ok = True
        message = f"Ollama model available ({llm.MODEL})."
    else:
        ok = False
        message = llm.setup_hint()

    return jsonify({
        "status": "ok",
        "llm": bool(configured),
        "llm_ok": bool(ok),
        "llm_message": message,
        "provider": "Ollama"
    }), 200


# ==================================================
# 13. GENERATE STUDY MATERIAL
# POST /generate
# ==================================================

@app.route("/generate", methods=["POST"])
def generate():

    mode = request.form.get("mode", "text").lower()
    title = request.form.get(
        "title",
        "Untitled lecture"
    ).strip()

    title = title or "Untitled lecture"

    # ----------------------------------------------
    # TEXT MODE
    # ----------------------------------------------

    if mode == "text":

        lecture_text = request.form.get("text", "")

        if not lecture_text.strip():
            return jsonify({
                "error": "Please provide lecture text."
            }), 400

        result = save_processed_lecture(
            title,
            lecture_text
        )

    # ----------------------------------------------
    # TOPIC MODE
    # ----------------------------------------------

    elif mode == "chat":

        prompt = request.form.get("prompt", "")

        if not prompt.strip():
            return jsonify({
                "error": "Please enter a topic."
            }), 400

        if not llm.available():
            return jsonify({"error": llm.setup_hint()}), 503
        try:
            output_language = (request.form.get("output_language") or "same").strip()
            language_rule = ("Write the lesson in " + output_language + ". ") if output_language.lower() not in ("same", "auto", "") else "Use the student's language. "
            topic_material = llm.complete(
                "You are an expert tutor. " + language_rule +
                "Create a well-structured, detailed beginner-friendly lesson. Use headings, explanations, worked examples and key terms. "
                "Be accurate, distinguish established facts from uncertainty, and do not invent citations.",
                [{"role": "user", "content": prompt}],
                5000
            )
        except Exception as exc:
            return jsonify({"error": str(exc)}), 502
        result = save_processed_lecture(title, topic_material)

    # ----------------------------------------------
    # AUDIO MODE
    # ----------------------------------------------

    elif mode == "audio":

        uploaded_file = request.files.get("audio")

        if not uploaded_file or not uploaded_file.filename:
            return jsonify({
                "error": "Please select an audio file."
            }), 400

        filename = secure_filename(uploaded_file.filename)
        extension = Path(filename).suffix.lower()

        if extension not in ALLOWED_AUDIO_EXTENSIONS:
            return jsonify({
                "error": "Upload an MP3, WAV or M4A file."
            }), 400

        language = request.form.get("language", "auto")
        denoise = request.form.get("denoise", "false").lower() == "true"

        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                suffix=extension,
                delete=False
            ) as temp_file:

                temp_path = temp_file.name
                uploaded_file.save(temp_path)

            transcription = audio.transcribe_audio(
                temp_path,
                language=language,
                denoise=denoise
            )

            result = save_processed_lecture(
                title,
                transcription["text"]
            )

            result["language"] = transcription["language"]

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    # ----------------------------------------------
    # DOCUMENT MODE
    # ----------------------------------------------

    elif mode == "file":

        uploaded_files = request.files.getlist("files")

        uploaded_files = [
            f for f in uploaded_files
            if f and f.filename
        ]

        if not uploaded_files:
            return jsonify({
                "error": "Please select at least one PDF or DOCX file."
            }), 400

        extracted_content = []
        temp_paths = []

        try:
            for uploaded_file in uploaded_files:

                filename = secure_filename(uploaded_file.filename)
                extension = Path(filename).suffix.lower()

                if extension not in ALLOWED_NOTE_EXTENSIONS:
                    raise ValueError(
                        f"Unsupported file: {filename}. "
                        "Supported formats: PDF, DOCX, TXT, MD, PNG, JPG and WEBP."
                    )

                with tempfile.NamedTemporaryFile(
                    suffix=extension,
                    delete=False
                ) as temp_file:

                    temp_path = temp_file.name
                    temp_paths.append(temp_path)
                    uploaded_file.save(temp_path)

                extracted = extract_document_text(temp_path)

                extracted_content.append(
                    f"Document: {filename}\n{extracted}"
                )

            combined_text = "\n\n".join(extracted_content)

            result = save_processed_lecture(
                title,
                combined_text
            )

        finally:
            for path in temp_paths:
                if os.path.exists(path):
                    os.remove(path)

    else:

        return jsonify({
            "error": "Invalid input mode."
        }), 400

    return jsonify(result), 200


# ==================================================
# 14. ORIGINAL SUMMARIZATION API
# POST /api/summarize
# ==================================================

@app.route("/api/summarize", methods=["POST"])
def summarize():

    data = request.get_json(silent=True) or {}

    lecture_text = data.get("lecture", "")
    title = data.get("title", "Untitled Lecture")

    if not lecture_text.strip():
        return jsonify({
            "error": "Please provide lecture text."
        }), 400

    result = save_processed_lecture(
        title,
        lecture_text
    )

    result["message"] = "Lecture saved successfully!"

    return jsonify(result), 200


# ==================================================
# 15. GET ALL LECTURES
# GET /lectures
# ==================================================

@app.route("/lectures", methods=["GET"])
def frontend_get_lectures():

    lectures = database.get_all_lectures()

    return jsonify({
        "lectures": lectures
    }), 200


@app.route("/api/lectures", methods=["GET"])
def get_lectures():

    lectures = database.get_all_lectures()

    return jsonify({
        "lectures": lectures
    }), 200


# ==================================================
# 16. GET SINGLE LECTURE
# GET /lectures/<id>
# ==================================================

@app.route("/lectures/<int:lecture_id>", methods=["GET"])
def frontend_get_single_lecture(lecture_id):

    lecture = database.get_lecture(lecture_id)

    if lecture is None:
        return jsonify({
            "error": "Lecture not found."
        }), 404

    return jsonify(normalize_lecture(lecture)), 200


@app.route("/api/lectures/<int:lecture_id>", methods=["GET"])
def get_single_lecture(lecture_id):

    lecture = database.get_lecture(lecture_id)

    if lecture is None:
        return jsonify({
            "error": "Lecture not found."
        }), 404

    return jsonify(lecture), 200


# ==================================================
# 17. DELETE LECTURE
# DELETE /lectures/<id>
# ==================================================

@app.route("/lectures/<int:lecture_id>", methods=["DELETE"])
def frontend_delete_lecture(lecture_id):

    deleted = database.delete_lecture(lecture_id)

    if not deleted:
        return jsonify({
            "error": "Lecture not found."
        }), 404

    return jsonify({
        "message": "Lecture deleted successfully."
    }), 200


@app.route("/api/lectures/<int:lecture_id>", methods=["DELETE"])
def remove_lecture(lecture_id):

    deleted = database.delete_lecture(lecture_id)

    if not deleted:
        return jsonify({
            "error": "Lecture not found."
        }), 404

    return jsonify({
        "message": "Lecture deleted successfully!"
    }), 200


# ==================================================
# 18. STUDY CHAT
# POST /chat
# ==================================================

@app.route("/chat", methods=["POST"])
def frontend_chat():

    data = request.get_json(silent=True) or {}

    question = preprocess_text(
        data.get("message", data.get("question", ""))
    )

    lecture_id = data.get("lecture_id")
    output_language = (data.get("language") or "same").strip()

    if not question:
        return jsonify({
            "error": "Please enter a question."
        }), 400

    if lecture_id is None:
        try:
            if not llm.available():
                return jsonify({"error": llm.setup_hint()}), 503
            reply = study_kit.chat_reply(question, {"output_language": output_language}, data.get("history", []))
            return jsonify({"reply": reply, "answer": reply}), 200
        except Exception as exc:
            return jsonify({"error": str(exc)}), 502

    try:
        lecture_id = int(lecture_id)
    except (ValueError, TypeError):
        return jsonify({
            "error": "Invalid lecture ID."
        }), 400

    saved_lecture = database.get_lecture(lecture_id)

    if saved_lecture is None:
        return jsonify({
            "error": "Lecture not found."
        }), 404

    lecture_text = get_lecture_transcript(saved_lecture)

    if not lecture_text:
        return jsonify({
            "error": "Lecture transcript is empty."
        }), 400

    lecture = normalize_lecture(saved_lecture)
    try:
        answer = study_kit.chat_reply(
            question,
            {"id": lecture_id, "title": lecture.get("title", "Lecture"),
             "transcript": lecture_text, "summary": [lecture.get("summary", "")],
             "keywords": lecture.get("keywords", []), "output_language": output_language},
            data.get("history", [])
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 502

    database.save_chat(
        lecture_id,
        question,
        answer
    )

    return jsonify({
        "reply": answer,
        "answer": answer,
        "lecture_id": lecture_id
    }), 200


# ==================================================
# 19. ORIGINAL API CHAT
# POST /api/chat
# ==================================================

@app.route("/api/chat", methods=["POST"])
def chat():

    data = request.get_json(silent=True) or {}

    question = preprocess_text(
        data.get("question", data.get("message", ""))
    )

    lecture_id = data.get("lecture_id")
    output_language = (data.get("language") or "same").strip()

    if not question:
        return jsonify({
            "error": "Please enter a question."
        }), 400

    if lecture_id is not None:

        try:
            lecture_id = int(lecture_id)
        except (ValueError, TypeError):
            return jsonify({
                "error": "Invalid lecture ID."
            }), 400

        saved_lecture = database.get_lecture(lecture_id)

        if saved_lecture is None:
            return jsonify({
                "error": "Lecture not found."
            }), 404

        lecture_text = get_lecture_transcript(
            saved_lecture
        )

    else:
        lecture_text = data.get("lecture", "")

    if not lecture_text:
        return jsonify({
            "error": "Please provide lecture content."
        }), 400

    try:
        answer = study_kit.chat_reply(
            question,
            {"id": lecture_id or 0, "title": "Lecture", "transcript": lecture_text,
             "summary": [], "keywords": []} if lecture_text else None,
            data.get("history", [])
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 502

    if lecture_id is not None:
        database.save_chat(
            lecture_id,
            question,
            answer
        )

    return jsonify({
        "answer": answer,
        "reply": answer,
        "lecture_id": lecture_id
    }), 200


# ==================================================
# 20. GET CHAT HISTORY
# GET /api/lectures/<id>/chat
# ==================================================

def _study_lecture(lecture_id):
    record = database.get_lecture(lecture_id)
    if record is None:
        return None
    item = normalize_lecture(record)
    raw_summary = item.get("summary", "")
    summary_items = raw_summary if isinstance(raw_summary, list) else [x for x in str(raw_summary).splitlines() if x.strip()]
    keywords = [str(k) for k in (item.get("keywords", []) or []) if str(k).strip()]
    return {"id": lecture_id, "title": item.get("title", "Untitled lecture"),
            "transcript": get_lecture_transcript(record), "summary": summary_items,
            "keywords": keywords, "definitions": [], "language": "en",
            "output_language": "same"}


def _run_study_feature(lecture_id, feature):
    if not llm.available():
        return jsonify({"error": llm.setup_hint() + f" Configured model: {llm.MODEL}"}), 503
    lecture = _study_lecture(lecture_id)
    if lecture is None:
        return jsonify({"error": "Lecture not found."}), 404
    data = request.get_json(silent=True) or {}
    requested_language = (data.get("language") or lecture.get("output_language") or "same").strip()
    lecture["output_language"] = requested_language
    try:
        if feature == "quiz":
            result = study_kit.make_quiz(lecture, max(1, min(int(data.get("count", 5)), 15)))
            return jsonify({"quiz": result, "engine": "ollama"})
        if feature == "flashcards":
            result = study_kit.make_flashcards(lecture, max(3, min(int(data.get("count", 7)), 20)))
            return jsonify({"flashcards": result, "engine": "ollama"})
        if feature == "podcast":
            result = study_kit.make_podcast(lecture, data.get("length", "short"))
            return jsonify({"podcast": result, "engine": "ollama"})
        if feature == "notes":
            result = study_kit.make_notes(lecture)
            if result.get("engine") != "ai":
                raise RuntimeError(result.get("note") or "Ollama could not generate detailed notes.")
            return jsonify({"notes": result, "engine": "ollama"})
        if feature == "story":
            result = study_kit.make_story(lecture, data.get("style", "tea"),
                                          data.get("universe", ""), data.get("language", "same"))
            if result.get("engine") != "ai":
                raise RuntimeError(result.get("note") or "Ollama could not generate the story.")
            return jsonify({"story": result, "engine": "ollama"})
        return jsonify({"error": "Unknown study feature."}), 404
    except Exception as exc:
        return jsonify({"error": str(exc)}), 502


for _feature in ("quiz", "flashcards", "podcast", "notes", "story"):
    app.add_url_rule(
        f"/lectures/<int:lecture_id>/{_feature}",
        endpoint=f"generate_{_feature}",
        view_func=lambda lecture_id, feature=_feature: _run_study_feature(lecture_id, feature),
        methods=["POST"]
    )


@app.route("/api/lectures/<int:lecture_id>/chat", methods=["GET"])
def get_chat(lecture_id):

    saved_lecture = database.get_lecture(lecture_id)

    if saved_lecture is None:
        return jsonify({
            "error": "Lecture not found."
        }), 404

    chats = database.get_chat_history(lecture_id)

    return jsonify({
        "lecture_id": lecture_id,
        "chat_history": chats
    }), 200


# ==================================================
# 21. ERROR HANDLERS
# ==================================================

@app.errorhandler(llm.LLMError)
def openai_error(error):
    return jsonify({"error": str(error)}), 502


@app.errorhandler(ValueError)
def invalid_input(error):
    return jsonify({"error": str(error)}), 400


@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "error": "File is too large. Maximum upload size is 100 MB."
    }), 413


@app.errorhandler(404)
def not_found(error):

    return jsonify({
        "error": "Requested API endpoint was not found."
    }), 404


@app.errorhandler(500)
def internal_error(error):

    app.logger.exception("Internal server error")

    return jsonify({
        "error": "An internal server error occurred. Check the terminal."
    }), 500


# ==================================================
# 22. START FLASK APPLICATION
# KEEP THIS AT THE VERY BOTTOM
# ==================================================

if __name__ == "__main__":

    print("\n========== REGISTERED ROUTES ==========")
    print(app.url_map)
    print("=======================================\n")

    app.run(
        host="127.0.0.1",
        port=int(os.getenv("PORT", "5000")),
        debug=True
    )
