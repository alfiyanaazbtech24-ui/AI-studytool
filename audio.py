# audio.py
# Audio validation, optional noise reduction, and Whisper transcription.

import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import whisper


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ALLOWED_EXTENSIONS = {".mp3", ".wav", ".m4a"}

# Whisper model options: tiny, base, small, medium, large
WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "base")

# Prevent multiple requests from loading the model simultaneously.
_model = None
_model_lock = threading.Lock()
_transcription_lock = threading.Lock()


# --------------------------------------------------
# LOAD WHISPER MODEL
# --------------------------------------------------

def get_whisper_model():
    """
    Load the Whisper model once and reuse it.

    The model is downloaded automatically the first time
    if it is not already available locally.
    """
    global _model

    if _model is None:
        with _model_lock:
            if _model is None:
                try:
                    _model = whisper.load_model(WHISPER_MODEL_NAME)
                except Exception as exc:
                    raise RuntimeError(
                        f"Could not load Whisper model "
                        f"'{WHISPER_MODEL_NAME}': {exc}"
                    ) from exc

    return _model


# --------------------------------------------------
# VALIDATE AUDIO FILE
# --------------------------------------------------

def validate_audio_file(file_path):
    """
    Check that the audio file exists and has a supported extension.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError("Audio file was not found.")

    if not path.is_file():
        raise ValueError("The supplied path is not a file.")

    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError(
            "Unsupported audio format. Upload MP3, WAV, or M4A."
        )

    if path.stat().st_size == 0:
        raise ValueError("The uploaded audio file is empty.")

    return path


# --------------------------------------------------
# NOISE REDUCTION
# --------------------------------------------------

def reduce_audio_noise(input_path):
    """
    Reduce background noise using FFmpeg's afftdn filter.

    Returns the path of a temporary cleaned WAV file.
    FFmpeg must be installed and available in PATH.
    """
    input_path = validate_audio_file(input_path)

    ffmpeg_path = shutil.which("ffmpeg")

    if not ffmpeg_path:
        raise RuntimeError(
            "FFmpeg is not installed or is not available in PATH. "
            "Install FFmpeg or disable noise reduction."
        )

    temp_file = tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    )
    output_path = temp_file.name
    temp_file.close()

    command = [
        ffmpeg_path,
        "-y",
        "-i", str(input_path),
        "-af", "afftdn=nf=-25",
        "-ar", "16000",
        "-ac", "1",
        output_path
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=600
        )

        if result.returncode != 0:
            raise RuntimeError(
                "FFmpeg noise reduction failed: "
                + (result.stderr[-1500:] or "Unknown FFmpeg error")
            )

        if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
            raise RuntimeError("Noise reduction did not produce an output file.")

        return output_path

    except Exception:
        if os.path.exists(output_path):
            os.remove(output_path)
        raise


# --------------------------------------------------
# TRANSCRIPTION
# --------------------------------------------------

def transcribe_audio(file_path, language="auto", denoise=False):
    """
    Transcribe an audio file using OpenAI Whisper.

    Parameters:
        file_path: Path to the uploaded audio file.
        language: "auto", "en", "hi", or "kn".
        denoise: True to reduce background noise before transcription.

    Returns:
        {
            "text": transcript,
            "language": detected language,
            "segments": transcription segments
        }
    """
    original_path = validate_audio_file(file_path)

    language_map = {
        "auto": None,
        "en": "en",
        "hi": "hi",
        "kn": "kn"
    }

    language = (language or "auto").lower().strip()

    if language not in language_map:
        raise ValueError(
            "Unsupported language. Choose auto, en, hi, or kn."
        )

    selected_language = language_map[language]
    processed_path = str(original_path)
    temporary_path = None

    try:
        # Optional noise reduction.
        if denoise:
            temporary_path = reduce_audio_noise(original_path)
            processed_path = temporary_path

        model = get_whisper_model()

        # Only one transcription at a time with this loaded model.
        with _transcription_lock:
            result = model.transcribe(
                processed_path,
                language=selected_language,
                task="transcribe",
                fp16=False,
                verbose=False
            )

        transcript = (result.get("text") or "").strip()

        if not transcript:
            raise RuntimeError(
                "Whisper could not detect speech in this recording."
            )

        return {
            "text": transcript,
            "language": result.get("language", "unknown"),
            "segments": result.get("segments", [])
        }

    except Exception as exc:
        if isinstance(exc, (ValueError, FileNotFoundError, RuntimeError)):
            raise

        raise RuntimeError(
            f"Audio transcription failed: {exc}"
        ) from exc

    finally:
        # Delete only the temporary noise-reduced file.
        if temporary_path and os.path.exists(temporary_path):
            try:
                os.remove(temporary_path)
            except OSError:
                pass