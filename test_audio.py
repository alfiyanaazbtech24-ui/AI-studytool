
import whisper

print("Loading Whisper model...")

model = whisper.load_model("tiny")

print("Model loaded successfully!")
print("Starting transcription...")

result = model.transcribe(
    "sample_audio.mp3",
    fp16=False
)

transcript = result["text"]

print("\n----- TRANSCRIPTION -----")
print(transcript)

print("\nDetected language:", result["language"])

# Save transcript to a text file
with open("transcription.txt", "w", encoding="utf-8") as file:
    file.write(transcript)

print("\nTranscript saved successfully!")
