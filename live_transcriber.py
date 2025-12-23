import sounddevice as sd
import numpy as np
import whisper
import scipy.io.wavfile as wav
import os
from modules.model import generate_notes

whisper_model = whisper.load_model("base")


def record_audio(duration=10, samplerate=16000, output_file="live_input.wav"):
    print(f"🎤 Recording for {duration} seconds...")

    audio = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype='float32')
    sd.wait()

    wav.write(output_file, samplerate, (audio * 32767).astype(np.int16))

    print("✔ Audio recorded:", output_file)
    return output_file


def transcribe_and_generate_notes(file_path, soap=True, birp=True):
    result = whisper_model.transcribe(file_path)
    transcript = result["text"]

    notes = ""
    if soap:
        notes += "\nSOAP NOTES:\n" + generate_notes("Generate SOAP notes:\n" + transcript)

    if birp:
        notes += "\n\nBIRP NOTES:\n" + generate_notes("Generate BIRP notes:\n" + transcript)

    return transcript, notes


def live_session():
    duration = int(input("How many seconds do you want to record? "))

    audio_file = record_audio(duration)

    transcript, notes = transcribe_and_generate_notes(audio_file)

    print("\n----------------------------")
    print("📝 TRANSCRIPT:")
    print(transcript)

    print("\n----------------------------")
    print("📝 GENERATED NOTES:")
    print(notes)

    os.makedirs("output_notes", exist_ok=True)
    with open("output_notes/live_notes.txt", "w", encoding="utf-8") as f:
        f.write("TRANSCRIPT:\n" + transcript + "\n\n" + notes)

    print("\n✔ Notes saved to output_notes/live_notes.txt")


if __name__ == "__main__":
    live_session()
