# improved_live_transcriber.py
import os
import time
import tempfile
import numpy as np
import sounddevice as sd
import whisper
import scipy.io.wavfile as wav
from modules.model import generate_notes  # unchanged dependency

# load whisper model once
whisper_model = whisper.load_model("base")


def record_audio(duration=5, samplerate=16000, output_file="chunk.wav"):
    """
    Record `duration` seconds from the default input device and save to output_file.
    Returns the path to the saved file.
    """
    audio = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype="float32")
    sd.wait()
    wav.write(output_file, samplerate, (audio * 32767).astype(np.int16))
    return output_file


def transcribe_and_generate_notes(file_path, soap=True, birp=True):
    """
    Original behavior preserved: accepts a file path, transcribes it using Whisper,
    and produces SOAP/BIRP notes via generate_notes(...) from modules.model.
    """
    result = whisper_model.transcribe(file_path)
    transcript = result["text"]

    notes = ""
    if soap:
        notes += "\nSOAP NOTES:\n" + generate_notes("Generate SOAP notes:\n" + transcript)

    if birp:
        notes += "\n\nBIRP NOTES:\n" + generate_notes("Generate BIRP notes:\n" + transcript)

    return transcript, notes


def live_session(
    chunk_duration=5,
    samplerate=16000,
    rms_silence_threshold=0.01,
    consecutive_silence_chunks_to_stop=3,
    max_chunks=200,
):
    """
    Loop-based 'live' transcriber:
    - Records chunk_duration second chunks.
    - Transcribes each chunk immediately for live feedback.
    - Appends chunk transcripts + timestamps to output_notes/live_transcript.txt.
    - Stops automatically after consecutive silent chunks (energy less than rms_silence_threshold).
    - At the end concatenates audio chunks into one file and calls transcribe_and_generate_notes()
      to produce the final notes (SOAP/BIRP), preserving original flow.
    """

    os.makedirs("output_notes", exist_ok=True)
    live_transcript_file = os.path.join("output_notes", "live_transcript.txt")
    # start fresh transcript file
    with open(live_transcript_file, "w", encoding="utf-8") as f:
        f.write("Live transcription started: " + time.strftime("%Y-%m-%d %H:%M:%S") + "\n\n")

    print("🎤 Live mode started. Speak into the microphone.")
    print(f"Recording {chunk_duration}s chunks. Auto-stop after {consecutive_silence_chunks_to_stop} silent chunks.")

    chunk_files = []
    audio_arrays = []
    chunk_texts = []
    consecutive_silent = 0
    total_seconds = 0
    chunk_index = 0

    try:
        while chunk_index < max_chunks:
            chunk_index += 1
            chunk_filename = os.path.join("output_notes", f"chunk_{chunk_index}.wav")
            print(f"\n⏳ Recording chunk {chunk_index} ({total_seconds:04d}s → {total_seconds + chunk_duration:04d}s)...")
            record_audio(duration=chunk_duration, samplerate=samplerate, output_file=chunk_filename)

            # read the chunk back in to analyze energy and to accumulate audio
            sr, data = wav.read(chunk_filename)  # int16 array
            # normalize to [-1,1] float
            if data.dtype == np.int16:
                audio_float = (data.astype(np.float32) / 32767.0).reshape(-1)
            else:
                audio_float = data.astype(np.float32).reshape(-1)

            audio_arrays.append(audio_float)
            chunk_files.append(chunk_filename)

            # simple RMS energy based silence detection
            rms = np.sqrt(np.mean(np.square(audio_float))) if audio_float.size > 0 else 0.0
            print(f"🔊 Chunk RMS energy: {rms:.5f}")

            # If below threshold treat as silence
            is_silent = rms < rms_silence_threshold
            if is_silent:
                consecutive_silent += 1
                print(f"🔕 Detected silent chunk ({consecutive_silent}/{consecutive_silence_chunks_to_stop})")
            else:
                consecutive_silent = 0

            # Live transcribe chunk for immediate feedback (short chunks are fast)
            # If chunk is silent we may skip transcribing to save time
            chunk_text = ""
            if not is_silent:
                try:
                    # whisper expects a filename — use the chunk file we wrote
                    print("📝 Transcribing chunk...")
                    r = whisper_model.transcribe(chunk_filename)
                    chunk_text = r.get("text", "").strip()
                except Exception as transcribe_err:
                    print("⚠ Error transcribing chunk:", transcribe_err)
                    chunk_text = ""

            # timestamping
            start_ts = total_seconds
            end_ts = total_seconds + chunk_duration
            timestamp = f"[{start_ts:04d}s - {end_ts:04d}s]"

            # Write chunk transcript (even if empty) to live transcript file
            with open(live_transcript_file, "a", encoding="utf-8") as f:
                if chunk_text:
                    f.write(f"{timestamp} {chunk_text}\n")
                else:
                    f.write(f"{timestamp} [silence]\n")

            # Also print live output to console
            if chunk_text:
                print(f"🎧 Heard ({timestamp}): {chunk_text}")
            else:
                print(f"🎧 Heard ({timestamp}): [silence or unrecognized audio]")

            chunk_texts.append((timestamp, chunk_text))

            total_seconds += chunk_duration

            # stop condition
            if consecutive_silent >= consecutive_silence_chunks_to_stop:
                print(f"\n🛑 Auto-stopping after {consecutive_silent} consecutive silent chunks.")
                break

        # End of recording loop
        if not audio_arrays:
            print("⚠ No audio recorded. Exiting.")
            return

        # Concatenate all audio arrays into a single array and save final file
        combined = np.concatenate(audio_arrays, axis=0)
        # convert to int16 for wav write
        combined_int16 = (combined * 32767).astype(np.int16)
        final_wav_path = os.path.join("output_notes", "live_full_recording.wav")
        wav.write(final_wav_path, samplerate, combined_int16)
        print(f"\n✔ Combined audio saved to: {final_wav_path}")

        # Call your original transcription + note generation flow on the combined file
        print("🔁 Running final transcription + notes generation on combined audio...")
        final_transcript, final_notes = transcribe_and_generate_notes(final_wav_path, soap=True, birp=True)

        # Save final transcript + notes to file (overwriting the temp transcript file for neatness)
        final_output_file = os.path.join("output_notes", "live_notes.txt")
        with open(final_output_file, "w", encoding="utf-8") as f:
            f.write("FINAL TRANSCRIPT (Whisper on combined audio):\n")
            f.write(final_transcript + "\n\n")
            f.write("GENERATED NOTES:\n")
            f.write(final_notes)

        print("\n----------------------------")
        print("📝 FINAL TRANSCRIPT:")
        print(final_transcript)
        print("\n----------------------------")
        print("📝 GENERATED NOTES:")
        print(final_notes)
        print(f"\n✔ Final notes saved to: {final_output_file}")

    except KeyboardInterrupt:
        print("\n✋ Interrupted by user. Exiting.")
    except Exception as e:
        print("❌ Unexpected error:", e)


if __name__ == "__main__":
    # keep prompting the user to start live sessions until they quit
    print("Improved live transcriber (chunked real-time feel).")
    while True:
        cmd = input("\nPress Enter to start live session, or type 'quit' to exit: ").strip().lower()
        if cmd in ("q", "quit", "exit"):
            break
        # you can tweak chunk duration and thresholds as needed
        live_session(
            chunk_duration=5,
            samplerate=16000,
            rms_silence_threshold=0.01,
            consecutive_silence_chunks_to_stop=3,
            max_chunks=300,
        )
