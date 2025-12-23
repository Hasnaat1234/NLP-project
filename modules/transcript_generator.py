from .model import generate_notes
import whisper
import os

whisper_model = whisper.load_model("base")  # tiny/base/small/medium/large

def generate_transcript_from_file(file_path, soap=True, birp=True, instructions_file=None):
    result = whisper_model.transcribe(file_path)
    transcript = result["text"]

    prompt = transcript
    if instructions_file:
        with open(instructions_file, 'r', encoding='utf-8') as f:
            instructions = f.read()
        prompt = instructions + "\n\n" + transcript

    notes = ""
    if soap:
        notes += "\nSOAP NOTES:\n" + generate_notes("Generate SOAP notes:\n" + prompt)
    if birp:
        notes += "\n\nBIRP NOTES:\n" + generate_notes("Generate BIRP notes:\n" + prompt)

    os.makedirs("output_notes", exist_ok=True)
    output_file = os.path.join("output_notes", os.path.basename(file_path) + "_notes.txt")
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(notes)

    return notes
