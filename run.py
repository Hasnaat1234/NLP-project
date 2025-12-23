from modules.transcript_generator import generate_transcript_from_file
from modules.utils import check_file

file_path = input("Enter the file path: ")
soap_preference = input("Do you want SOAP notes? (yes/no): ").lower() == "yes"
birp_preference = input("Do you want BIRP notes? (yes/no): ").lower() == "yes"
instruction_file_path = input("Enter the path to the instruction file (leave blank if none): ").strip()

try:
    check_file(file_path)
    transcript_notes = generate_transcript_from_file(
        file_path,
        soap=soap_preference,
        birp=birp_preference,
        instructions_file=instruction_file_path if instruction_file_path else None
    )
    print(transcript_notes)
except Exception as e:
    print("Error:", e)
