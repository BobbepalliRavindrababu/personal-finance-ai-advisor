
from app.voice.voice_service import speech_to_text, text_to_speech

# Replace with an actual audio recording path.
audio_path = audio_path = audio_path = "C:/Users/Kishore/Documents/personal-finance-ai-advisor/tests/Babu_Recording.m4a"

try:
    question = speech_to_text(audio_path)

    print("\nTranscribed question:")
    print(question)

    answer = (
        "The GST rate applicable to a product depends on its "
        "classification under the GST tariff."
    )

    generated_audio = text_to_speech(answer)

    print("\nGenerated audio:")
    print(generated_audio)

except Exception as error:
    print(f"Voice service error: {error}")
