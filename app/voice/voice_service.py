
import os
import assemblyai as aai
from pathlib import Path

from app.config import ASSEMBLYAI_API_KEY

import requests
import tempfile

from murf import Murf

from app.config import MURF_API_KEY

if not ASSEMBLYAI_API_KEY:
    raise ValueError("ASSEMBLYAI_API_KEY is missing.")

aai.settings.api_key = ASSEMBLYAI_API_KEY


def speech_to_text(audio_path: str) -> str:
    if not audio_path or not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    # Explicitly select English transcription
    config = aai.TranscriptionConfig(
        language_code="en"
    )

    transcriber = aai.Transcriber(config=config)
    transcript = transcriber.transcribe(audio_path)

    if transcript.status == aai.TranscriptStatus.error:
        raise RuntimeError(f"Transcription failed: {transcript.error}")

    if not transcript.text:
        raise ValueError("No speech was detected.")

    print("Detected language:", transcript.json_response.get("language_code"))

    return transcript.text




if not MURF_API_KEY:
    raise ValueError("MURF_API_KEY is missing.")

murf_client = Murf(api_key=MURF_API_KEY)


def text_to_speech(text: str) -> str:
    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")

    response = murf_client.text_to_speech.generate(
        text=text,
        voice_id="en-US-natalie"
    )

    audio_url = response.audio_file

    if not audio_url:
        raise RuntimeError("Murf did not return an audio URL.")

    audio_response = requests.get(audio_url, timeout=60)
    audio_response.raise_for_status()

    # Project root: personal-finance-ai-advisor/
    project_root = Path(__file__).resolve().parents[2]

    # Create output directory if it doesn't exist
    output_dir = project_root / "audio" / "generated"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save generated audio
    output_path = output_dir / "finance_answer.mp3"
    output_path.write_bytes(audio_response.content)

    return str(output_path)