
import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
ASSEMBLYAI_API_KEY = os.getenv("ASSEMBLYAI_API_KEY")
MURF_API_KEY = os.getenv("MURF_API_KEY")


def validate_config():
    required_keys = {
        "GEMINI_API_KEY": GEMINI_API_KEY,
        "ASSEMBLYAI_API_KEY": ASSEMBLYAI_API_KEY,
        "MURF_API_KEY": MURF_API_KEY,
    }

    missing_keys = [
        key for key, value in required_keys.items() if not value
    ]

    if missing_keys:
        raise ValueError(
            f"Missing environment variables: {', '.join(missing_keys)}"
        )
