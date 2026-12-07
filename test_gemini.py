import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=types.HttpOptions(timeout=30000),
)

for model in [os.getenv("GEMINI_MODEL"), os.getenv("GEMINI_FALLBACK_MODEL")]:
    start = time.time()
    try:
        response = client.models.generate_content(
            model=model,
            contents="Reply with exactly: Gemini API is working",
        )
        print(f"{model}: {response.text} ({time.time() - start:.1f}s)")
        break
    except Exception as e:
        print(f"{model} failed after {time.time() - start:.1f}s: {e}")