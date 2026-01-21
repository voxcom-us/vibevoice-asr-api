#!/usr/bin/env python
"""
Example client for VibeVoice ASR API Server
Compatible with OpenAI's Python client
"""

import os
import sys
from pathlib import Path

import requests
# Load .env file if it exists
from dotenv import load_dotenv

load_dotenv()


def transcribe_with_requests(audio_file: str, base_url: str = "http://localhost:8000"):
    """
    Transcribe audio using requests library
    """
    url = f"{base_url}/v1/audio/transcriptions"

    with open(audio_file, 'rb') as f:
        files = {'file': (Path(audio_file).name, f, 'audio/wav')}
        data = {'model': 'vibevoice-asr'}

        response = requests.post(url, files=files, data=data)

    if response.status_code == 200:
        return response.json()
    else:
        raise Exception(f"Error {response.status_code}: {response.text}")


def transcribe_with_openai_client(audio_file: str, base_url: str = "http://localhost:8000"):
    """
    Transcribe audio using OpenAI's official client
    (Works because our API is compatible!)
    """
    try:
        from openai import OpenAI
    except ImportError:
        print("OpenAI client not installed. Install with: pip install openai")
        return None

    client = OpenAI(
        api_key="dummy-key",  # Not used, but required by client
        base_url=base_url + "/v1",
    )

    with open(audio_file, 'rb') as f:
        transcript = client.audio.transcriptions.create(
            model="vibevoice-asr",
            file=f
        )

    return transcript


def main():
    if len(sys.argv) < 2:
        print("Usage: python client_example.py <audio_file>")
        sys.exit(1)

    audio_file = sys.argv[1]

    # Get base URL from environment or use default
    host = os.getenv("HOST", "localhost")
    port = os.getenv("PORT", "8000")

    # Allow full base URL override
    base_url = os.getenv("BASE_URL", f"http://{host}:{port}")

    print(f"Transcribing: {audio_file}")
    print("=" * 60)

    # Example 1: Using requests library
    print("\n1. Using requests library:")
    result = transcribe_with_requests(audio_file, base_url)
    print(f"Text: {result['text'][:200]}..." if len(result['text']) > 200 else result['text'])
    print(f"\nSegments: {len(result['segments'])}")
    print(f"Generation time: {result['generation_time']:.2f}s")
    print("\nFirst 3 segments with speakers:")
    for seg in result["segments"][:3]:
        speaker = seg.get("speaker_id", "N/A")
        start = seg.get("start_time", 0)
        end = seg.get("end_time", 0)
        text = seg.get("text", "")[:50]
        print(f"  [{start:.2f}s - {end:.2f}s] Speaker {speaker}: {text}")

    # Example 2: Using OpenAI client (if installed)
    print("\n2. Using OpenAI Python client:")
    try:
        result = transcribe_with_openai_client(audio_file, base_url)
        if result:
            print(f"Text: {result.text[:200]}..." if len(result.text) > 200 else result.text)
            print("Note: OpenAI client only returns text, use requests library for full segments")
    except Exception as e:
        print(f"OpenAI client example skipped: {e}")


if __name__ == "__main__":
    main()
