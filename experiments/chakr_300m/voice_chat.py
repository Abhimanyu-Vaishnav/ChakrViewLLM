"""Offline Voice Mode wrapper for ChakrView (optional pyttsx3/speech_recognition)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat_300m import extract_summary_extractive, normalize_user_query, try_safe_math


def speak(text: str):
    try:
        import pyttsx3
        eng = pyttsx3.init()
        eng.say(text)
        eng.runAndWait()
    except Exception:
        pass


def listen() -> str:
    try:
        import speech_recognition as sr
        r = sr.Recognizer()
        with sr.Microphone() as src:
            print("Listening...")
            audio = r.listen(src, timeout=5)
        return r.recognize_google(audio)
    except Exception:
        return input("You (voice fallback): ").strip()


def main():
    print("ChakrView Voice Mode ready. Type or speak ('exit' to quit).")
    while True:
        q = normalize_user_query(listen())
        if not q or q.lower() in ("exit", "/exit", "quit"):
            break
        ans = try_safe_math(q) or extract_summary_extractive(q)
        print(f"ChakrView: {ans}")
        speak(ans)


if __name__ == "__main__":
    main()
