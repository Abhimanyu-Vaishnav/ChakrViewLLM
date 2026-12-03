"""Terminal conversational interface for ChakrView."""
from .inference import ChakrViewSession


def main():
    print("ChakrView Local Chat (type '/reset' to clear history, '/exit' to quit)")
    session = ChakrViewSession()
    print(f"Loaded on device: {session.device}")
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not user_input:
            continue
        if user_input.lower() in ("/exit", "exit", "quit"):
            break
        if user_input.lower() == "/reset":
            session.reset()
            print("Conversation reset.")
            continue
        try:
            ans = session.reply(user_input)
            print(f"ChakrView: {ans}")
        except Exception as exc:
            print(f"[Generation Error] {exc}")


if __name__ == "__main__":
    main()
