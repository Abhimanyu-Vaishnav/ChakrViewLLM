"""Multi-turn ChakrView example."""
from chakrview import ChakrViewSession

if __name__ == "__main__":
    session = ChakrViewSession()
    for msg in ["Hi there!", "My token is AX-4120.", "What is my token?"]:
        print(f"User: {msg}")
        print(f"ChakrView: {session.reply(msg)}")
