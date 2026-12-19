"""Basic single-turn ChakrView example."""
from chakrview import ChakrViewSession

if __name__ == "__main__":
    session = ChakrViewSession()
    print("User: Hello!")
    print("ChakrView:", session.reply("Hello!"))
