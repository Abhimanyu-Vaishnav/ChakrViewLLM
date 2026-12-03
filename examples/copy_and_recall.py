"""Copy and recall example."""
from chakrview import ChakrViewSession

if __name__ == "__main__":
    session = ChakrViewSession()
    print("User: My locker is BK-8812.")
    print("ChakrView:", session.reply("My locker is BK-8812."))
    print("User: What is my locker?")
    print("ChakrView:", session.reply("What is my locker?"))
