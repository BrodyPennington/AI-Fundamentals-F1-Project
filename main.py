# main.py
from ai import chat

def main():
    print("F1 Data Analyst — type 'quit' to exit\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit"):
            break
        if not user_input:
            continue
        response = chat(user_input)
        print(f"\nAssistant: {response}\n")

if __name__ == "__main__":
    main()