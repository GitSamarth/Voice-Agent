from agent.memory import ConversationMemory


def main():
    memory = ConversationMemory(
        max_messages=4
    )

    memory.add_user_message(
        "My name is Samarth."
    )

    memory.add_assistant_message(
        "Nice to meet you, Samarth."
    )

    memory.add_user_message(
        "What is my name?"
    )

    memory.add_assistant_message(
        "Your name is Samarth."
    )

    print(memory.get_messages())

    print("\nTesting limit...")

    memory.add_user_message(
        "This is another message."
    )

    print(memory.get_messages())


if __name__ == "__main__":
    main()
    