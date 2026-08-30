class ConversationMemory:
    def __init__(self, max_messages: int = 10):
        self.max_messages = max_messages
        self.messages = []

    def add_user_message(self, text: str) -> None:
        self.messages.append(
            {
                "role": "user",
                "content": text,
            }
        )
        self._trim()

    def add_assistant_message(self, text: str) -> None:
        self.messages.append(
            {
                "role": "assistant",
                "content": text,
            }
        )
        self._trim()

    def get_messages(self) -> list[dict[str, str]]:
        return list(self.messages)

    def clear(self) -> None:
        self.messages.clear()

    def _trim(self) -> None:
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[
                -self.max_messages:
            ]