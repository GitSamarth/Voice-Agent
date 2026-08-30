## Responsibility:
## Send messages to GPT-OSS-20B and support structured tool calling.

import os

from dotenv import load_dotenv
from groq import Groq


class GroqLLM:
    def __init__(
        self,
        model: str = "openai/gpt-oss-20b",
    ):
        load_dotenv()

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is not set. "
                "Add it to your .env file."
            )

        self.client = Groq(api_key=api_key)
        self.model = model

        self.system_prompt = (
            "You are a helpful voice assistant. "
            "Keep your responses concise and natural "
            "for spoken conversation. "
            "When a user's request requires arithmetic "
            "or numerical calculation, use the calculator "
            "tool instead of calculating the result yourself. "
            "Use other available tools whenever they provide "
            "dynamic information that you cannot reliably know "
            "from static knowledge."
        )

    def generate(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: str | dict | None = None,
    ):
        request = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": self.system_prompt,
                },
                *messages,
            ],
        }

        if tools is not None:
            request["tools"] = tools

        if tool_choice is not None:
            request["tool_choice"] = tool_choice
        elif tools:
            request["tool_choice"] = "auto"

        response = self.client.chat.completions.create(
            **request
        )

        return response.choices[0].message