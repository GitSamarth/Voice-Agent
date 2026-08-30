##Responsibility:Send text to GPT-OSS-20B and return the response.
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
            "for spoken conversation."
        )

    def generate(self, text: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": self.system_prompt,
                },
                {
                    "role": "user",
                    "content": text,
                },
            ],
        )

        answer = response.choices[0].message.content

        if not answer:
            raise RuntimeError("LLM returned an empty response.")

        return answer.strip()