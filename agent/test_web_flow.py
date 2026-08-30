import json

from agent.tools import WebSearchTool
from llm.groq_client import GroqLLM


def main():

    llm = GroqLLM(
        model="openai/gpt-oss-20b"
    )

    search = WebSearchTool()

    messages = [
        {
            "role": "user",
            "content": (
                "Search the web for the latest "
                "OpenAI news."
            ),
        }
    ]

    tools = [
        search.schema()
    ]

    # First LLM call
    response = llm.generate(
        messages,
        tools=tools,
    )

    print("\nFIRST RESPONSE")
    print("Content:", response.content)
    print("Tool calls:", response.tool_calls)

    tool_call = response.tool_calls[0]

    arguments = json.loads(
        tool_call.function.arguments
    )

    result = search.run(
        **arguments
    )

    print("\nTOOL RESULT")
    print(result[:1000])

    messages.append(
        {
            "role": "assistant",
            "content": response.content,
            "tool_calls": [
                {
                    "id": tool_call.id,
                    "type": "function",
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": (
                            tool_call.function.arguments
                        ),
                    },
                }
                for tool_call in response.tool_calls
            ],
        }
    )

    messages.append(
        {
            "tool_call_id": tool_call.id,
            "role": "tool",
            "name": "web_search",
            "content": result,
        }
    )

    # Second LLM call
    final_response = llm.generate(
        messages
    )

    print("\nSECOND RESPONSE")
    print("Content:", final_response.content)
    print("Tool calls:", final_response.tool_calls)


if __name__ == "__main__":
    main()