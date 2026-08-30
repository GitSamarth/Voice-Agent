from agent.tools import (
    CalculatorTool,
    CurrentTimeTool,
    WeatherTool,
    WebSearchTool,
)
from llm.groq_client import GroqLLM


def test_tool_call(
    llm,
    tools,
    question,
):
    print("\nQuestion:")
    print(question)

    messages = [
        {
            "role": "user",
            "content": question,
        }
    ]

    response = llm.generate(
        messages,
        tools=[
            tool.schema()
            for tool in tools.values()
        ],
    )

    if response.tool_calls:
        for tool_call in response.tool_calls:
            print(
                "Tool:",
                tool_call.function.name,
            )

            print(
                "Arguments:",
                tool_call.function.arguments,
            )
    else:
        print("No tool call requested.")
        print(
            "Response:",
            response.content,
        )


def main():

    llm = GroqLLM(
        model="openai/gpt-oss-20b"
    )

    tools = {
        "calculator": CalculatorTool(),
        "get_current_time": CurrentTimeTool(),
        "get_weather": WeatherTool(),
        "web_search": WebSearchTool(),
    }

    test_tool_call(
        llm,
        tools,
        "What is 25 multiplied by 48?",
    )

    test_tool_call(
        llm,
        tools,
        "What time is it right now?",
    )

    test_tool_call(
        llm,
        tools,
        "What is the weather in Patiala?",
    )

    test_tool_call(
        llm,
        tools,
        "Search the web for the latest OpenAI news.",
    )

    test_tool_call(
        llm,
        tools,
        "What is the capital of India?",
    )


if __name__ == "__main__":
    main()