from agent.tools import CalculatorTool
from llm.groq_client import GroqLLM


def main():
    llm = GroqLLM(
        model="openai/gpt-oss-20b"
    )

    calculator = CalculatorTool()

    tools = [
        calculator.schema()
    ]

    messages = [
        {
            "role": "user",
            "content": "What is 25 multiplied by 48?",
        }
    ]

    response = llm.generate(
        messages,
        tools=tools,
    )

    print("Response content:")
    print(response.content)

    print("\nTool calls:")

    if response.tool_calls:
        for tool_call in response.tool_calls:
            print(
                "Tool:",
                tool_call.function.name
            )

            print(
                "Arguments:",
                tool_call.function.arguments
            )
    else:
        print("No tool call requested.")


if __name__ == "__main__":
    main()