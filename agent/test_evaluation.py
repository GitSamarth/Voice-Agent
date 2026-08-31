from agent.tools import (
    CalculatorTool,
    CurrentTimeTool,
    WeatherTool,
    WebSearchTool,
)
from llm.groq_client import GroqLLM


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

    test_cases = [
        {
            "question": "What is 25 multiplied by 48?",
            "expected": "calculator",
        },
        {
            "question": "Calculate 144 divided by 12.",
            "expected": "calculator",
        },
        {
            "question": "What is 2 to the power of 10?",
            "expected": "calculator",
        },
        {
            "question": "What time is it right now?",
            "expected": "get_current_time",
        },
        {
            "question": "Tell me the current time.",
            "expected": "get_current_time",
        },
        {
            "question": "What is the weather in Patiala?",
            "expected": "get_weather",
        },
        {
            "question": "Is it raining in Patiala right now?",
            "expected": "get_weather",
        },
        {
            "question": "What is the current weather in Delhi?",
            "expected": "get_weather",
        },
        {
            "question": "Search the web for the latest OpenAI news.",
            "expected": "web_search",
        },
        {
            "question": "What are the latest Indian cricket news?",
            "expected": "web_search",
        },
        {
            "question": "Search online for today's AI news.",
            "expected": "web_search",
        },
        {
            "question": "Look up the latest news about Google.",
            "expected": "web_search",
        },
        {
            "question": "What is the capital of India?",
            "expected": None,
        },
        {
            "question": "Who wrote Romeo and Juliet?",
            "expected": None,
        },
        {
            "question": "What is the largest planet?",
            "expected": None,
        },
        {
            "question": "Explain what machine learning is.",
            "expected": None,
        },
        {
            "question": "What is the capital of France?",
            "expected": None,
        },
        {
            "question": "Who is Albert Einstein?",
            "expected": None,
        },
        {
            "question": "What is 100 minus 25?",
            "expected": "calculator",
        },
        {
            "question": "Calculate 15 multiplied by 7.",
            "expected": "calculator",
        },
        {
            "question": "What time is it in my local time?",
            "expected": "get_current_time",
        },
        {
            "question": "What's the temperature in Mumbai?",
            "expected": "get_weather",
        },
        {
            "question": "Find the latest news about NVIDIA.",
            "expected": "web_search",
        },
        {
            "question": "Search online for the latest cricket match update.",
            "expected": "web_search",
        },
        {
            "question": "What is photosynthesis?",
            "expected": None,
        },
    ]

    correct = 0

    print("\n===== Tool Selection Evaluation =====\n")

    for index, case in enumerate(
        test_cases,
        start=1,
    ):
        question = case["question"]
        expected = case["expected"]

        try:
            response = llm.generate(
                [
                    {
                        "role": "user",
                        "content": question,
                    }
                ],
                tools=[
                    tool.schema()
                    for tool in tools.values()
                ],
                tool_choice="auto",
            )

            actual = None

            if response.tool_calls:
                actual = (
                    response.tool_calls[0]
                    .function.name
                )

            passed = actual == expected

            if passed:
                correct += 1

            print(f"Test {index}: "
                  f"{'PASS' if passed else 'FAIL'}")
            print(f"Question: {question}")
            print(f"Expected: {expected}")
            print(f"Actual:   {actual}")
            print()

        except Exception as exc:
            print(f"Test {index}: ERROR")
            print(f"Question: {question}")
            print(f"Error: {exc}")
            print()

    total = len(test_cases)

    accuracy = (
        correct / total
    ) * 100

    print("======================================")
    print(f"Correct: {correct}/{total}")
    print(
        f"Tool-selection accuracy: "
        f"{accuracy:.2f}%"
    )
    print("======================================")


if __name__ == "__main__":
    main()