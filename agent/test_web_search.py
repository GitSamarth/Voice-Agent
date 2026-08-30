from agent.tools import WebSearchTool


def main():
    search = WebSearchTool()

    print("Testing web search...")

    result = search.run(
        "latest OpenAI news"
    )

    print(result)

    print("\nTesting schema...")

    print(search.schema())


if __name__ == "__main__":
    main()