from agent.tools import CalculatorTool


def main():
    calculator = CalculatorTool()

    test_expressions = [
        "25 * 48",
        "100 / 4",
        "10 + 5 * 2",
        "(10 + 5) * 2",
        "2 ** 10",
        "-5 + 10",
    ]

    for expression in test_expressions:
        result = calculator.run(expression)

        print(
            f"{expression} = {result}"
        )

    print("\nTesting unsafe expression...")

    try:
        calculator.run("__import__('os')")
    except ValueError as exc:
        print("Blocked:", exc)

    print("\nTesting tool schema...")

    schema = calculator.schema()

    print(schema)


if __name__ == "__main__":
    main()