from agent.tools import (
    CalculatorTool,
    CurrentTimeTool,
)


def main():
    calculator = CalculatorTool()
    current_time = CurrentTimeTool()

    # -------------------------
    # Calculator tests
    # -------------------------

    test_expressions = [
        "25 * 48",
        "100 / 4",
        "10 + 5 * 2",
        "(10 + 5) * 2",
        "2 ** 10",
        "-5 + 10",
    ]

    print("Calculator tests:")

    for expression in test_expressions:
        result = calculator.run(expression)

        print(
            f"{expression} = {result}"
        )

    # -------------------------
    # Security test
    # -------------------------

    print("\nTesting unsafe expression...")

    try:
        calculator.run(
            "__import__('os')"
        )
    except ValueError as exc:
        print("Blocked:", exc)

    # -------------------------
    # Calculator schema
    # -------------------------

    print("\nCalculator schema:")

    print(
        calculator.schema()
    )

    # -------------------------
    # Current time
    # -------------------------

    print("\nCurrent time:")

    print(
        current_time.run()
    )

    # -------------------------
    # Current time schema
    # -------------------------

    print("\nCurrent time schema:")

    print(
        current_time.schema()
    )


if __name__ == "__main__":
    main()