from agent.tools import WeatherTool


def main():
    weather = WeatherTool()

    print("Testing weather...")

    result = weather.run("Patiala")

    print(result)

    print("\nTesting schema...")

    print(weather.schema())


if __name__ == "__main__":
    main()