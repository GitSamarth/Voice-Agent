import ast
import operator
import os
from datetime import datetime

import requests
from dotenv import load_dotenv
from tavily import TavilyClient


class CalculatorTool:
    def __init__(self):
        self.operators = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
            ast.FloorDiv: operator.floordiv,
            ast.Mod: operator.mod,
            ast.Pow: operator.pow,
            ast.USub: operator.neg,
            ast.UAdd: operator.pos,
        }

    def run(self, expression: str) -> str:
        if not expression or not expression.strip():
            raise ValueError("Expression cannot be empty.")

        try:
            tree = ast.parse(expression, mode="eval")
            result = self._evaluate(tree.body)
        except (
            SyntaxError,
            ValueError,
            TypeError,
            ZeroDivisionError,
            OverflowError,
        ) as exc:
            raise ValueError(
                f"Invalid mathematical expression: {expression}"
            ) from exc

        return str(result)

    def _evaluate(self, node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value

            raise ValueError("Only numeric values are allowed.")

        if isinstance(node, ast.BinOp):
            operator_function = self.operators.get(type(node.op))

            if operator_function is None:
                raise ValueError("Operator is not supported.")

            left = self._evaluate(node.left)
            right = self._evaluate(node.right)

            return operator_function(left, right)

        if isinstance(node, ast.UnaryOp):
            operator_function = self.operators.get(type(node.op))

            if operator_function is None:
                raise ValueError("Unary operator is not supported.")

            operand = self._evaluate(node.operand)

            return operator_function(operand)

        raise ValueError("Only mathematical expressions are allowed.")

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": "calculator",
                "description": (
                    "Evaluate a mathematical expression "
                    "using basic arithmetic operators."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": (
                                "The mathematical expression to evaluate."
                            ),
                        }
                    },
                    "required": ["expression"],
                },
            },
        }


class CurrentTimeTool:
    def run(self) -> str:
        return datetime.now().strftime("%I:%M %p")

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": "get_current_time",
                "description": "Get the current local time.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            },
        }


class WeatherTool:
    def __init__(self):
        load_dotenv()

        self.api_key = os.getenv("OPENWEATHER_API_KEY")

        if not self.api_key:
            raise ValueError(
                "OPENWEATHER_API_KEY is not set. "
                "Add it to your .env file."
            )

        self.base_url = (
            "https://api.openweathermap.org/data/2.5/weather"
        )

    def run(self, city: str) -> str:
        if not city or not city.strip():
            raise ValueError("City cannot be empty.")

        response = requests.get(
            self.base_url,
            params={
                "q": city.strip(),
                "appid": self.api_key,
                "units": "metric",
            },
            timeout=10,
        )

        if response.status_code == 404:
            raise ValueError(
                f"Weather location not found: {city}"
            )

        response.raise_for_status()

        data = response.json()

        weather = data["weather"][0]
        temperature = data["main"]["temp"]
        feels_like = data["main"]["feels_like"]
        humidity = data["main"]["humidity"]

        return (
            f"Weather in {data['name']}: "
            f"{weather['description']}, "
            f"{temperature:.1f}°C, "
            f"feels like {feels_like:.1f}°C, "
            f"humidity {humidity}%."
        )

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": (
                    "Get the current weather for a city."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {
                            "type": "string",
                            "description": "City name.",
                        }
                    },
                    "required": ["city"],
                },
            },
        }


class WebSearchTool:
    def __init__(self):
        load_dotenv()

        api_key = os.getenv("TAVILY_API_KEY")

        if not api_key:
            raise ValueError(
                "TAVILY_API_KEY is not set. "
                "Add it to your .env file."
            )

        self.client = TavilyClient(api_key=api_key)

    def run(self, query: str) -> str:
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        response = self.client.search(
            query=query.strip(),
            search_depth="basic",
            max_results=5,
            include_answer=False,
        )

        results = response.get("results", [])

        if not results:
            return "No relevant web search results were found."

        formatted_results = []

        for index, result in enumerate(results, start=1):
            title = result.get("title", "Untitled")
            url = result.get("url", "")
            content = result.get("content", "")

            formatted_results.append(
                f"{index}. {title}\n"
                f"Source: {url}\n"
                f"Summary: {content}"
            )

        return "\n\n".join(formatted_results)

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": (
                    "Search the web for current or "
                    "up-to-date information."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": (
                                "A concise web search query."
                            ),
                        }
                    },
                    "required": ["query"],
                },
            },
        }