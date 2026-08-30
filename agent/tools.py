import ast
import operator
from datetime import datetime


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
            raise ValueError(
                "Expression cannot be empty."
            )

        try:
            tree = ast.parse(
                expression,
                mode="eval",
            )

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

            raise ValueError(
                "Only numeric values are allowed."
            )

        if isinstance(node, ast.BinOp):
            operator_function = self.operators.get(
                type(node.op)
            )

            if operator_function is None:
                raise ValueError(
                    "Operator is not supported."
                )

            left = self._evaluate(node.left)
            right = self._evaluate(node.right)

            return operator_function(left, right)

        if isinstance(node, ast.UnaryOp):
            operator_function = self.operators.get(
                type(node.op)
            )

            if operator_function is None:
                raise ValueError(
                    "Unary operator is not supported."
                )

            operand = self._evaluate(node.operand)

            return operator_function(operand)

        raise ValueError(
            "Only mathematical expressions are allowed."
        )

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
                                "The mathematical expression "
                                "to evaluate."
                            ),
                        }
                    },
                    "required": ["expression"],
                },
            },
        }


class CurrentTimeTool:
    def run(self) -> str:
        current_time = datetime.now()

        return current_time.strftime(
            "%I:%M %p"
        )

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": "get_current_time",
                "description": (
                    "Get the current local time."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            },
        }