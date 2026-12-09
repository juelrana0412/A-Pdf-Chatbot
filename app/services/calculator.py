
import ast
import operator
import math


class Calculator:

    OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
    }

    FUNCTIONS = {
        "sqrt": math.sqrt,
        "log": math.log,
        "log10": math.log10,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "exp": math.exp,
        "abs": abs,
    }

    def calculate(self, expression):

        try:
            tree = ast.parse(expression, mode="eval")
            result = self._evaluate(tree.body)

            return {
                "success": True,
                "expression": expression,
                "result": result,
            }

        except (ValueError, TypeError, ZeroDivisionError,
                OverflowError, SyntaxError, KeyError) as error:

            return {
                "success": False,
                "expression": expression,
                "error": str(error),
            }

    def _evaluate(self, node):

        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return node.value
            raise ValueError("Only numeric values are allowed.")

        if isinstance(node, ast.BinOp):
            operation = self.OPERATORS.get(type(node.op))

            if operation is None:
                raise ValueError("Unsupported operator.")

            left = self._evaluate(node.left)
            right = self._evaluate(node.right)

            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent is too large.")

            result = operation(left, right)

            if isinstance(result, (int, float)) and abs(result) > 1e100:
                raise ValueError("Result is too large.")

            return result

        if isinstance(node, ast.UnaryOp):
            value = self._evaluate(node.operand)

            if isinstance(node.op, ast.UAdd):
                return value

            if isinstance(node.op, ast.USub):
                return -value

            raise ValueError("Unsupported unary operator.")

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Invalid function call.")

            function = self.FUNCTIONS.get(node.func.id)

            if function is None or node.keywords:
                raise ValueError("Unsupported function.")

            args = [self._evaluate(arg) for arg in node.args]

            return function(*args)

        raise ValueError("Unsupported mathematical expression.")

if __name__ == "__main__":

    calculator = Calculator()

    test_expressions = [
        "10 + 20",
        "100 / 5",
        "2 ** 3",
        "sqrt(144)",
        "log10(100)",
        "(10 + 5) * 2",
    ]

    for expression in test_expressions:
        result = calculator.calculate(expression)
        print(result)
