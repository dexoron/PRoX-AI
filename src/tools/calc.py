import ast
import math
import operator
import re

from common import BOT_NAME

CALC_CALL_OPEN = "<calc>"
CALC_CALL_CLOSE = "</calc>"
CALC_RESULT_OPEN = "<calc_result>"
CALC_RESULT_CLOSE = "</calc_result>"

MAX_EXPRESSION_LENGTH = 300
MAX_DEPTH = 32
MAX_EXPONENT = 100
MAX_ABS_VALUE = 10**100

CALC_CALL_RE = re.compile(
    rf"<calc>([^<>]{{1,{MAX_EXPRESSION_LENGTH}}})</calc>",
    re.DOTALL,
)

OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


CALC_INSTRUCTIONS = (
    "When you need to perform a calculation, "
    "output exactly <calc>expression</calc> and nothing else. "
    "After the user provides a <calc_result>, "
    "use it to give a clear answer in English. "
    "Do not invent results if a calculation fails."
)


def calc_system(model_name: str = BOT_NAME) -> str:
    return f"You are {model_name}, an AI assistant with access to a calculator. " + CALC_INSTRUCTIONS


def calc_call(query: str) -> str:
    return f"{CALC_CALL_OPEN}{query}{CALC_CALL_CLOSE}"


def format_calc_result(expression: str, value: int | float) -> str:
    return f"{CALC_RESULT_OPEN}\n{expression} = {value}\n{CALC_RESULT_CLOSE}"


def format_calc_error(message: str) -> str:
    return (
        f"{CALC_RESULT_OPEN}\n"
        f"Calculation failed: {message.strip()}\n"
        f"{CALC_RESULT_CLOSE}"
    )


def extract_calc_call(text: str) -> str | None:
    match = CALC_CALL_RE.search(text)

    if not match:
        return None

    return match.group(1)


def calculate(expression: str) -> dict[str, str | int | float]:
    try:
        if len(expression) > MAX_EXPRESSION_LENGTH:
            raise ValueError("Expression is too long")

        expression = expression.strip()

        if not expression:
            raise ValueError("Expression is empty")

        tree = ast.parse(expression, mode="eval")
        value = _eval_node(tree.body)

    except (SyntaxError, ValueError, ArithmeticError, RecursionError) as exc:
        raise RuntimeError(str(exc)) from exc

    return {
        "expression": expression,
        "value": value,
        "result": format_calc_result(expression, value),
    }


def _validate_number(value: object) -> int | float:
    if type(value) in (int, float):
        if type(value) is float and not math.isfinite(value):
            raise ValueError("Number must be finite")

        if abs(value) > MAX_ABS_VALUE:
            raise ValueError("Number is too large")

        return value
    else:
        raise ValueError("Invalid type")


def _eval_node(node: ast.AST, depth: int = 0) -> int | float:
    if depth > MAX_DEPTH:
        raise ValueError("Maximum recursion depth exceeded")

    if isinstance(node, ast.Constant):
        return _validate_number(node.value)

    elif isinstance(node, ast.BinOp):
        if type(node.op) in OPERATORS:
            op = OPERATORS[type(node.op)]
        else:
            raise ValueError("Unsupported operator")

        num1 = _eval_node(node.left, depth + 1)
        num2 = _eval_node(node.right, depth + 1)

        if op is operator.pow and abs(num2) > MAX_EXPONENT:
            raise ValueError("Exponent is too large")

        result = _validate_number(op(num1, num2))
        return result

    elif isinstance(node, ast.UnaryOp):
        if type(node.op) in OPERATORS:
            op = OPERATORS[type(node.op)]
        else:
            raise ValueError("Unsupported operator")

        num = _eval_node(node.operand, depth + 1)
        result = _validate_number(op(num))

        return result

    raise ValueError("Unsupported expression")
