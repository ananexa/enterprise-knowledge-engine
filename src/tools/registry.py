import ast
import operator
from typing import Callable, Dict
from src.tools.web_search import run_web_search

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Num):
        return float(node.n)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Unsupported mathematical expression.")


def run_calculator(expression: str) -> str:
    """Safely evaluate basic arithmetic expressions without using eval()."""
    try:
        cleaned = expression.strip()
        tree = ast.parse(cleaned, mode="eval")
        result = _safe_eval(tree.body)
        return f"Calculation Result ({cleaned}) = {result}"
    except Exception as exc:
        return f"Calculator error: {str(exc)}"


TOOL_REGISTRY: Dict[str, Callable[[str], str]] = {
    "web_search": run_web_search,
    "calculator": run_calculator,
}


def execute_tool(tool_name: str, tool_input: str) -> str:
    """Dispatch execution to the requested tool."""
    tool_fn = TOOL_REGISTRY.get(tool_name)
    if not tool_fn:
        return f"Requested tool '{tool_name}' is not available."
    return tool_fn(tool_input)