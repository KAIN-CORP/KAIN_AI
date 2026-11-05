"""Run a tiny Python subset in a separate process with a hard timeout."""

import ast
import subprocess
import sys


class UnsafeCodeError(ValueError):
    pass


ALLOWED = (ast.Module, ast.Expr, ast.Assign, ast.Name, ast.Load, ast.Store, ast.Constant,
           ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
           ast.Mod, ast.Pow, ast.USub, ast.UAdd, ast.Compare, ast.Eq, ast.NotEq,
           ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.BoolOp, ast.And, ast.Or, ast.If,
           ast.IfExp, ast.List, ast.Tuple, ast.Dict, ast.Subscript, ast.Slice,
           ast.For, ast.AugAssign, ast.Load, ast.Store, ast.Pass, ast.Call)


def run_code(source: str, timeout_seconds: float = 2.0, max_output_chars: int = 4000) -> str:
    if len(source) > 20000:
        raise UnsafeCodeError("Code is limited to 20,000 characters.")
    tree = ast.parse(source, mode="exec")
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED):
            raise UnsafeCodeError(f"This code feature is not allowed: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise UnsafeCodeError("Special Python names are not allowed.")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id == "print"):
            raise UnsafeCodeError("Only print() calls are allowed.")
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and abs(node.value) > 1_000_000:
            raise UnsafeCodeError("Numeric constants are limited to one million.")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if not isinstance(node.right, ast.Constant) or not isinstance(node.right.value, int) or abs(node.right.value) > 10:
                raise UnsafeCodeError("Powers are limited to small integer exponents.")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            constant = node.left if isinstance(node.left, ast.Constant) else node.right
            if isinstance(constant, ast.Constant) and isinstance(constant.value, (int, str)) and abs(constant.value if isinstance(constant.value, int) else len(constant.value)) > 10000:
                raise UnsafeCodeError("Multiplication is limited to small values.")
        if isinstance(node, ast.For) and (not isinstance(node.iter, (ast.List, ast.Tuple)) or len(node.iter.elts) > 1000):
            raise UnsafeCodeError("Loops must use a literal list or tuple of at most 1,000 items.")
    # Keep the child namespace empty of built-ins; imports, files, and sockets cannot be reached.
    wrapper = "import ast,sys\nt=ast.parse(sys.stdin.read())\nexec(compile(t,'<safe>','exec'), {'__builtins__': {'print': print}}, {})"
    try:
        result = subprocess.run([sys.executable, "-I", "-c", wrapper], input=source,
                                text=True, capture_output=True, timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        return "Stopped: the code exceeded its time limit."
    output = (result.stdout + result.stderr).strip()
    return output[:max_output_chars] if output else "Finished."

