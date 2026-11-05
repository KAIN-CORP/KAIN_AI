"""Human-visible coding exercises scored by a restricted AST interpreter.

Generated code is never passed to Python exec/eval or a shell. The evaluator
accepts small, pure functions with arithmetic, comparisons, branches, bounded
for-loops, and an allowlist of bounded built-ins.
"""

from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class CodingTask:
    name: str
    prompt: str
    cases: tuple[tuple[tuple[Any, ...], Any], ...]
    transfer_cases: tuple[tuple[tuple[Any, ...], Any], ...]


TASKS = (
    CodingTask("add", "Write add(a, b) that returns the sum of a and b.",
               (((2, 3), 5), ((-4, 11), 7), ((0, 0), 0)),
               (((1200, -875), 325), ((-999, -1), -1000), ((42, 0), 42))),
    CodingTask("is_even", "Write is_even(n) that returns True only when n is even.",
               (((0,), True), ((13,), False), ((-6,), True), ((-3,), False)),
               (((2,), True), ((-101,), False), ((1000000,), True))),
    CodingTask("clamp", "Write clamp(value, low, high), returning low if value is below low, high if above high, otherwise value.",
               (((5, 0, 10), 5), ((-2, 0, 10), 0), ((12, 0, 10), 10), ((0, 0, 10), 0)),
               (((-50, -8, 7), -8), ((3, 3, 9), 3), ((18, -4, 18), 18))),
    CodingTask("average", "Write average(values), returning the arithmetic mean, or None when values is empty.",
               ((([2, 4, 6],), 4), (([5],), 5), (([],), None), (([-2, 2],), 0)),
               ((([1, 2, 3, 4, 5],), 3), (([-5, -2],), -3.5), (([8, 8, 8, 8],), 8))),
    CodingTask("max_of_three", "Write max_of_three(a, b, c) that returns the largest of three numbers.",
               (((3, 9, 1), 9), ((-2, -5, -1), -1), ((4, 4, 2), 4), ((0, 0, 0), 0)),
               (((-90, -90, -91), -90), ((-8, 30, 0), 30), ((12, 12, 12), 12))),
    CodingTask("sum_to_n", "Write sum_to_n(n) that returns the sum of the integers from 1 through n, or 0 when n is below 1.",
               (((0,), 0), ((1,), 1), ((5,), 15)),
               (((-4,), 0), ((17,), 153), ((100,), 5050))),
    CodingTask("count_positive", "Write count_positive(values) that returns how many numbers in the list are greater than zero.",
               ((([1, -2, 3],), 2), (([],), 0), (([-1, 0, -5],), 0)),
               ((([0, 4, 6, -3],), 2), (([9],), 1), (([-2, 5, -1, 8, 0],), 2))),
)


class UnsafeCode(ValueError):
    """The submitted program used syntax outside the safe subset."""


_BINOPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_CMPOPS: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}
_SAFE_CALLS: dict[str, Callable[..., Any]] = {
    "abs": abs, "min": min, "max": max, "sum": sum, "len": len, "round": round,
}


class _ReturnValue(Exception):
    def __init__(self, value: Any):
        self.value = value


class SafeFunction:
    MAX_RUNTIME_STEPS = 10_000
    MAX_LOOP_ITERATIONS = 1_000

    def __init__(self, source: str, expected_name: str):
        if len(source) > 8_000:
            raise UnsafeCode("solution is too long (limit 8,000 characters)")
        try:
            module = ast.parse(source, mode="exec")
        except SyntaxError as exc:
            raise ValueError(f"syntax error at line {exc.lineno}: {exc.msg}") from exc
        if len(list(ast.walk(module))) > 400:
            raise UnsafeCode("solution is too complex (limit 400 syntax nodes)")
        functions = [node for node in module.body if isinstance(node, ast.FunctionDef)]
        if len(module.body) != 1 or len(functions) != 1:
            raise UnsafeCode("submit exactly one function definition and no top-level statements")
        fn = functions[0]
        if (fn.name != expected_name or fn.decorator_list or fn.returns is not None
                or fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs or fn.args.defaults):
            raise UnsafeCode(f"expected a plain function named {expected_name} with positional arguments")
        if any(arg.annotation is not None for arg in fn.args.args):
            raise UnsafeCode("type annotations are not supported")
        self.function = fn
        self._validate(fn)

    def _validate(self, node: ast.AST) -> None:
        safe_nodes = (
            ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign, ast.If, ast.For, ast.Pass,
            ast.Name, ast.Load, ast.Store, ast.Constant, ast.List, ast.Tuple, ast.BinOp,
            ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Call, ast.Subscript,
            ast.Slice, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
            ast.UAdd, ast.USub, ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt,
            ast.LtE, ast.Gt, ast.GtE,
        )
        if not isinstance(node, safe_nodes):
            raise UnsafeCode(f"syntax is not allowed: {type(node).__name__}")
        if isinstance(node, ast.FunctionDef) and node.name.startswith("__"):
            raise UnsafeCode("dunder names are not allowed")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise UnsafeCode("dunder names are not allowed")
        if isinstance(node, ast.Assign):
            if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                raise UnsafeCode("assignments must target one simple local variable")
        if isinstance(node, ast.For):
            if not isinstance(node.target, ast.Name) or node.orelse:
                raise UnsafeCode("for-loops need one simple target and cannot have an else clause")
            if isinstance(node.iter, ast.Call):
                if (not isinstance(node.iter.func, ast.Name) or node.iter.func.id != "range"
                        or node.iter.keywords or not 1 <= len(node.iter.args) <= 3):
                    raise UnsafeCode("for-loops may call range with 1 to 3 positional arguments only")
                for argument in node.iter.args:
                    self._validate(argument)
            else:
                self._validate(node.iter)
            self._validate(node.target)
            for statement in node.body:
                self._validate(statement)
            return
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_CALLS or node.keywords:
                raise UnsafeCode("only calls to abs/min/max/sum/len/round are allowed")
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            raise UnsafeCode("slices are not supported")
        for child in ast.iter_child_nodes(node):
            self._validate(child)

    def __call__(self, *args: Any) -> Any:
        expected = len(self.function.args.args)
        if len(args) != expected:
            raise TypeError(f"expected {expected} arguments, got {len(args)}")
        self.env = {arg.arg: value for arg, value in zip(self.function.args.args, args)}
        self._runtime_steps = self.MAX_RUNTIME_STEPS
        try:
            self._run_statements(self.function.body)
        except _ReturnValue as result:
            return result.value
        return None

    def _run_statements(self, statements: list[ast.stmt]) -> None:
        for statement in statements:
            self._tick()
            if isinstance(statement, ast.Return):
                raise _ReturnValue(None if statement.value is None else self._expr(statement.value))
            if isinstance(statement, ast.Assign):
                self.env[statement.targets[0].id] = self._expr(statement.value)
            elif isinstance(statement, ast.If):
                self._run_statements(statement.body if self._expr(statement.test) else statement.orelse)
            elif isinstance(statement, ast.For):
                for value in self._for_values(statement.iter):
                    self.env[statement.target.id] = value
                    self._run_statements(statement.body)
            elif not isinstance(statement, ast.Pass):
                raise UnsafeCode(f"statement is not allowed: {type(statement).__name__}")

    def _expr(self, node: ast.expr) -> Any:
        self._tick()
        if isinstance(node, ast.Constant):
            if not (node.value is None or isinstance(node.value, (bool, int, float, str))):
                raise UnsafeCode("unsupported constant type")
            if isinstance(node.value, (int, float, str)) and len(str(node.value)) > 512:
                raise UnsafeCode("constant is too large")
            return node.value
        if isinstance(node, ast.Name):
            if node.id in self.env:
                return self.env[node.id]
            if node.id in _SAFE_CALLS:
                return _SAFE_CALLS[node.id]
            raise ValueError(f"unknown name: {node.id}")
        if isinstance(node, (ast.List, ast.Tuple)):
            values = [self._expr(item) for item in node.elts]
            return values if isinstance(node, ast.List) else tuple(values)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left, right = self._expr(node.left), self._expr(node.right)
            if isinstance(node.op, ast.Mult) and isinstance(left, (str, list, tuple)) and isinstance(right, int):
                if right > 1024 or right < -1024:
                    raise ValueError("sequence repetition limit exceeded")
            if isinstance(node.op, ast.Mult) and isinstance(right, (str, list, tuple)) and isinstance(left, int):
                if left > 1024 or left < -1024:
                    raise ValueError("sequence repetition limit exceeded")
            return self._bounded(_BINOPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp):
            value = self._expr(node.operand)
            if isinstance(node.op, ast.USub): return -value
            if isinstance(node.op, ast.UAdd): return +value
            if isinstance(node.op, ast.Not): return not value
        if isinstance(node, ast.BoolOp):
            result = self._expr(node.values[0])
            for item in node.values[1:]:
                if isinstance(node.op, ast.And):
                    if not result:
                        return result
                elif result:
                    return result
                result = self._expr(item)
            return result
        if isinstance(node, ast.Compare):
            left = self._expr(node.left)
            for op, comparator in zip(node.ops, node.comparators):
                right = self._expr(comparator)
                if type(op) not in _CMPOPS or not _CMPOPS[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return self._expr(node.body if self._expr(node.test) else node.orelse)
        if isinstance(node, ast.Call):
            fn = _SAFE_CALLS[node.func.id]
            return self._bounded(fn(*(self._expr(arg) for arg in node.args)))
        if isinstance(node, ast.Subscript):
            container, index = self._expr(node.value), self._expr(node.slice)
            if not isinstance(index, int):
                raise ValueError("only integer indexing is allowed")
            return container[index]
        raise UnsafeCode(f"expression is not supported: {type(node).__name__}")

    def _for_values(self, iterator: ast.expr):
        if isinstance(iterator, ast.Call):
            values = [self._expr(argument) for argument in iterator.args]
            if any(type(value) is not int for value in values):
                raise UnsafeCode("range arguments must be integers")
            if any(abs(value) > 1_000_000 for value in values):
                raise UnsafeCode("range argument limit exceeded")
            try:
                result = range(*values)
            except ValueError as exc:
                raise UnsafeCode(str(exc)) from exc
            if len(result) > self.MAX_LOOP_ITERATIONS:
                raise UnsafeCode(f"range exceeds {self.MAX_LOOP_ITERATIONS} iterations")
            return result
        values = self._expr(iterator)
        if not isinstance(values, (list, tuple)):
            raise UnsafeCode("for-loops may iterate only over range or a list/tuple input")
        if len(values) > self.MAX_LOOP_ITERATIONS:
            raise UnsafeCode(f"input iteration exceeds {self.MAX_LOOP_ITERATIONS} items")
        return values

    def _tick(self) -> None:
        self._runtime_steps -= 1
        if self._runtime_steps < 0:
            raise UnsafeCode(f"execution budget exceeded ({self.MAX_RUNTIME_STEPS} steps)")

    @staticmethod
    def _bounded(value: Any) -> Any:
        if isinstance(value, int) and value.bit_length() > 4096:
            raise ValueError("integer size limit exceeded")
        if isinstance(value, float) and (value != value or abs(value) == float("inf")):
            raise ValueError("non-finite numeric result")
        if isinstance(value, (str, list, tuple)) and len(value) > 4096:
            raise ValueError("result size limit exceeded")
        return value


def extract_function_source(answer: str, function_name: str) -> str:
    """Extract a single Python fenced block when present; otherwise use answer."""
    match = re.search(r"```(?:python|py)?\s*\n(.*?)```", answer, flags=re.IGNORECASE | re.DOTALL)
    source = match.group(1).strip() if match else answer.strip()
    # Accept optional prose before a recognizable function by starting at def.
    if not source.lstrip().startswith("def "):
        position = source.find(f"def {function_name}(")
        if position >= 0:
            source = source[position:]
    return source


def score_cases(
    answer: str,
    task: CodingTask,
    cases: tuple[tuple[tuple[Any, ...], Any], ...],
    label: str,
) -> tuple[bool, str]:
    source = extract_function_source(answer, task.name)
    try:
        function = SafeFunction(source, task.name)
        failures = []
        for index, (args, expected) in enumerate(cases, start=1):
            try:
                actual = function(*args)
                if actual != expected:
                    failures.append(f"case {index}: expected {expected!r}, got {actual!r}")
            except Exception as exc:
                failures.append(f"case {index}: {type(exc).__name__}: {exc}")
        if failures:
            return False, "; ".join(failures)
        return True, f"passed all {len(cases)} {label} cases"
    except (UnsafeCode, ValueError) as exc:
        return False, f"not scored: {exc}"


def score_solution(answer: str, task: CodingTask) -> tuple[bool, str]:
    """Score the core exercise cases used for initial practice."""
    return score_cases(answer, task, task.cases, "core")


def score_transfer(answer: str, task: CodingTask) -> tuple[bool, str]:
    """Score fresh inputs reserved for testing transfer beyond the core examples."""
    return score_cases(answer, task, task.transfer_cases, "unseen transfer")
