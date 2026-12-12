"""설정 파일이나 명령행에서 받은 수식 문자열을 계산 가능한 함수로 바꾼다.

예) make_function("x**3/3 - x")  ->  f(x)
허용한 이름(sin, cos, exp, pi, ...)과 변수만 쓸 수 있어서 임의 코드는 실행되지 않는다.
"""
import ast

import numpy as np

ALLOWED_NAMES = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "arcsin": np.arcsin, "arccos": np.arccos, "arctan": np.arctan,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "exp": np.exp, "log": np.log, "ln": np.log, "log10": np.log10,
    "sqrt": np.sqrt, "abs": np.abs,
    "pi": np.pi, "e": np.e,
}

# 산술 연산과 함수 호출만 허용 (속성 접근, 람다, 리스트 등은 거부)
ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load, ast.Constant,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd, ast.Mod,
)


def make_function(expr, var="x"):
    """수식 문자열 -> numpy 배열을 받는 함수. '^'는 거듭제곱으로 바꿔 준다."""
    source = expr.replace("^", "**")
    tree = ast.parse(source, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            raise ValueError(f"수식에 쓸 수 없는 문법이 있습니다: {expr}")
        if isinstance(node, ast.Name) and node.id not in ALLOWED_NAMES and node.id != var:
            raise ValueError(f"알 수 없는 이름 '{node.id}' (변수는 {var}만 사용): {expr}")
    code = compile(tree, "<expr>", "eval")

    def f(value):
        result = eval(code, {"__builtins__": {}}, {**ALLOWED_NAMES, var: value})
        result = np.asarray(result, dtype=float)
        if result.shape != np.shape(value):  # 상수 함수(예: "3")도 배열로 맞춘다
            result = np.full(np.shape(value), float(result))
        return result if result.ndim else float(result)

    f.expr = expr
    return f


def pretty(expr):
    """화면 표시용으로 수식을 읽기 쉽게 바꾼다. 예) x**2 -> x², 2*x -> 2x"""
    text = expr.replace("**2", "²").replace("**3", "³").replace("**4", "⁴").replace("^2", "²").replace("^3", "³")
    for d in "0123456789":
        text = text.replace(f"{d}*", d)
    return text.replace("*", "·").replace("-", "−")
