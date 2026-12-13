"""설정 파일이나 명령행에서 받은 '글자로 된 수식'을 계산할 수 있는 함수로 바꾼다.

예)  make_function("x**3/3 - x")  →  f(x) 를 계산하는 파이썬 함수
     f(2.0) = 0.666..., f(np.array([0, 1, 2])) = array([0, -0.666..., 0.666...])

왜 필요한가
  data/scenes.json 의 함수나 --func 옵션으로 받은 함수는 글자(문자열)이다.
  이것을 계산하려면 파이썬 코드로 실행해야 하는데, 그냥 eval() 하면
  "__import__('os').remove(...)" 같은 위험한 코드도 실행될 수 있다.

안전하게 만드는 방법
  1) ast(파이썬 문법 분석기)로 수식을 '문법 나무'로 쪼갠다.
  2) 나무의 모든 조각이 사칙연산·거듭제곱·함수 호출·숫자·이름 중 하나인지 검사한다.
  3) 이름은 허용 목록(sin, cos, exp, pi, ...)과 변수(x 또는 t)만 통과시킨다.
  4) 파이썬 기본 기능(__builtins__)을 비운 상태로 계산한다.
"""
import ast

import numpy as np

# 수식에서 쓸 수 있는 이름 → 실제 numpy 함수·상수.
# numpy 함수를 쓰기 때문에 숫자 하나뿐 아니라 배열 전체도 한 번에 계산할 수 있다.
ALLOWED_NAMES = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "arcsin": np.arcsin, "arccos": np.arccos, "arctan": np.arctan,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "exp": np.exp, "log": np.log, "ln": np.log, "log10": np.log10,
    "sqrt": np.sqrt, "abs": np.abs,
    "pi": np.pi, "e": np.e,
}

# 허용하는 문법 조각 종류: 수식 전체, 이항 연산(+ - * / ** %), 단항 연산(-x, +x),
# 함수 호출, 이름, 숫자.  속성 접근(x.real), 리스트([x]), 람다 등은 여기에 없으므로 거부된다.
ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load, ast.Constant,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd, ast.Mod,
)


def make_function(expr, var="x"):
    """수식 문자열을 numpy 배열도 받을 수 있는 함수로 바꾼다.

    매개변수
        expr : 수식 문자열. 예) "x**2", "x^2 + sin(pi*x)", "t*(4 - t)"
               학생들이 익숙한 '^'(거듭제곱)도 쓸 수 있게 '**'로 바꿔 준다.
        var  : 변수 이름 (기본 "x", 장면④의 속도 함수는 "t")
    반환값
        f(value) 함수. value가 숫자면 float, 배열이면 같은 모양의 배열을 돌려준다.
    예외
        허용하지 않는 문법이나 이름이 있으면 ValueError, 문법이 틀리면 SyntaxError
    """
    source = expr.replace("^", "**")
    tree = ast.parse(source, mode="eval")          # 수식을 문법 나무로 분해

    # 나무의 모든 조각을 하나씩 검사한다.
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            raise ValueError(f"수식에 쓸 수 없는 문법이 있습니다: {expr}")
        if isinstance(node, ast.Name) and node.id not in ALLOWED_NAMES and node.id != var:
            raise ValueError(f"알 수 없는 이름 '{node.id}' (변수는 {var}만 사용): {expr}")

    code = compile(tree, "<expr>", "eval")         # 검사를 통과한 나무만 실행 가능한 코드로 바꾼다

    def f(value):
        # 파이썬 기본 기능은 비우고({"__builtins__": {}}), 허용한 이름과 변수 값만 넘겨 계산한다.
        result = eval(code, {"__builtins__": {}}, {**ALLOWED_NAMES, var: value})
        result = np.asarray(result, dtype=float)
        # 상수 함수(예: "3")는 입력 배열과 상관없이 숫자 하나가 나오므로, 입력과 같은 모양으로 늘려 준다.
        if result.shape != np.shape(value):
            result = np.full(np.shape(value), float(result))
        # 입력이 숫자 하나(0차원)면 float로, 배열이면 배열 그대로 돌려준다.
        return result if result.ndim else float(result)

    f.expr = expr      # 나중에 어떤 수식이었는지 확인할 수 있도록 원래 글자를 붙여 둔다
    return f


def pretty(expr):
    """화면 표시용으로 수식을 읽기 쉽게 바꾼다.

    예) "x**2"   → "x²"
        "2*x"    → "2x"      (숫자 바로 뒤의 곱하기 기호는 생략)
        "x*y"    → "x·y"     (나머지 곱하기는 가운뎃점)
        "x - 1"  → "x − 1"   (하이픈 대신 수학 기호 마이너스)
    설정 파일에 label(이름표)이 없을 때, 예를 들어 --func 로 함수를 바꿨을 때 쓴다.
    """
    text = expr.replace("**2", "²").replace("**3", "³").replace("**4", "⁴").replace("^2", "²").replace("^3", "³")
    for d in "0123456789":
        text = text.replace(f"{d}*", d)
    return text.replace("*", "·").replace("-", "−")
