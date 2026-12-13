"""수치 모듈 자동 테스트.  실행: python src/test_numerics.py   (pytest가 있으면 pytest src 로도 실행 가능)

목적: AI 도구로 만든 코드 초안을 그대로 믿지 않고, '답을 이미 아는 경우'와 비교해 검증한다.
  - 손으로 계산한 값 (예: x², n = 4 의 왼쪽 합 = 1.75)
  - 공식이 오차 없이 정확해야 하는 경우 (예: 사다리꼴은 직선에서, 심프슨은 3차식까지 정확)
  - 믿을 수 있는 기준과의 비교 (예: 직접 푼 최소제곱법 = numpy.polyfit)
  - 위험한 입력을 막는지 (수식 변환기)
각 test_ 함수는 조건이 틀리면 AssertionError를 낸다. 맨 아래 코드가 모든 테스트를 실행하고 결과를 출력한다.
"""
import math
import sys

import numpy as np

from functions import make_function
from numerics import (
    backward_diff, central_diff, convergence_order, cumulative_trapezoid, forward_diff, least_squares_line,
    riemann_sum, second_derivative, simpson, third_derivative, trapezoid,
)


def close(a, b, tol=1e-12):
    """a와 b가 거의 같은지 확인한다. 실수 계산에는 아주 작은 반올림 오차가 있어서 == 대신 쓴다.
    (b가 크면 상대오차, 1보다 작으면 절대오차 기준)"""
    return abs(a - b) <= tol * max(1.0, abs(b))


# ====================================================================== 미분
def test_difference_on_polynomials():
    """다항식은 차분 결과를 손으로 정확히 계산할 수 있다."""
    f = lambda x: x ** 2
    # x²의 전진 차분 = ((x+h)² - x²)/h = 2x + h  → x = 1, h = 0.5 이면 2.5
    assert close(forward_diff(f, 1.0, 0.5), 2.5)
    # 후진 차분 = 2x - h = 1.5
    assert close(backward_diff(f, 1.0, 0.5), 1.5)
    # 중앙 차분은 2차식에서 오차가 없다: ((x+h)² - (x-h)²)/2h = 2x  → 정확히 2
    assert close(central_diff(f, 1.0, 0.5), 2.0)
    # 고계 도함수 근사(분석의 이론 모델에 사용)는 3차식에서 정확하다: x³ → f'' = 6x, f''' = 6
    cube = lambda x: x ** 3
    assert close(second_derivative(cube, 1.0, 0.1), 6.0, 1e-9)
    assert close(third_derivative(cube, 1.0, 0.1), 6.0, 1e-8)


def test_central_better_than_forward():
    """같은 h에서 중앙 차분(2차)이 전진 차분(1차)보다 100배 이상 정확한지 (sin x, x = 1)."""
    h = 1e-3
    e_f = abs(forward_diff(np.sin, 1.0, h) - math.cos(1.0))    # 오차 ≈ (h/2)|f''| ≈ 4×10⁻⁴
    e_c = abs(central_diff(np.sin, 1.0, h) - math.cos(1.0))    # 오차 ≈ (h²/6)|f'''| ≈ 9×10⁻⁸
    assert e_c < e_f / 100


# ====================================================================== 적분
def test_exact_cases():
    """공식이 오차 없이 정확해야 하는 경우."""
    line = lambda x: 3 * x + 1          # 직선: 중점 직사각형·사다리꼴이 정확
    cubic = lambda x: x ** 3 - x + 2    # 3차식: 심프슨이 정확
    # ∫₀² (3x + 1) dx = [1.5x² + x]₀² = 6 + 2 = 8
    assert close(riemann_sum(line, 0, 2, 7, "midpoint"), 8.0)
    assert close(trapezoid(line, 0, 2, 5), 8.0)
    # ∫₀² (x³ - x + 2) dx = [x⁴/4 - x²/2 + 2x]₀² = 4 - 2 + 4 = 6
    assert close(simpson(cubic, 0, 2, 4), 4.0 - 2.0 + 4.0)


def test_left_sum_hand_calculation():
    """손계산과 비교: x², [0, 2], n = 4 → 폭 0.5, 높이 0, 0.25, 1, 2.25 → (0+0.25+1+2.25) × 0.5 = 1.75"""
    assert close(riemann_sum(lambda x: x ** 2, 0, 2, 4, "left"), 1.75)


def test_simpson_requires_even():
    """심프슨 공식은 두 칸씩 묶으므로 n이 홀수면 오류(ValueError)를 내야 한다."""
    try:
        simpson(np.sin, 0, 1, 3)
    except ValueError:
        return
    raise AssertionError("n이 홀수인데 오류가 나지 않음")


def test_cumulative_matches_antiderivative():
    """장면④의 누적 넓이가 정답 위치와 맞는지: v(t) = t(4 - t) 를 쌓으면 s(t) = 2t² - t³/3."""
    t = np.linspace(0, 5, 2001)
    s = cumulative_trapezoid(t * (4 - t), t)
    exact = 2 * t ** 2 - t ** 3 / 3
    assert np.max(np.abs(s - exact)) < 1e-4    # 모든 시각에서 오차 1만분의 1 미만


# ====================================================================== 최소제곱 (4강)
def test_least_squares_matches_numpy():
    """직접 푼 정규방정식 결과가 numpy.polyfit(검증 기준)과 같은지. 데이터: y = 2.5x - 1.2 + 잡음"""
    rng = np.random.default_rng(0)             # 시드를 고정해 매번 같은 잡음이 나오게 함 (재현성)
    x = np.linspace(-3, 5, 40)
    y = 2.5 * x - 1.2 + rng.normal(0, 0.3, x.size)
    slope, intercept, r2 = least_squares_line(x, y)
    ref_slope, ref_intercept = np.polyfit(x, y, 1)  # 검증용 기준값으로만 사용 (프로그램 본체에서는 쓰지 않음)
    assert close(slope, ref_slope, 1e-10) and close(intercept, ref_intercept, 1e-10)
    assert 0.99 < r2 <= 1.0                    # 잡음이 작으므로 직선에 아주 잘 맞아야 함


def test_convergence_order_of_power_law():
    """오차가 정확히 7h³이면 log-log 기울기(수렴 차수)가 정확히 3으로 나와야 한다."""
    h = 2.0 ** -np.arange(1, 10)
    order, _, _ = convergence_order(h, 7.0 * h ** 3)
    assert close(order, 3.0, 1e-12)


# ====================================================================== 수식 변환기
def test_function_parser():
    """수식 글자 → 함수 변환이 맞는지, 위험한 입력을 거부하는지."""
    f = make_function("x^2 + sin(pi*x)")                       # '^'도 거듭제곱으로 처리
    assert close(f(0.5), 0.25 + 1.0)                           # 0.5² + sin(π/2) = 1.25
    assert make_function("3")(np.zeros(4)).shape == (4,)       # 상수 함수도 입력과 같은 모양의 배열로
    # 파일 접근·모듈 불러오기·속성 접근·리스트 같은 문법은 모두 거부되어야 한다.
    for bad in ("__import__('os')", "x.real", "[x]", "open('a')"):
        try:
            make_function(bad)
        except (ValueError, SyntaxError):
            continue
        raise AssertionError(f"위험한 수식을 거부하지 않음: {bad}")


# ====================================================================== 테스트 실행
if __name__ == "__main__":
    # 이 파일 안에서 이름이 test_로 시작하는 함수를 모두 찾아 이름순으로 실행한다.
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL  {name}  {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} 통과")
    sys.exit(1 if failed else 0)       # 실패가 있으면 종료 코드 1 (자동화 도구가 실패를 알 수 있게)
