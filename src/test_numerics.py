"""수치 모듈 자동 테스트. 실행: python src/test_numerics.py  (pytest로도 실행 가능)

AI가 만든 코드 초안을 그대로 믿지 않고, 손으로 답을 아는 경우와 비교해 검증한다.
"""
import math
import sys

import numpy as np

from functions import make_function
from numerics import (
    backward_diff, central_diff, convergence_order, cumulative_trapezoid, forward_diff, least_squares_line,
    riemann_sum, simpson, trapezoid,
)


def close(a, b, tol=1e-12):
    return abs(a - b) <= tol * max(1.0, abs(b))


# ------------------------------------------------------------------ 미분
def test_difference_on_polynomials():
    f = lambda x: x ** 2
    # x^2의 전진 차분은 정확히 2x + h, 중앙 차분은 정확히 2x
    assert close(forward_diff(f, 1.0, 0.5), 2.5)
    assert close(backward_diff(f, 1.0, 0.5), 1.5)
    assert close(central_diff(f, 1.0, 0.5), 2.0)


def test_central_better_than_forward():
    h = 1e-3
    e_f = abs(forward_diff(np.sin, 1.0, h) - math.cos(1.0))
    e_c = abs(central_diff(np.sin, 1.0, h) - math.cos(1.0))
    assert e_c < e_f / 100


# ------------------------------------------------------------------ 적분
def test_exact_cases():
    line = lambda x: 3 * x + 1          # 직선: 중점·사다리꼴이 정확
    cubic = lambda x: x ** 3 - x + 2    # 3차식: 심프슨이 정확
    assert close(riemann_sum(line, 0, 2, 7, "midpoint"), 8.0)
    assert close(trapezoid(line, 0, 2, 5), 8.0)
    assert close(simpson(cubic, 0, 2, 4), 4.0 - 2.0 + 4.0)


def test_left_sum_hand_calculation():
    # x^2, [0, 2], n = 4: 높이 0, 0.25, 1, 2.25 -> (0+0.25+1+2.25) * 0.5 = 1.75
    assert close(riemann_sum(lambda x: x ** 2, 0, 2, 4, "left"), 1.75)


def test_simpson_requires_even():
    try:
        simpson(np.sin, 0, 1, 3)
    except ValueError:
        return
    raise AssertionError("n이 홀수인데 오류가 나지 않음")


def test_cumulative_matches_antiderivative():
    t = np.linspace(0, 5, 2001)
    s = cumulative_trapezoid(t * (4 - t), t)
    exact = 2 * t ** 2 - t ** 3 / 3
    assert np.max(np.abs(s - exact)) < 1e-4


# ------------------------------------------------------------------ 최소제곱 (4강)
def test_least_squares_matches_numpy():
    rng = np.random.default_rng(0)
    x = np.linspace(-3, 5, 40)
    y = 2.5 * x - 1.2 + rng.normal(0, 0.3, x.size)
    slope, intercept, r2 = least_squares_line(x, y)
    ref_slope, ref_intercept = np.polyfit(x, y, 1)  # 검증용 기준값으로만 사용
    assert close(slope, ref_slope, 1e-10) and close(intercept, ref_intercept, 1e-10)
    assert 0.99 < r2 <= 1.0


def test_convergence_order_of_power_law():
    h = 2.0 ** -np.arange(1, 10)
    order, _, _ = convergence_order(h, 7.0 * h ** 3)
    assert close(order, 3.0, 1e-12)


# ------------------------------------------------------------------ 수식 파서
def test_function_parser():
    f = make_function("x^2 + sin(pi*x)")
    assert close(f(0.5), 0.25 + 1.0)
    assert make_function("3")(np.zeros(4)).shape == (4,)  # 상수 함수도 배열로
    for bad in ("__import__('os')", "x.real", "[x]", "open('a')"):
        try:
            make_function(bad)
        except (ValueError, SyntaxError):
            continue
        raise AssertionError(f"위험한 수식을 거부하지 않음: {bad}")


if __name__ == "__main__":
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
    sys.exit(1 if failed else 0)
