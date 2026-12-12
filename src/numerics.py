"""수치 미분·적분 모듈 (3강 적분·미분) + 최소제곱 직선 (4강 행렬·LSM).

애니메이션 화면에 나오는 기울기·넓이·오차 값은 모두 이 파일의 함수로 계산한다.
numpy는 배열 연산(+, *, sum)에만 쓰고, np.gradient·np.polyfit·scipy.integrate 같은
기성 미분·적분·회귀 함수는 쓰지 않는다.
"""
import numpy as np

# 배정밀도(double)에서 1과 구별되는 가장 작은 수의 간격, 약 2.2e-16
MACHINE_EPS = float(np.finfo(float).eps)


# ------------------------------------------------------------------ 수치 미분
def forward_diff(f, x, h):
    """전진 차분: (f(x+h) - f(x)) / h, 오차는 h에 비례(1차)."""
    return (f(x + h) - f(x)) / h


def backward_diff(f, x, h):
    """후진 차분: (f(x) - f(x-h)) / h, 오차는 h에 비례(1차)."""
    return (f(x) - f(x - h)) / h


def central_diff(f, x, h):
    """중앙 차분: (f(x+h) - f(x-h)) / 2h, 오차는 h^2에 비례(2차)."""
    return (f(x + h) - f(x - h)) / (2.0 * h)


DIFF_METHODS = {
    "forward": forward_diff,
    "backward": backward_diff,
    "central": central_diff,
}
DIFF_THEORY_ORDER = {"forward": 1, "backward": 1, "central": 2}
DIFF_NAMES_KO = {"forward": "전진 차분", "backward": "후진 차분", "central": "중앙 차분"}


# ------------------------------------------------------------------ 수치 적분
def riemann_sample_points(a, b, n, rule="left"):
    """구간 [a, b]를 n칸으로 나눴을 때 각 직사각형의 높이를 잴 x 좌표와 폭 dx."""
    dx = (b - a) / n
    left_ends = a + dx * np.arange(n)
    offset = {"left": 0.0, "midpoint": 0.5, "right": 1.0}[rule]
    return left_ends + offset * dx, dx


def riemann_sum(f, a, b, n, rule="left"):
    """직사각형 n개의 넓이 합 sum f(x_k) * dx (왼쪽/중점/오른쪽 끝 기준)."""
    xs, dx = riemann_sample_points(a, b, n, rule)
    return float(np.sum(f(xs)) * dx)


def trapezoid(f, a, b, n):
    """사다리꼴 공식: dx * (y0/2 + y1 + ... + y_{n-1} + yn/2)."""
    xs = np.linspace(a, b, n + 1)
    ys = f(xs)
    dx = (b - a) / n
    return float(dx * (0.5 * ys[0] + np.sum(ys[1:-1]) + 0.5 * ys[-1]))


def simpson(f, a, b, n):
    """심프슨 공식(n은 짝수): dx/3 * (y0 + 4y1 + 2y2 + 4y3 + ... + yn)."""
    if n % 2 != 0:
        raise ValueError("심프슨 공식은 n이 짝수여야 합니다.")
    xs = np.linspace(a, b, n + 1)
    ys = f(xs)
    dx = (b - a) / n
    weights = np.ones(n + 1)
    weights[1:-1:2] = 4.0  # 홀수 번째 점
    weights[2:-1:2] = 2.0  # 짝수 번째 안쪽 점
    return float(dx / 3.0 * np.sum(weights * ys))


INTEGRATION_METHODS = {
    "left": lambda f, a, b, n: riemann_sum(f, a, b, n, "left"),
    "right": lambda f, a, b, n: riemann_sum(f, a, b, n, "right"),
    "midpoint": lambda f, a, b, n: riemann_sum(f, a, b, n, "midpoint"),
    "trapezoid": trapezoid,
    "simpson": simpson,
}
INTEGRATION_THEORY_ORDER = {"left": 1, "right": 1, "midpoint": 2, "trapezoid": 2, "simpson": 4}
INTEGRATION_NAMES_KO = {
    "left": "왼쪽 직사각형",
    "right": "오른쪽 직사각형",
    "midpoint": "중점 직사각형",
    "trapezoid": "사다리꼴",
    "simpson": "심프슨",
}


def cumulative_trapezoid(ys, xs):
    """누적 넓이 S(x_i) = x_0부터 x_i까지 사다리꼴로 쌓은 넓이 (S(x_0) = 0).

    장면④(미적분의 기본정리)에서 속도 그래프 아래 넓이를 쌓아 위치를 만들 때 쓴다.
    """
    ys = np.asarray(ys, dtype=float)
    xs = np.asarray(xs, dtype=float)
    pieces = 0.5 * (ys[1:] + ys[:-1]) * (xs[1:] - xs[:-1])  # 칸마다 사다리꼴 넓이
    return np.concatenate([[0.0], np.cumsum(pieces)])


# ------------------------------------------------------------------ 최소제곱 직선 (4강)
def least_squares_line(xs, ys):
    """y = slope * x + intercept 를 최소제곱법으로 맞춘다.

    행렬 A = [x 1], 정규방정식 (A^T A) c = A^T y 를 2x2이므로 직접(크라머 공식) 푼다.
    반환: (slope, intercept, r2)
    """
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    n = len(xs)
    if n < 2:
        raise ValueError("직선을 맞추려면 점이 2개 이상 필요합니다.")
    sx, sy = np.sum(xs), np.sum(ys)
    sxx, sxy = np.sum(xs * xs), np.sum(xs * ys)
    # A^T A = [[sxx, sx], [sx, n]],  A^T y = [sxy, sy]
    det = sxx * n - sx * sx
    slope = (sxy * n - sx * sy) / det
    intercept = (sxx * sy - sx * sxy) / det
    residual = ys - (slope * xs + intercept)
    total = ys - np.mean(ys)
    r2 = 1.0 - np.sum(residual ** 2) / np.sum(total ** 2) if np.sum(total ** 2) > 0 else 1.0
    return float(slope), float(intercept), float(r2)


def convergence_order(step_sizes, errors):
    """오차 ≈ C * step^p 일 때 log(오차) = p log(step) + log C 의 기울기 p(수렴 차수)를 구한다."""
    slope, intercept, r2 = least_squares_line(np.log10(step_sizes), np.log10(errors))
    return slope, intercept, r2
