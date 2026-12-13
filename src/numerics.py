"""수치 미분·적분 모듈 (3강 적분·미분) + 최소제곱 직선 (4강 행렬·LSM).

이 프로젝트의 '계산'은 모두 이 파일에 모여 있다.
  - 애니메이션 화면에 나오는 기울기·넓이 값  (scene_*.py 가 호출)
  - 그 값이 얼마나 정확한지 검증하는 오차 분석 (analysis.py 가 호출)
두 곳이 같은 함수를 쓰기 때문에, "영상에 나온 숫자가 맞는가"를 그대로 검증할 수 있다.

구현 원칙
  - numpy는 배열 연산(+, *, sum, cumsum)에만 쓴다.
  - np.gradient(미분), scipy.integrate(적분), np.polyfit(회귀) 같은 기성 함수는 쓰지 않고
    강의에서 배운 공식을 직접 구현한다. (np.polyfit은 test_numerics.py 에서 검증 기준으로만 사용)

용어
  - h  : 미분에서 두 점 사이의 간격 (작을수록 정확하지만, 너무 작으면 반올림 오차가 커진다)
  - n  : 적분에서 구간을 나눈 칸의 개수,  dx = (b - a) / n 은 칸 하나의 폭
  - 수렴 차수 p : 오차 ≈ C × h^p 일 때의 지수 p. h를 절반으로 줄이면 오차는 (1/2)^p 배가 된다.
"""
import numpy as np

# 배정밀도(double) 실수에서 1과 그다음으로 큰 수의 간격, 약 2.2 × 10^-16.
# 컴퓨터가 숫자를 저장할 때 생기는 상대 반올림 오차의 크기로, analysis.py 의 반올림 오차 모델에 쓴다.
MACHINE_EPS = float(np.finfo(float).eps)


# ====================================================================== 수치 미분
# 테일러 전개  f(x+h) = f(x) + h f'(x) + (h²/2) f''(x) + (h³/6) f'''(x) + ...  로 오차를 설명할 수 있다.

def forward_diff(f, x, h):
    """전진 차분: x와 오른쪽 점 x+h를 잇는 직선(할선)의 기울기.

    교과서의 미분계수 정의  f'(a) = lim_{h→0} (f(a+h) - f(a)) / h  와 같은 식이라
    장면①(할선 → 접선)에서 화면의 기울기 값으로 쓴다.

    오차: 테일러 전개를 대입하면 (f(x+h) - f(x)) / h = f'(x) + (h/2) f''(x) + ...
          → 오차가 h에 비례한다 (1차 정확도).

    매개변수
        f : 미분할 함수 (숫자 또는 numpy 배열을 받는다)
        x : 기울기를 구할 위치 (숫자 또는 배열)
        h : 간격 (0보다 큰 수)
    반환값
        x에서의 기울기 근사값
    """
    return (f(x + h) - f(x)) / h


def backward_diff(f, x, h):
    """후진 차분: 왼쪽 점 x-h와 x를 잇는 직선의 기울기.

    오차: (f(x) - f(x-h)) / h = f'(x) - (h/2) f''(x) + ...  → 전진 차분과 같은 1차 정확도.
    """
    return (f(x) - f(x - h)) / h


def central_diff(f, x, h):
    """중앙 차분: 양쪽 점 x-h와 x+h를 잇는 직선의 기울기 (두 점 사이 간격이 2h).

    오차: f(x+h) - f(x-h) 를 계산하면 f(x)항과 h²항이 서로 지워지고
          2h f'(x) + (h³/3) f'''(x) + ... 만 남는다. 2h로 나누면
          f'(x) + (h²/6) f'''(x) + ...  → 오차가 h²에 비례한다 (2차 정확도).
    같은 h에서 전진 차분보다 훨씬 정확해서 장면②(도함수 그래프)에 쓴다.
    """
    return (f(x + h) - f(x - h)) / (2.0 * h)


def second_derivative(f, x, h=1e-3):
    """2계 도함수 f''(x)의 중앙 차분 근사:  (f(x+h) - 2 f(x) + f(x-h)) / h².

    analysis.py 의 반올림 오차 이론 모델(전진 차분의 잘림 오차 h|f''|/2)에 필요한 f''을 구할 때 쓴다.
    """
    return (f(x + h) - 2 * f(x) + f(x - h)) / (h * h)


def third_derivative(f, x, h=1e-2):
    """3계 도함수 f'''(x)의 5점 중앙 차분 근사:
        (f(x+2h) - 2 f(x+h) + 2 f(x-h) - f(x-2h)) / (2h³)

    쓰이는 곳 (모두 analysis.py)
      - 반올림 오차 이론 모델에서 중앙 차분의 잘림 오차 h²|f'''|/6
      - 심프슨 공식의 오차항이 끝점에서 사라지는지(f'''(a) = f'''(b)) 판정
    """
    return (f(x + 2 * h) - 2 * f(x + h) + 2 * f(x - h) - f(x - 2 * h)) / (2 * h ** 3)


# 이름 → 함수, 이름 → 교과서 이론 수렴 차수, 이름 → 한글 이름 (분석 표와 그래프 범례에 사용)
DIFF_METHODS = {
    "forward": forward_diff,
    "backward": backward_diff,
    "central": central_diff,
}
DIFF_THEORY_ORDER = {"forward": 1, "backward": 1, "central": 2}
DIFF_NAMES_KO = {"forward": "전진 차분", "backward": "후진 차분", "central": "중앙 차분"}


# ====================================================================== 수치 적분
# 공통 아이디어: 구간 [a, b]를 n칸으로 잘게 나누고, 칸마다 간단한 도형(직사각형·사다리꼴·포물선)의
# 넓이로 근사한 뒤 모두 더한다. n을 늘릴수록(dx를 줄일수록) 정답(정적분)에 가까워진다.

def riemann_sample_points(a, b, n, rule="left"):
    """직사각형 n개의 높이를 잴 x 좌표들과 칸의 폭 dx를 구한다.

    매개변수
        a, b : 적분 구간의 시작과 끝
        n    : 직사각형(칸)의 개수
        rule : 높이를 잴 위치. "left"(왼쪽 끝), "midpoint"(가운데), "right"(오른쪽 끝)
    반환값
        (높이를 잴 x 좌표 배열, dx)

    예) a=0, b=2, n=4, "left"  →  dx = 0.5,  x = [0, 0.5, 1.0, 1.5]
    """
    dx = (b - a) / n
    left_ends = a + dx * np.arange(n)          # 각 칸의 왼쪽 끝: a, a+dx, a+2dx, ..., a+(n-1)dx
    offset = {"left": 0.0, "midpoint": 0.5, "right": 1.0}[rule]  # 칸 안에서 몇 번째 지점인지 (0~1)
    return left_ends + offset * dx, dx


def riemann_sum(f, a, b, n, rule="left"):
    """리만 합(직사각형 넓이의 합):  Σ f(x_k) × dx.

    장면③(직사각형으로 넓이 채우기)과 적분 오차 분석에 쓴다.
    오차: 왼쪽·오른쪽은 dx에 비례(1차), 가운데(중점)는 dx²에 비례(2차).

    손계산 예) f(x) = x², [0, 2], n = 4, 왼쪽 기준
              높이 0, 0.25, 1, 2.25  →  (0 + 0.25 + 1 + 2.25) × 0.5 = 1.75
    """
    xs, dx = riemann_sample_points(a, b, n, rule)
    # 모든 칸의 폭이 dx로 같으므로, 높이를 모두 더한 뒤 dx를 한 번만 곱한다.
    return float(np.sum(f(xs)) * dx)


def trapezoid(f, a, b, n):
    """사다리꼴 공식:  dx × (y0/2 + y1 + y2 + ... + y_{n-1} + yn/2).

    칸 하나의 넓이는 (왼쪽 높이 + 오른쪽 높이) / 2 × dx 이다.
    이것을 모두 더하면 안쪽 점들은 이웃한 두 칸에 한 번씩(1/2 + 1/2 = 1배) 들어가고,
    양 끝점만 한 칸에만 들어가서 1/2배가 된다.
    오차: dx²에 비례 (2차).
    """
    xs = np.linspace(a, b, n + 1)   # 칸의 경계점 n+1개: x0 = a, ..., xn = b
    ys = f(xs)
    dx = (b - a) / n
    # ys[1:-1] 은 처음(ys[0])과 마지막(ys[-1])을 뺀 안쪽 점들
    return float(dx * (0.5 * ys[0] + np.sum(ys[1:-1]) + 0.5 * ys[-1]))


def simpson(f, a, b, n):
    """심프슨 공식(n은 짝수):  dx/3 × (y0 + 4y1 + 2y2 + 4y3 + ... + 4y_{n-1} + yn).

    칸을 두 개씩 묶어 세 점을 지나는 포물선(2차식)으로 곡선을 근사한다.
    직선(사다리꼴) 대신 곡선을 쓰므로 훨씬 정확하다. 오차: dx⁴에 비례 (4차).
    3차식까지는 오차 없이 정확한 값을 준다.

    예외
        n이 홀수이면 두 칸씩 묶을 수 없으므로 ValueError를 낸다.
    """
    if n % 2 != 0:
        raise ValueError("심프슨 공식은 n이 짝수여야 합니다.")
    xs = np.linspace(a, b, n + 1)
    ys = f(xs)
    dx = (b - a) / n
    # 가중치 [1, 4, 2, 4, 2, ..., 4, 1] 만들기 (예: n = 4 이면 [1, 4, 2, 4, 1])
    weights = np.ones(n + 1)        # 양 끝(0번, n번)은 1
    weights[1:-1:2] = 4.0           # 1, 3, 5, ... 번째 점 (포물선 묶음의 가운데 점)
    weights[2:-1:2] = 2.0           # 2, 4, 6, ... 번째 안쪽 점 (두 묶음이 공유하는 경계 점)
    return float(dx / 3.0 * np.sum(weights * ys))


# 분석에서 방법 이름으로 함수를 꺼내 쓰기 위한 표 (모두 같은 모양 rule(f, a, b, n) 으로 호출)
INTEGRATION_METHODS = {
    "left": lambda f, a, b, n: riemann_sum(f, a, b, n, "left"),
    "right": lambda f, a, b, n: riemann_sum(f, a, b, n, "right"),
    "midpoint": lambda f, a, b, n: riemann_sum(f, a, b, n, "midpoint"),
    "trapezoid": trapezoid,
    "simpson": simpson,
}
# 교과서의 이론 수렴 차수 (끝점 조건에 따라 더 높아질 수 있음 → analysis.expected_order 참고)
INTEGRATION_THEORY_ORDER = {"left": 1, "right": 1, "midpoint": 2, "trapezoid": 2, "simpson": 4}
INTEGRATION_NAMES_KO = {
    "left": "왼쪽 직사각형",
    "right": "오른쪽 직사각형",
    "midpoint": "중점 직사각형",
    "trapezoid": "사다리꼴",
    "simpson": "심프슨",
}


def cumulative_trapezoid(ys, xs):
    """누적 넓이  S(x_i) = x_0부터 x_i까지 사다리꼴로 쌓은 넓이  (S(x_0) = 0).

    장면④(미적분의 기본정리)에서 속도 v(t) 그래프 아래 넓이를 0초부터 쌓아
    각 시각의 위치 s(t)를 만든다.  s(t) = ∫₀ᵗ v(u) du

    매개변수
        ys : 각 점에서의 함숫값 (예: 속도)
        xs : 점들의 위치 (예: 시각), ys와 길이가 같아야 한다
    반환값
        xs와 길이가 같은 배열. i번째 값 = 처음부터 i번째 점까지의 넓이
    """
    ys = np.asarray(ys, dtype=float)
    xs = np.asarray(xs, dtype=float)
    # 이웃한 두 점 사이 칸마다 사다리꼴 넓이: (왼쪽 높이 + 오른쪽 높이) / 2 × 폭
    pieces = 0.5 * (ys[1:] + ys[:-1]) * (xs[1:] - xs[:-1])
    # cumsum(누적합)으로 "처음부터 여기까지의 넓이"를 구하고, 시작점의 넓이 0을 맨 앞에 붙인다.
    return np.concatenate([[0.0], np.cumsum(pieces)])


# ====================================================================== 최소제곱 직선 (4강)
def least_squares_line(xs, ys):
    """점들 (x_i, y_i)에 가장 잘 맞는 직선  y = slope × x + intercept  를 최소제곱법으로 구한다.

    행렬 형태:  A c = y,   A = [[x_1, 1], [x_2, 1], ...],   c = [slope, intercept]
    점이 3개 이상이면 모든 점을 정확히 지나는 직선은 보통 없으므로,
    오차 제곱합 |Ac - y|² 을 최소로 하는 정규방정식  (AᵀA) c = Aᵀy  를 푼다.

        AᵀA = [[Σx², Σx],      Aᵀy = [Σxy,
               [Σx,  n ]]             Σy ]

    2×2 연립방정식이므로 크라머 공식으로 바로 푼다 (행렬식 det = nΣx² - (Σx)²).

    반환값
        (slope, intercept, r2)
        r2(결정계수) = 1 - (잔차 제곱합) / (평균과의 차이 제곱합).  1에 가까울수록 직선에 잘 맞는다.
    예외
        점이 2개보다 적으면 직선을 정할 수 없으므로 ValueError
    """
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    n = len(xs)
    if n < 2:
        raise ValueError("직선을 맞추려면 점이 2개 이상 필요합니다.")

    # 정규방정식에 필요한 합들
    sx, sy = np.sum(xs), np.sum(ys)                 # Σx, Σy
    sxx, sxy = np.sum(xs * xs), np.sum(xs * ys)     # Σx², Σxy

    # 크라머 공식:  slope = det([[Σxy, Σx], [Σy, n]]) / det,  intercept = det([[Σx², Σxy], [Σx, Σy]]) / det
    det = sxx * n - sx * sx
    slope = (sxy * n - sx * sy) / det
    intercept = (sxx * sy - sx * sxy) / det

    # 결정계수 R²: 직선이 데이터의 변화를 얼마나 설명하는지
    residual = ys - (slope * xs + intercept)        # 직선과 실제 점의 차이 (잔차)
    total = ys - np.mean(ys)                        # 평균과 실제 점의 차이
    r2 = 1.0 - np.sum(residual ** 2) / np.sum(total ** 2) if np.sum(total ** 2) > 0 else 1.0
    return float(slope), float(intercept), float(r2)


def convergence_order(step_sizes, errors):
    """수렴 차수 p를 최소제곱법으로 추정한다.

    오차 ≈ C × h^p  의 양변에 log를 취하면
        log(오차) = p × log(h) + log(C)
    가 되어, (log h, log 오차) 평면에서 기울기가 p인 직선이 된다.
    여러 h에서 측정한 오차 점들에 least_squares_line 으로 직선을 맞추면 그 기울기가 p이다.

    매개변수
        step_sizes : 간격 h (또는 dx) 목록
        errors     : 각 간격에서 측정한 절대 오차 (0보다 커야 log를 취할 수 있다)
    반환값
        (p, 절편 log C, R²)
    """
    slope, intercept, r2 = least_squares_line(np.log10(step_sizes), np.log10(errors))
    return slope, intercept, r2
