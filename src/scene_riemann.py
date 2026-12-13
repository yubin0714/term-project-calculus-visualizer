"""장면③ 직사각형으로 넓이 채우기 (구분구적법 → 정적분).

보여 주는 것
  - 곡선 아래 넓이(기본: y = x², 0 ≤ x ≤ 2)를 직사각형 n개의 넓이 합(리만 합)으로 어림한다.
  - n을 2, 4, 8, ..., 256으로 두 배씩 늘리면, 직사각형 하나가 둘로 갈라지며 높이가 바뀐다.
  - 곡선과 직사각형 사이의 '모자란 부분'(오차)을 빨간색으로 칠해, n이 커질수록 줄어드는 것을 보여 준다.
  - 오른쪽 그래프에는 n에 따른 넓이 합이 정답(정적분 값 8/3)에 다가가는 모습을 기록한다.

넓이 합 계산 = numerics.riemann_sum.  일부러 덜 정확한 '왼쪽 직사각형'을 쓴다.
오차가 눈에 보여야 '잘게 쪼갤수록 정확해지는 과정'이 보이기 때문이다.
(중점이나 심프슨이었다면 n = 4만 돼도 오차가 거의 보이지 않는다.)
"""
from fractions import Fraction

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style
from functions import make_function, pretty
from numerics import riemann_sample_points, riemann_sum, simpson
from scene_base import Scene
from style import Phase, ease

RULE_KO = {"left": "왼쪽", "midpoint": "가운데", "right": "오른쪽"}   # 자막에 쓸 높이 기준 이름
MORPH = 0.35              # 각 n 단계의 처음 35% 동안 직사각형이 갈라지며 바뀌고, 나머지는 멈춰서 보여 준다
REFERENCE_N = 2 ** 14     # 원시함수를 모를 때 정답 대신 쓸 심프슨 공식의 칸 수 (아주 촘촘하게)
FINE_POINTS = 1600        # 오차 영역(빨강)을 칠할 때 쓰는 촘촘한 x 점의 개수


def exact_label(value):
    """정답을 보기 좋게 표시한다. 8/3처럼 분모가 작은 분수면 '8/3 ≈ 2.6667', 아니면 소수로."""
    frac = Fraction(value).limit_denominator(60)        # 분모가 60 이하인 가장 가까운 분수
    if abs(float(frac) - value) < 1e-10 and frac.denominator != 1:
        return f"{frac.numerator}/{frac.denominator} ≈ {value:.4f}"
    return f"{value:.4f}"


class RiemannScene(Scene):
    key = "riemann"
    title = "직사각형으로 넓이 채우기"
    step = "③"

    def __init__(self, cfg, video_cfg):
        """설정(data/scenes.json 의 "riemann")을 읽고, 정답과 각 n의 넓이 합을 미리 계산한다."""
        super().__init__(cfg, video_cfg)
        self.f = make_function(cfg["f"])                       # 곡선 함수 (기본: x²)
        self.a, self.b = float(cfg["a"]), float(cfg["b"])      # 적분 구간 (기본: 0 ~ 2)
        self.rule = cfg.get("rule", "left")                    # 직사각형 높이를 잴 위치
        self.n_list = [int(n) for n in cfg["n_list"]]          # 보여 줄 직사각형 개수 (2, 4, ..., 256)
        self.label = cfg.get("label") or f"f(x) = {pretty(cfg['f'])}"
        if cfg.get("F"):     # 원시함수 F를 알면 정답 = F(b) - F(a)  (미적분의 기본정리) → x³/3 이면 8/3
            F = make_function(cfg["F"])
            self.exact = float(F(self.b) - F(self.a))
        else:                # 모르면(--func 사용 시) 아주 촘촘한 심프슨 값을 정답 대신 사용
            self.exact = simpson(self.f, self.a, self.b, REFERENCE_N)
        # ★ 각 n의 넓이 합(리만 합)을 미리 계산해 둔다 (자막, 수치 상자, 오른쪽 그래프에 사용)
        self.sums = {n: riemann_sum(self.f, self.a, self.b, n, self.rule) for n in self.n_list}

    def phases(self):
        """안내 → n마다 한 단계씩 → 극한 → 정리 (총 약 32초). 자막의 오차 %는 미리 계산한 값으로 쓴다."""
        rule = RULE_KO[self.rule]
        out = [Phase("intro", 3.5, f"곡선 아래, x = {self.a:g}부터 {self.b:g}까지의 넓이를 구하고 싶다. 곡선이라 넓이 공식이 없다.")]
        for i, n in enumerate(self.n_list):
            err_pct = abs(self.sums[n] - self.exact) / abs(self.exact) * 100    # 상대오차(%)
            if i == 0:                         # 첫 단계: 방법 설명은 조금 길게
                cap, sec = f"직사각형 {n}개로 넓이를 어림해 보자. 직사각형의 높이 = 각 칸 {rule} 끝의 함숫값", 3.5
            elif i == 1:
                cap, sec = "직사각형 개수를 두 배로! 빨간색 '모자란 부분'(오차)이 줄어든다.", 3.0
            elif i == len(self.n_list) - 1:    # 마지막 n: 결과 강조
                cap, sec = f"n = {n}: 직사각형이 곡선 아래를 거의 빈틈없이 채운다. 오차는 {err_pct:.2f}%", 3.0
            else:                              # 중간 단계: n이 클수록 변화가 작아 조금 빠르게
                cap, sec = f"n = {n}: 직사각형이 가늘어질수록 넓이 합이 정답에 가까워진다. (오차 {err_pct:.1f}%)", (2.6 if n <= 16 else 2.0)
            out.append(Phase(f"n{n}", sec, cap))       # 단계 이름에 n을 담는다 (예: "n16")
        out.append(Phase("limit", 5.0, "n → ∞ 일 때 직사각형 넓이 합의 극한 = 정적분. 적분 = '잘게 쪼개서 더하기'의 끝"))
        out.append(Phase("outro", 3.0, f"∫ 기호는 합(Sum)의 S를 길게 늘인 모양이다. 정답 = {exact_label(self.exact)}"))
        return out

    # ================================================================== 그림 틀 (처음 한 번)
    def build(self):
        """왼쪽 넓이 그래프, 오른쪽 수렴 그래프, 오른쪽 아래 공식 상자를 만든다."""
        self._build_area_axes()
        self._build_convergence_axes()
        a_txt, b_txt = f"{self.a:g}", f"{self.b:g}"
        self.formula = self.fig.text(
            0.835, 0.26,
            r"$\lim_{n\to\infty}\ \sum_{k=1}^{n} f(x_k)\,\Delta x\ =\ \int_{" + a_txt + "}^{" + b_txt + r"} f(x)\,dx$",
            fontsize=18, ha="center", va="center", color=style.TEXT, alpha=0, bbox=style.formula_bbox(),
        )

    def _build_area_axes(self):
        """왼쪽: 곡선, 정답 넓이(안내 단계에서만 연하게), 수치 상자, 범례. 직사각형은 draw에서 만든다."""
        self.ax = ax = self.fig.add_axes([0.06, 0.17, 0.56, 0.70])
        span = self.b - self.a
        self.xf = np.linspace(self.a, self.b, FINE_POINTS)    # 오차 영역을 칠할 촘촘한 x
        self.yf = self.f(self.xf)
        xs = np.linspace(self.a - 0.12 * span, self.b + 0.12 * span, 500)   # 구간 양옆을 12%씩 더 보여 줌
        ys = self.f(xs)
        lo, hi = min(0.0, ys.min()), max(0.0, ys.max())       # x축(y = 0)이 항상 보이도록
        ax.set_xlim(xs[0], xs[-1])
        ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.12 * (hi - lo))
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.axhline(0, color=style.AXIS_LINE, lw=1.2, zorder=1)
        ax.plot(xs, ys, color=style.CURVE, lw=3, zorder=6)
        self.true_area = ax.fill_between(self.xf, 0, self.yf, color=style.CURVE, alpha=0.12, lw=0, zorder=2)
        self.bars = None        # 직사각형 묶음 (n이 바뀔 때마다 새로 만든다)
        self.err_fill = None    # 빨간 오차 영역
        self.info = style.info_box(ax, 0.03, 0.95)
        ax.legend([Line2D([], [], color=style.CURVE, lw=3), Patch(facecolor=style.BAR, edgecolor="white"),
                   Patch(facecolor=style.NEGATIVE, alpha=0.45)],
                  [self.label, "직사각형 넓이의 합", "오차 (모자라거나 넘치는 부분)"], loc="upper center",
                  fontsize=12, frameon=False, bbox_to_anchor=(0.62, 1.0))

    def _build_convergence_axes(self):
        """오른쪽 위: n(가로, 2배 간격 로그 눈금)에 따른 넓이 합. 정답은 보라 점선."""
        self.cx = cx = self.fig.add_axes([0.70, 0.43, 0.27, 0.42])
        cx.set_xscale("log", base=2)                  # n이 2배씩 늘어나므로 밑이 2인 로그 눈금이면 점이 고르게 놓인다
        cx.set_xticks(self.n_list)
        cx.set_xticklabels([str(n) for n in self.n_list], fontsize=10)
        cx.minorticks_off()
        cx.set_xlim(self.n_list[0] / 1.4, self.n_list[-1] * 1.4)
        vals = list(self.sums.values()) + [self.exact]
        vspan = max(vals) - min(vals)
        cx.set_ylim(min(vals) - 0.12 * vspan, max(vals) + 0.15 * vspan)
        cx.axhline(self.exact, color=style.TANGENT, ls="--", lw=2)
        cx.text(self.n_list[0] / 1.3, self.exact, f"정답 {exact_label(self.exact)}", color=style.TANGENT,
                fontsize=12, va="bottom", ha="left")
        cx.set_xlabel("직사각형 개수 n")
        cx.set_title("넓이 합이 정답에 다가간다", fontsize=14, color=style.TEXT, loc="left")
        (self.conv_line,) = cx.plot([], [], "-o", color=style.CURVE, lw=2, ms=8, mec="white", mew=1.5)

    # ================================================================== 그리기 도우미
    def _heights(self, n):
        """직사각형 n개의 높이 = 각 칸의 기준 위치(왼쪽 끝 등)에서의 함숫값."""
        xs, _ = riemann_sample_points(self.a, self.b, n, self.rule)
        return self.f(xs)

    def _clear_bars(self):
        """직사각형과 오차 영역을 지운다 (안내 단계)."""
        if self.bars is not None:
            self.bars.remove()
            self.err_fill.remove()
            self.bars = self.err_fill = None

    def _set_bars(self, n, heights):
        """직사각형 n개를 주어진 높이로 그리고, 곡선과의 차이(오차 영역)를 빨갛게 칠한다.

        matplotlib의 막대는 높이만 바꾸는 것보다 지우고 다시 만드는 편이 간단해서, 매 프레임 새로 만든다.
        """
        if self.bars is not None:
            self.bars.remove()
        dx = (self.b - self.a) / n
        lefts = self.a + dx * np.arange(n)                         # 각 직사각형의 왼쪽 끝
        lw = 1.5 if n <= 16 else (0.8 if n <= 64 else 0.0)         # 직사각형이 가늘어지면 흰 테두리를 얇게 (n > 64면 없음)
        self.bars = self.ax.bar(lefts, heights, width=dx, align="edge", color=style.BAR, edgecolor="white",
                                linewidth=lw, zorder=3)

        # 오차 영역: 촘촘한 x마다 '그 x가 속한 직사각형의 높이'(계단 모양)를 구해 곡선과의 사이를 칠한다.
        if self.err_fill is not None:
            self.err_fill.remove()
        k = np.minimum(((self.xf - self.a) / dx).astype(int), n - 1)   # 각 x가 몇 번째 칸인지 (끝점 b는 마지막 칸)
        step = np.asarray(heights)[k]                                   # 계단 함수 값
        self.err_fill = self.ax.fill_between(self.xf, step, self.yf, color=style.NEGATIVE, alpha=0.45, lw=0, zorder=4)

    def _morph_heights(self, n, p):
        """n/2개 → n개로 바뀌는 중간 높이.

        새 직사각형 k는 자신이 속해 있던 '부모 직사각형'(이전 단계의 k × prev // n 번째)의 높이에서
        출발해, 단계의 처음 MORPH(35%) 동안 자기 높이로 부드럽게 바뀐다. → 하나가 둘로 갈라지는 효과
        첫 단계(이전 단계가 없음)에서는 높이 0에서 자라난다.
        """
        i = self.n_list.index(n)
        target = self._heights(n)
        if i == 0:
            start = np.zeros(n)
        else:
            prev = self.n_list[i - 1]
            start = self._heights(prev)[np.arange(n) * prev // n]
        q = ease(p / MORPH)                       # 0 → 1 (MORPH 이후에는 ease가 1로 고정)
        return start + (target - start) * q       # 출발 높이와 목표 높이 사이를 q만큼 이동

    def draw(self, phase, p, frame):
        """한 프레임 그리기: 직사각형 → 수치 상자 → 수렴 그래프 → 공식 → 값 기록."""
        name = phase.name
        self.true_area.set_alpha(0.25 if name == "intro" else 0.0)   # 구하려는 넓이는 안내 단계에서만 보여 줌

        if name == "intro":
            self._clear_bars()
            self.info.set_text("넓이 = ?")
            self.conv_line.set_data([], [])
            style.set_box_alpha(self.formula, 0.0)
            return

        if name.startswith("n"):                      # n 단계: 직사각형이 갈라지는 중
            n = int(name[1:])
            self._set_bars(n, self._morph_heights(n, p))
            done = self.n_list[: self.n_list.index(n) + 1]   # 지금까지 지나온 n들 (오른쪽 그래프에 찍을 점)
        else:                                          # limit, outro: 마지막 n을 그대로 유지
            n = self.n_list[-1]
            self._set_bars(n, self._heights(n))
            done = self.n_list

        s = self.sums[n]
        err = abs(s - self.exact)
        dx = (self.b - self.a) / n
        self.info.set_text(f"n = {n}   (Δx = {dx:.4f})\n넓이 합 = {s:.4f}\n정답    = {self.exact:.4f}\n"
                           f"오차    = {err:.4f}  ({err / abs(self.exact) * 100:.2f}%)")
        self.conv_line.set_data(done, [self.sums[m] for m in done])
        style.set_box_alpha(self.formula, {"limit": ease(p), "outro": 1.0}.get(name, 0.0))
        self.record(frame, phase=name, n=n, riemann_sum=s, exact=self.exact, abs_error=err,
                    rel_error=err / abs(self.exact))
