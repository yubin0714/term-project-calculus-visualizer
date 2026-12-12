"""장면③ 직사각형으로 넓이 채우기 (구분구적법 -> 정적분).

직사각형 개수 n을 2, 4, 8, ... 로 두 배씩 늘리면서 넓이 합(리만 합)과 오차를 보여 준다.
n을 두 배로 할 때는 직사각형 하나가 둘로 갈라지며 높이가 바뀌는 모습을 애니메이션으로 그린다.
오른쪽 그래프에는 n에 따른 넓이 합이 정답(정적분 값)에 다가가는 모습을 기록한다.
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

RULE_KO = {"left": "왼쪽", "midpoint": "가운데", "right": "오른쪽"}
MORPH = 0.35  # 각 n 단계에서 직사각형이 바뀌는 데 쓰는 비율


def exact_label(value):
    """8/3처럼 간단한 분수면 '8/3 ≈ 2.667', 아니면 소수로."""
    frac = Fraction(value).limit_denominator(60)
    if abs(float(frac) - value) < 1e-10 and frac.denominator != 1:
        return f"{frac.numerator}/{frac.denominator} ≈ {value:.4f}"
    return f"{value:.4f}"


class RiemannScene(Scene):
    key = "riemann"
    title = "직사각형으로 넓이 채우기"
    step = "③"

    def __init__(self, cfg, video_cfg):
        super().__init__(cfg, video_cfg)
        self.f = make_function(cfg["f"])
        self.a, self.b = float(cfg["a"]), float(cfg["b"])
        self.rule = cfg.get("rule", "left")
        self.n_list = [int(n) for n in cfg["n_list"]]
        self.label = cfg.get("label") or f"f(x) = {pretty(cfg['f'])}"
        if cfg.get("F"):
            F = make_function(cfg["F"])
            self.exact = float(F(self.b) - F(self.a))
        else:  # 원시함수를 모르면 아주 촘촘한 심프슨 값을 기준값으로
            self.exact = simpson(self.f, self.a, self.b, 2 ** 14)
        self.sums = {n: riemann_sum(self.f, self.a, self.b, n, self.rule) for n in self.n_list}

    def phases(self):
        rule = RULE_KO[self.rule]
        out = [Phase("intro", 3.5, f"곡선 아래, x = {self.a:g}부터 {self.b:g}까지의 넓이를 구하고 싶다. 곡선이라 넓이 공식이 없다.")]
        for i, n in enumerate(self.n_list):
            err_pct = abs(self.sums[n] - self.exact) / abs(self.exact) * 100
            if i == 0:
                cap, sec = f"직사각형 {n}개로 넓이를 어림해 보자. 직사각형의 높이 = 각 칸 {rule} 끝의 함숫값", 3.5
            elif i == 1:
                cap, sec = "직사각형 개수를 두 배로! 빨간색 '모자란 부분'(오차)이 줄어든다.", 3.0
            elif i == len(self.n_list) - 1:
                cap, sec = f"n = {n}: 직사각형이 곡선 아래를 거의 빈틈없이 채운다. 오차는 {err_pct:.2f}%", 3.0
            else:
                cap, sec = f"n = {n}: 직사각형이 가늘어질수록 넓이 합이 정답에 가까워진다. (오차 {err_pct:.1f}%)", (2.6 if n <= 16 else 2.0)
            out.append(Phase(f"n{n}", sec, cap))
        out.append(Phase("limit", 5.0, "n → ∞ 일 때 직사각형 넓이 합의 극한 = 정적분. 적분 = '잘게 쪼개서 더하기'의 끝"))
        out.append(Phase("outro", 3.0, f"∫ 기호는 합(Sum)의 S를 길게 늘인 모양이다. 정답 = {exact_label(self.exact)}"))
        return out

    # ------------------------------------------------------------------ 그림 틀
    def build(self):
        fig = self.fig
        self.ax = ax = fig.add_axes([0.06, 0.17, 0.56, 0.70])
        span = self.b - self.a
        self.xf = np.linspace(self.a, self.b, 1600)  # 오차 영역을 그릴 촘촘한 x
        self.yf = self.f(self.xf)
        xs = np.linspace(self.a - 0.12 * span, self.b + 0.12 * span, 500)
        ys = self.f(xs)
        lo, hi = min(0.0, ys.min()), max(0.0, ys.max())
        ax.set_xlim(xs[0], xs[-1])
        ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.12 * (hi - lo))
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.axhline(0, color="#999999", lw=1.2, zorder=1)
        ax.plot(xs, ys, color=style.CURVE, lw=3, zorder=6)
        self.true_area = ax.fill_between(self.xf, 0, self.yf, color=style.CURVE, alpha=0.12, lw=0, zorder=2)
        self.bars = None
        self.err_fill = None
        self.info = style.info_box(ax, 0.03, 0.95)
        ax.legend([Line2D([], [], color=style.CURVE, lw=3), Patch(facecolor="#9cc3f0", edgecolor="white"),
                   Patch(facecolor=style.NEGATIVE, alpha=0.45)],
                  [self.label, "직사각형 넓이의 합", "오차 (모자라거나 넘치는 부분)"], loc="upper center",
                  fontsize=12, frameon=False, bbox_to_anchor=(0.62, 1.0))

        # 오른쪽: n에 따른 넓이 합의 수렴
        self.cx = cx = fig.add_axes([0.70, 0.43, 0.27, 0.42])
        cx.set_xscale("log", base=2)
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
        a_txt, b_txt = f"{self.a:g}", f"{self.b:g}"
        self.formula = fig.text(
            0.835, 0.26,
            r"$\lim_{n\to\infty}\ \sum_{k=1}^{n} f(x_k)\,\Delta x\ =\ \int_{" + a_txt + "}^{" + b_txt + r"} f(x)\,dx$",
            fontsize=18, ha="center", va="center", color=style.TEXT, alpha=0,
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f1eefc", edgecolor=style.TANGENT, alpha=0),
        )

    # ------------------------------------------------------------------ 그리기 도우미
    def _heights(self, n):
        xs, _ = riemann_sample_points(self.a, self.b, n, self.rule)
        return self.f(xs)

    def _set_bars(self, n, heights):
        if self.bars is not None:
            self.bars.remove()
        dx = (self.b - self.a) / n
        lefts = self.a + dx * np.arange(n)
        lw = 1.5 if n <= 16 else (0.8 if n <= 64 else 0.0)
        self.bars = self.ax.bar(lefts, heights, width=dx, align="edge", color="#9cc3f0", edgecolor="white",
                                linewidth=lw, zorder=3)
        if self.err_fill is not None:
            self.err_fill.remove()
        k = np.minimum(((self.xf - self.a) / dx).astype(int), n - 1)
        step = np.asarray(heights)[k]
        self.err_fill = self.ax.fill_between(self.xf, step, self.yf, color=style.NEGATIVE, alpha=0.45, lw=0, zorder=4)

    def draw(self, phase, p, frame):
        name = phase.name
        self.true_area.set_alpha(0.25 if name == "intro" else 0.0)
        done = []  # 이미 지나간 n (오른쪽 그래프에 찍을 점)
        if name == "intro":
            if self.bars is not None:
                self.bars.remove()
                self.err_fill.remove()
                self.bars = self.err_fill = None
            self.info.set_text("넓이 = ?")
            self.conv_line.set_data([], [])
            self._set_formula(0.0)
            return

        if name.startswith("n"):
            n = int(name[1:])
            i = self.n_list.index(n)
            target = self._heights(n)
            if i == 0:
                start = np.zeros(n)
            else:  # 부모 직사각형(n/2개 중 하나)의 높이에서 출발해 둘로 갈라진다
                prev = self.n_list[i - 1]
                start = self._heights(prev)[np.arange(n) * prev // n]
            q = ease(p / MORPH)
            self._set_bars(n, start + (target - start) * q)
            done = self.n_list[: i + 1]
        else:  # limit, outro: 마지막 n 유지
            n = self.n_list[-1]
            self._set_bars(n, self._heights(n))
            done = self.n_list

        s = self.sums[n]
        err = abs(s - self.exact)
        dx = (self.b - self.a) / n
        self.info.set_text(f"n = {n}   (Δx = {dx:.4f})\n넓이 합 = {s:.4f}\n정답    = {self.exact:.4f}\n"
                           f"오차    = {err:.4f}  ({err / abs(self.exact) * 100:.2f}%)")
        self.conv_line.set_data(done, [self.sums[m] for m in done])
        self._set_formula({"limit": ease(p), "outro": 1.0}.get(name, 0.0))
        self.record(frame, phase=name, n=n, riemann_sum=s, exact=self.exact, abs_error=err,
                    rel_error=err / abs(self.exact))

    def _set_formula(self, alpha):
        self.formula.set_alpha(alpha)
        self.formula.get_bbox_patch().set_alpha(alpha)
