"""오차 분석 (계획서의 F6, S2): 애니메이션에 쓴 수치 방법이 이론대로 정확해지는지 숫자로 검증한다.

세 가지 실험
  1) 수치 적분: n을 2배씩 늘릴 때 오차가 줄어드는 속도(수렴 차수)를 LSM으로 추정 → 이론값과 비교
  2) 수치 미분: h를 절반씩 줄일 때의 수렴 차수 → 이론값과 비교
  3) 반올림 오차(실패 사례): h를 10^-16까지 줄이면 오히려 오차가 커지는 현상, 가장 좋은 h(최적 h)를
     측정해 '잘림 오차 + 반올림 오차' 이론 모델의 예측과 비교

결과 파일 (results/ 폴더)
  integration_convergence.png, differentiation_convergence.png, roundoff_error.png  : 그래프
  integration_errors.csv, differentiation_errors.csv, roundoff.csv                  : 측정한 오차 전체
  convergence_orders.csv, roundoff_optimal_h.csv                                    : 성공 기준 판정표
"""
import csv

import matplotlib.pyplot as plt
import numpy as np

import style
from functions import make_function
from numerics import (
    DIFF_METHODS, DIFF_NAMES_KO, DIFF_THEORY_ORDER, INTEGRATION_METHODS, INTEGRATION_NAMES_KO,
    INTEGRATION_THEORY_ORDER, MACHINE_EPS, central_diff, convergence_order, forward_diff,
    second_derivative, third_derivative,
)

PLOT_FLOOR = 1e-17     # 오차가 정확히 0이면 로그 그래프에 그릴 수 없으므로, 그래프에서만 이 값으로 바닥에 표시
SAVE_DPI = 130         # 분석 그래프 저장 해상도


# ====================================================================== 공통 도우미
def write_csv(path, rows):
    """딕셔너리 목록을 CSV 파일로 저장한다 (첫 행의 키가 열 이름, 엑셀에서 한글이 보이도록 utf-8-sig)."""
    with open(path, "w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  저장: {path}  ({len(rows)}행)")


def sci(value):
    """그래프에 쓸 과학 표기 수식 문자열.  예) 1e-08 → $1.0\\times 10^{-8}$"""
    mant, exp = f"{value:.1e}".split("e")
    return rf"${mant}\times 10^{{{int(exp)}}}$"


def fit_order(steps, errors, floor, max_step=np.inf):
    """측정한 (간격, 오차) 점들 중 '믿을 수 있는 점'만 골라 수렴 차수를 추정한다.

    빼는 점 두 종류
      - 간격이 max_step보다 큰 점: 아직 오차 ≈ C × h^p 꼴이 되기 전(점근 영역 밖)이라 기울기가 틀어진다.
      - 오차가 floor 이하인 점: 컴퓨터 정밀도(반올림) 한계에 닿아 더 줄지 않으므로 기울기가 틀어진다.
    (처음에는 모든 점을 써서 1/(1+x²)의 심프슨 차수가 7.25로 잘못 나왔고, 이 원인을 찾아 고친 부분이다.)

    반환값
        (수렴 차수 p, R², 사용한 점의 개수). 쓸 수 있는 점이 3개 미만이면 p와 R²는 nan.
    """
    steps, errors = np.asarray(steps), np.asarray(errors)
    use = (errors > floor) & (steps <= max_step * (1 + 1e-12))    # 1e-12: 부동소수점 비교 여유
    if use.sum() < 3:
        return float("nan"), float("nan"), int(use.sum())
    order, _, r2 = convergence_order(steps[use], errors[use])
    return order, r2, int(use.sum())


def expected_order(f, a, b, method):
    """끝점 조건까지 고려한 '예상 수렴 차수'와 그 이유를 돌려준다.

    오일러-매클로린 공식에 따르면 적분 공식의 오차항은 양 끝점에서의 값·도함수의 차이에 비례한다.
    그래서 끝점에서 그 차이가 0이 되면 가장 큰 오차항이 사라져 이론보다 빨리 정확해진다.
      - 왼쪽·오른쪽 직사각형: 왼쪽 합 = 사다리꼴 + (h/2)(f(a) - f(b)).  f(a) = f(b)면 사다리꼴과 같아져 2차
      - 중점·사다리꼴: 첫 오차항 ∝ h² (f'(b) - f'(a)).  f'(a) = f'(b)면 4차
      - 심프슨: 첫 오차항 ∝ h⁴ (f'''(b) - f'''(a)).  f'''(a) = f'''(b)면 6차
    반환값
        (예상 차수, 이유 설명 문자열. 해당 없으면 빈 문자열)
    """
    theory = INTEGRATION_THEORY_ORDER[method]
    scale = max(1.0, abs(float(f(a))), abs(float(f(b))))   # '같다'를 판정할 때 함수 크기에 맞춘 허용 오차
    if method in ("left", "right") and abs(float(f(a)) - float(f(b))) < 1e-9 * scale:
        return 2, "f(a) = f(b)라 사다리꼴 공식과 같아져 2차"
    if method in ("midpoint", "trapezoid"):
        if abs(float(central_diff(f, a, 1e-5)) - float(central_diff(f, b, 1e-5))) < 1e-6 * scale:
            return 4, "f′(a) = f′(b)라 h² 오차항이 사라져 4차"
    if method == "simpson" and abs(third_derivative(f, a) - third_derivative(f, b)) < 1e-2 * scale:
        return 6, "f‴(a) = f‴(b)라 h⁴ 오차항이 사라져 6차"
    return theory, ""


def save_figure(fig, path):
    """그래프를 파일로 저장하고 닫는다."""
    fig.tight_layout()
    fig.savefig(path, dpi=SAVE_DPI)
    plt.close(fig)
    print(f"  저장: {path}")


# ====================================================================== 1) 수치 적분
def integration_study(cfg, out_dir):
    """함수 3개 × 적분 방법 5개 × n = 2, 4, ..., 1024 의 오차를 측정하고 수렴 차수를 판정한다.

    매개변수
        cfg     : 설정 파일의 "analysis" 부분
        out_dir : 결과를 저장할 폴더
    반환값
        수렴 차수 판정표의 행 목록 (convergence_orders.csv 에 들어감)
    """
    e0, e1 = cfg["integration_n_exponents"]
    ns = [2 ** k for k in range(e0, e1 + 1)]                    # n = 2¹, 2², ..., 2¹⁰
    funcs = cfg["integration"]
    fig, axes = plt.subplots(1, len(funcs), figsize=(16, 7.0), sharey=True)   # 함수마다 그래프 하나 (가로로)
    err_rows, order_rows = [], []
    for ax, item in zip(np.atleast_1d(axes), funcs):
        rows, orders = _integration_one_function(ax, item, ns, cfg)
        err_rows += rows
        order_rows += orders
    np.atleast_1d(axes)[0].set_ylabel("절대 오차 |근사값 − 정답|")
    fig.suptitle("수치 적분: n을 2배로 늘릴 때 오차가 줄어드는 속도 (기울기 = 수렴 차수 p)", fontsize=17, x=0.02, ha="left")
    save_figure(fig, out_dir / "integration_convergence.png")
    write_csv(out_dir / "integration_errors.csv", err_rows)
    return order_rows


def _integration_one_function(ax, item, ns, cfg):
    """함수 하나에 대해 적분 방법 5개의 오차를 측정해 그래프(ax)에 그리고, 측정값과 판정표 행을 돌려준다."""
    f, F = make_function(item["f"]), make_function(item["F"])
    a, b = float(item["a"]), float(item["b"])
    exact = float(F(b) - F(a))                      # 정답 = 원시함수 F(b) - F(a)
    floor, tol = cfg["fit_error_floor"], cfg["order_tolerance"]
    err_rows, order_rows = [], []

    for c, (method, rule) in enumerate(INTEGRATION_METHODS.items()):
        # n을 바꿔 가며 오차 측정
        errs = []
        for n in ns:
            approx = rule(f, a, b, n)
            err = abs(approx - exact)
            errs.append(err)
            err_rows.append({"function": item["label"], "method": method, "n": n, "h": (b - a) / n,
                             "approx": approx, "exact": exact, "abs_error": err})

        # 수렴 차수 추정 (n ≥ integration_fit_min_n 이면서 반올림 한계보다 큰 점만 사용) → 예상 차수와 비교
        steps = [(b - a) / n for n in ns]
        order, r2, used = fit_order(steps, errs, floor, max_step=(b - a) / cfg["integration_fit_min_n"])
        expected, note = expected_order(f, a, b, method)
        order_rows.append({
            "category": "integration", "function": item["label"], "method": method,
            "method_ko": INTEGRATION_NAMES_KO[method], "theory_order": INTEGRATION_THEORY_ORDER[method],
            "expected_order": expected, "estimated_order": round(order, 4), "r2": round(r2, 6),
            "points_used": used, "within_tolerance": abs(order - expected) <= tol, "note": note,
        })

        # log-log 그래프: 기울기가 곧 수렴 차수 (방법마다 고정된 색·표식)
        ax.loglog(ns, np.maximum(errs, PLOT_FLOOR), marker=style.MARKERS[c], color=style.SERIES[c], lw=2, ms=7,
                  mec="white", mew=1, label=f"{INTEGRATION_NAMES_KO[method]} (p ≈ {order:.2f})")

    # 반올림 한계 영역을 회색 띠로 표시하고 축을 정리
    ax.axhspan(1e-18, floor, color="#eeeeee", zorder=0)
    ax.text(ns[0] * 0.9, floor * 0.5, "반올림 한계 영역 (차수 계산에서 제외)", fontsize=10, color=style.TEXT_2,
            va="top")
    ax.set_xscale("log", base=2)
    style.log_ticks(ax, x_base=2, y_base=10)
    ax.set_ylim(PLOT_FLOOR, 3)
    ax.set_title(item["label"], fontsize=15)
    ax.set_xlabel("직사각형(구간) 개수 n")
    ax.legend(fontsize=11, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    return err_rows, order_rows


# ====================================================================== 2) 수치 미분
def differentiation_study(cfg, out_dir):
    """함수 2개 × 차분 방법 3개 × h = 1/2, 1/4, ..., 1/4096 의 오차를 측정하고 수렴 차수를 판정한다.

    반환값: 수렴 차수 판정표의 행 목록
    """
    e0, e1 = cfg["differentiation_h_exponents"]
    hs = [2.0 ** -k for k in range(e0, e1 + 1)]                 # h = 2⁻¹, 2⁻², ..., 2⁻¹²
    funcs = cfg["differentiation"]
    fig, axes = plt.subplots(1, len(funcs), figsize=(13, 5.4), sharey=True)   # 함수마다 그래프 하나 (가로로)
    err_rows, order_rows = [], []
    for ax, item in zip(np.atleast_1d(axes), funcs):
        rows, orders = _differentiation_one_function(ax, item, hs, cfg)
        err_rows += rows
        order_rows += orders
    np.atleast_1d(axes)[0].set_ylabel("절대 오차 |근사값 − 정답|")
    fig.suptitle("수치 미분: h를 절반으로 줄일 때 오차가 줄어드는 속도", fontsize=17, x=0.02, ha="left")
    save_figure(fig, out_dir / "differentiation_convergence.png")
    write_csv(out_dir / "differentiation_errors.csv", err_rows)
    return order_rows


def _differentiation_one_function(ax, item, hs, cfg):
    """함수 하나에 대해 차분 방법 3개의 오차를 측정해 그래프(ax)에 그리고, 측정값과 판정표 행을 돌려준다."""
    f, df = make_function(item["f"]), make_function(item["df"])
    x0 = float(item["x0"])
    exact = float(df(x0))                           # 정답 = 도함수 값
    floor, tol = cfg["fit_error_floor"], cfg["order_tolerance"]
    err_rows, order_rows = [], []

    for c, (method, rule) in enumerate(DIFF_METHODS.items()):
        # h를 바꿔 가며 오차 측정
        errs = []
        for h in hs:
            approx = float(rule(f, x0, h))
            err = abs(approx - exact)
            errs.append(err)
            err_rows.append({"function": item["label"], "method": method, "h": h, "approx": approx,
                             "exact": exact, "abs_error": err})

        # 수렴 차수 추정 (h ≤ differentiation_fit_max_h 이면서 반올림 한계보다 큰 점만 사용) → 이론값과 비교
        order, r2, used = fit_order(hs, errs, floor, max_step=cfg["differentiation_fit_max_h"])
        theory = DIFF_THEORY_ORDER[method]
        order_rows.append({
            "category": "differentiation", "function": item["label"], "method": method,
            "method_ko": DIFF_NAMES_KO[method], "theory_order": theory, "expected_order": theory,
            "estimated_order": round(order, 4),
            "r2": round(r2, 6), "points_used": used, "within_tolerance": abs(order - theory) <= tol, "note": "",
        })
        ax.loglog(hs, errs, marker=style.MARKERS[c], color=style.SERIES[c], lw=2, ms=7, mec="white", mew=1,
                  label=f"{DIFF_NAMES_KO[method]} (p ≈ {order:.2f})")

    ax.set_xscale("log", base=2)
    style.log_ticks(ax, x_base=2, y_base=10)
    ax.invert_xaxis()            # 오른쪽으로 갈수록 h가 작아지도록 (극한 h → 0 방향)
    ax.set_title(item["label"], fontsize=15)
    ax.set_xlabel("간격 h  (오른쪽일수록 작음)")
    ax.legend(fontsize=11, frameon=False, loc="lower left")
    return err_rows, order_rows


# ====================================================================== 3) 반올림 오차 (실패 사례)
def roundoff_model(f, x0, hs):
    """'잘림 오차 + 반올림 오차' 이론 모델로 오차 곡선과 최적 h를 예측한다.

    컴퓨터는 숫자를 상대오차 약 ε(= MACHINE_EPS)로 저장한다. h가 아주 작으면 f(x+h)와 f(x)가 거의 같아
    뺄셈에서 앞자리가 지워지고 반올림 오차(크기 약 ε|f|)만 남는데, 이를 h로 나누므로 오차가 ε|f|/h로 커진다.

      전진 차분: 오차(h) ≈ h|f''|/2 (잘림, h에 비례)  +  2ε|f|/h (반올림, h에 반비례)
                 → h로 미분해 0으로 두면  최적 h = 2√(ε|f| / |f''|)      (eˣ, x = 1 이면 2√ε ≈ 3×10⁻⁸)
      중앙 차분: 오차(h) ≈ h²|f'''|/6  +  ε|f|/h
                 → 최적 h = ∛(3ε|f| / |f'''|)                              (eˣ, x = 1 이면 ∛(3ε) ≈ 9×10⁻⁶)

    반환값
        (전진 차분 모델 곡선, 중앙 차분 모델 곡선, 전진 차분 최적 h, 중앙 차분 최적 h)
    """
    fx = abs(float(f(x0)))
    f2 = abs(float(second_derivative(f, x0)))       # |f''(x0)|
    f3 = abs(third_derivative(f, x0))               # |f'''(x0)|
    eps = MACHINE_EPS
    model_f = f2 * hs / 2 + 2 * eps * fx / hs
    model_c = f3 * hs ** 2 / 6 + eps * fx / hs
    hopt_f = 2 * np.sqrt(eps * fx / f2)
    hopt_c = (3 * eps * fx / f3) ** (1 / 3)
    return model_f, model_c, hopt_f, hopt_c


def roundoff_study(cfg, out_dir):
    """h를 10⁻¹ → 10⁻¹⁶으로 줄이며 전진·중앙 차분 오차를 측정하고, 최적 h를 이론 예측과 비교한다.

    반환값: 판정표의 행 목록 (방법별 측정 최적 h, 이론 최적 h, 배수 차이, 10배 이내 통과 여부)
    """
    item = cfg["roundoff"]
    f = make_function(item["f"])
    x0 = float(item["x0"])
    exact = float(make_function(item["df"])(x0))
    # h를 로그 간격으로 촘촘하게: 10배마다 points_per_decade개 (10⁻¹ ~ 10⁻¹⁶)
    k = item["points_per_decade"]
    hs = 10.0 ** np.linspace(item["log10_h_max"], item["log10_h_min"],
                             int((item["log10_h_max"] - item["log10_h_min"]) * k) + 1)
    fwd = np.array([abs(float(forward_diff(f, x0, h)) - exact) for h in hs])    # 전진 차분 실제 오차
    cen = np.array([abs(float(central_diff(f, x0, h)) - exact) for h in hs])    # 중앙 차분 실제 오차

    model_f, model_c, hopt_theory_f, hopt_theory_c = roundoff_model(f, x0, hs)
    hopt_meas_f, hopt_meas_c = hs[np.argmin(fwd)], hs[np.argmin(cen)]           # 측정 최적 h = 오차가 가장 작은 h

    _plot_roundoff(item["label"], hs, fwd, cen, model_f, model_c, (hopt_meas_f, hopt_meas_c), out_dir)
    write_csv(out_dir / "roundoff.csv",
              [{"h": h, "forward_abs_error": e1, "central_abs_error": e2} for h, e1, e2 in zip(hs, fwd, cen)])

    # 판정: 측정한 최적 h와 이론 최적 h가 몇 배 차이 나는지 (큰 쪽 ÷ 작은 쪽), 10배 이내면 통과
    rows = []
    for method, meas, theory, err in (("forward", hopt_meas_f, hopt_theory_f, fwd.min()),
                                      ("central", hopt_meas_c, hopt_theory_c, cen.min())):
        ratio = max(meas / theory, theory / meas)
        rows.append({"method": method, "method_ko": DIFF_NAMES_KO[method], "h_opt_measured": float(meas),
                     "h_opt_theory": float(theory), "ratio": round(float(ratio), 3),
                     "min_abs_error": float(err), "within_10x": bool(ratio <= 10)})
    write_csv(out_dir / "roundoff_optimal_h.csv", rows)
    return rows


def _plot_roundoff(label, hs, fwd, cen, model_f, model_c, hopt_measured, out_dir):
    """반올림 오차 그래프: 측정한 오차(실선), 이론 모델(점선), 측정 최적 h(별 표시)."""
    hopt_meas_f, hopt_meas_c = hopt_measured
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.loglog(hs, np.maximum(fwd, PLOT_FLOOR), "o-", color=style.SERIES[0], lw=2, ms=6, mec="white", label="전진 차분 (측정)")
    ax.loglog(hs, np.maximum(cen, PLOT_FLOOR), "s-", color=style.SERIES[1], lw=2, ms=6, mec="white", label="중앙 차분 (측정)")
    ax.loglog(hs, model_f, ":", color=style.SERIES[0], lw=2,
              label=r"전진 차분 이론 모델: $h\,|f''|/2 + 2\varepsilon |f|/h$")
    ax.loglog(hs, model_c, ":", color=style.SERIES[1], lw=2,
              label=r"중앙 차분 이론 모델: $h^2 |f'''|/6 + \varepsilon |f|/h$")
    # 오차가 가장 작은 점(측정 최적 h)에 별 표시와 값
    for h_m, e_m, c in ((hopt_meas_f, fwd.min(), style.SERIES[0]), (hopt_meas_c, cen.min(), style.SERIES[1])):
        ax.plot([h_m], [e_m], "*", ms=20, color=c, mec=style.TEXT, mew=1, zorder=5)
    ax.annotate(f"최적 h ≈ {sci(hopt_meas_f)}", (hopt_meas_f, fwd.min()), xytext=(14, -4), textcoords="offset points",
                ha="left", va="top", fontsize=12, color=style.TEXT)
    ax.annotate(f"최적 h ≈ {sci(hopt_meas_c)}", (hopt_meas_c, cen.min()), xytext=(14, -2), textcoords="offset points",
                ha="left", va="center", fontsize=12, color=style.TEXT)
    style.log_ticks(ax)
    ax.invert_xaxis()                 # 오른쪽으로 갈수록 h가 작아지도록
    ax.set_xlabel("간격 h  (오른쪽일수록 작음)")
    ax.set_ylabel("절대 오차")
    ax.set_title(f"h를 너무 작게 하면 오히려 틀린다: {label}에서의 미분 오차", fontsize=16, loc="left")
    ax.text(0.02, 0.97, "왼쪽 (h가 클 때): 잘림 오차 → h를 줄이면 오차 감소\n오른쪽 (h가 너무 작을 때): 반올림 오차 → h를 줄이면 오차 증가",
            transform=ax.transAxes, ha="left", va="top", fontsize=12, color=style.TEXT_2)
    ax.legend(fontsize=11, frameon=False, loc="lower right")
    save_figure(fig, out_dir / "roundoff_error.png")


# ====================================================================== 전체 실행
def run_all(cfg, out_dir):
    """세 가지 분석을 차례로 실행하고 판정표를 저장한다 (main.py 에서 호출).

    반환값: (수렴 차수 판정표 행 목록, 최적 h 판정표 행 목록)
    """
    print("[분석] 수치 적분 수렴 차수")
    orders = integration_study(cfg, out_dir)
    print("[분석] 수치 미분 수렴 차수")
    orders += differentiation_study(cfg, out_dir)
    write_csv(out_dir / "convergence_orders.csv", orders)
    print("[분석] 반올림 오차와 최적 h")
    roundoff = roundoff_study(cfg, out_dir)
    return orders, roundoff
