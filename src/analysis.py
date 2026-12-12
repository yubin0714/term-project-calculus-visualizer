"""오차 분석 (F6, S2): 애니메이션에 쓴 수치 방법이 이론대로 정확해지는지 숫자로 검증한다.

1) 적분: n을 2배씩 늘릴 때 오차가 줄어드는 속도(수렴 차수)를 LSM으로 추정 -> 이론값과 비교
2) 미분: h를 절반씩 줄일 때의 수렴 차수
3) 반올림 오차: h를 10^-16까지 줄이면 오히려 오차가 커지는 현상과 최적 h
"""
import csv

import matplotlib.pyplot as plt
import numpy as np

import style
from functions import make_function
from numerics import (
    DIFF_METHODS, DIFF_NAMES_KO, DIFF_THEORY_ORDER, INTEGRATION_METHODS, INTEGRATION_NAMES_KO,
    INTEGRATION_THEORY_ORDER, MACHINE_EPS, central_diff, convergence_order, forward_diff,
)


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  저장: {path}  ({len(rows)}행)")


def sci(value):
    """1e-08 -> 1.0×10^-8 형태의 그래프용 수식 문자열."""
    mant, exp = f"{value:.1e}".split("e")
    return rf"${mant}\times 10^{{{int(exp)}}}$"


def fit_order(steps, errors, floor, max_step=np.inf):
    """점근 영역(step <= max_step)이면서 반올림 한계(floor)보다 큰 오차만 골라 수렴 차수를 추정한다."""
    steps, errors = np.asarray(steps), np.asarray(errors)
    use = (errors > floor) & (steps <= max_step * (1 + 1e-12))
    if use.sum() < 3:
        return float("nan"), float("nan"), int(use.sum())
    order, _, r2 = convergence_order(steps[use], errors[use])
    return order, r2, int(use.sum())


def third_derivative(f, x, h=1e-2):
    """5점 중앙 차분으로 3계 도함수 추정 (끝점 조건 판정용)."""
    return float((f(x + 2 * h) - 2 * f(x + h) + 2 * f(x - h) - f(x - 2 * h)) / (2 * h ** 3))


def expected_order(f, a, b, method):
    """오일러-매클로린 공식: 양 끝점에서 값이나 도함수가 같으면 가장 큰 오차항이 사라져 차수가 올라간다."""
    theory = INTEGRATION_THEORY_ORDER[method]
    scale = max(1.0, abs(float(f(a))), abs(float(f(b))))
    if method in ("left", "right") and abs(float(f(a)) - float(f(b))) < 1e-9 * scale:
        return 2, "f(a) = f(b)라 사다리꼴 공식과 같아져 2차"
    if method in ("midpoint", "trapezoid"):
        if abs(float(central_diff(f, a, 1e-5)) - float(central_diff(f, b, 1e-5))) < 1e-6 * scale:
            return 4, "f′(a) = f′(b)라 h² 오차항이 사라져 4차"
    if method == "simpson" and abs(third_derivative(f, a) - third_derivative(f, b)) < 1e-2 * scale:
        return 6, "f‴(a) = f‴(b)라 h⁴ 오차항이 사라져 6차"
    return theory, ""


# ------------------------------------------------------------------ 1) 적분
def integration_study(cfg, out_dir):
    e0, e1 = cfg["integration_n_exponents"]
    ns = [2 ** k for k in range(e0, e1 + 1)]
    floor, tol = cfg["fit_error_floor"], cfg["order_tolerance"]
    err_rows, order_rows = [], []
    funcs = cfg["integration"]
    fig, axes = plt.subplots(1, len(funcs), figsize=(16, 7.0), sharey=True)
    for ax, item in zip(np.atleast_1d(axes), funcs):
        f, F = make_function(item["f"]), make_function(item["F"])
        a, b = float(item["a"]), float(item["b"])
        exact = float(F(b) - F(a))
        for c, (method, rule) in enumerate(INTEGRATION_METHODS.items()):
            errs = []
            for n in ns:
                approx = rule(f, a, b, n)
                err = abs(approx - exact)
                errs.append(err)
                err_rows.append({"function": item["label"], "method": method, "n": n, "h": (b - a) / n,
                                 "approx": approx, "exact": exact, "abs_error": err})
            steps = [(b - a) / n for n in ns]
            order, r2, used = fit_order(steps, errs, floor, max_step=(b - a) / cfg["integration_fit_min_n"])
            theory = INTEGRATION_THEORY_ORDER[method]
            expected, note = expected_order(f, a, b, method)
            order_rows.append({
                "category": "integration", "function": item["label"], "method": method,
                "method_ko": INTEGRATION_NAMES_KO[method], "theory_order": theory, "expected_order": expected,
                "estimated_order": round(order, 4), "r2": round(r2, 6), "points_used": used,
                "within_tolerance": abs(order - expected) <= tol, "note": note,
            })
            plot_errs = np.maximum(errs, 1e-17)  # 오차 0(정확히 일치)은 그래프 바닥에 표시
            ax.loglog(ns, plot_errs, marker=style.MARKERS[c], color=style.SERIES[c], lw=2, ms=7,
                      mec="white", mew=1, label=f"{INTEGRATION_NAMES_KO[method]} (p ≈ {order:.2f})")
        ax.axhspan(1e-18, floor, color="#eeeeee", zorder=0)
        ax.text(ns[0] * 0.9, floor * 0.5, "반올림 한계 영역 (차수 계산에서 제외)", fontsize=10, color=style.TEXT_2,
                va="top")
        ax.set_xscale("log", base=2)
        ax.set_ylim(1e-17, 3)
        ax.set_title(item["label"], fontsize=15)
        ax.set_xlabel("직사각형(구간) 개수 n")
        ax.legend(fontsize=11, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    np.atleast_1d(axes)[0].set_ylabel("절대 오차 |근사값 − 정답|")
    fig.suptitle("수치 적분: n을 2배로 늘릴 때 오차가 줄어드는 속도 (기울기 = 수렴 차수 p)", fontsize=17, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(out_dir / "integration_convergence.png", dpi=130)
    plt.close(fig)
    print(f"  저장: {out_dir / 'integration_convergence.png'}")
    write_csv(out_dir / "integration_errors.csv", err_rows)
    return order_rows


# ------------------------------------------------------------------ 2) 미분
def differentiation_study(cfg, out_dir):
    e0, e1 = cfg["differentiation_h_exponents"]
    hs = [2.0 ** -k for k in range(e0, e1 + 1)]
    floor, tol = cfg["fit_error_floor"], cfg["order_tolerance"]
    err_rows, order_rows = [], []
    funcs = cfg["differentiation"]
    fig, axes = plt.subplots(1, len(funcs), figsize=(13, 5.4), sharey=True)
    for ax, item in zip(np.atleast_1d(axes), funcs):
        f, df = make_function(item["f"]), make_function(item["df"])
        x0 = float(item["x0"])
        exact = float(df(x0))
        for c, (method, rule) in enumerate(DIFF_METHODS.items()):
            errs = []
            for h in hs:
                approx = float(rule(f, x0, h))
                err = abs(approx - exact)
                errs.append(err)
                err_rows.append({"function": item["label"], "method": method, "h": h, "approx": approx,
                                 "exact": exact, "abs_error": err})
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
        ax.invert_xaxis()  # 오른쪽으로 갈수록 h가 작아지도록
        ax.set_title(item["label"], fontsize=15)
        ax.set_xlabel("간격 h  (오른쪽일수록 작음)")
        ax.legend(fontsize=11, frameon=False, loc="lower left")
    np.atleast_1d(axes)[0].set_ylabel("절대 오차 |근사값 − 정답|")
    fig.suptitle("수치 미분: h를 절반으로 줄일 때 오차가 줄어드는 속도", fontsize=17, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(out_dir / "differentiation_convergence.png", dpi=130)
    plt.close(fig)
    print(f"  저장: {out_dir / 'differentiation_convergence.png'}")
    write_csv(out_dir / "differentiation_errors.csv", err_rows)
    return order_rows


# ------------------------------------------------------------------ 3) 반올림 오차 (실패 사례)
def roundoff_study(cfg, out_dir):
    item = cfg["roundoff"]
    f = make_function(item["f"])
    x0 = float(item["x0"])
    exact = float(make_function(item["df"])(x0))
    k = item["points_per_decade"]
    hs = 10.0 ** np.linspace(item["log10_h_max"], item["log10_h_min"],
                             int((item["log10_h_max"] - item["log10_h_min"]) * k) + 1)
    fwd = np.array([abs(float(forward_diff(f, x0, h)) - exact) for h in hs])
    cen = np.array([abs(float(central_diff(f, x0, h)) - exact) for h in hs])

    # 이론 모델에 필요한 고계 도함수 크기 (적당한 h의 차분으로 추정)
    fx = abs(float(f(x0)))
    f2 = abs(float((f(x0 + 1e-3) - 2 * f(x0) + f(x0 - 1e-3)) / 1e-6))
    f3 = abs(third_derivative(f, x0))
    eps = MACHINE_EPS
    model_f = f2 * hs / 2 + 2 * eps * fx / hs        # 잘림 오차 + 반올림 오차
    model_c = f3 * hs ** 2 / 6 + eps * fx / hs
    hopt_theory_f = 2 * np.sqrt(eps * fx / f2)
    hopt_theory_c = (3 * eps * fx / f3) ** (1 / 3)
    hopt_meas_f, hopt_meas_c = hs[np.argmin(fwd)], hs[np.argmin(cen)]

    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.loglog(hs, np.maximum(fwd, 1e-17), "o-", color=style.SERIES[0], lw=2, ms=6, mec="white", label="전진 차분 (측정)")
    ax.loglog(hs, np.maximum(cen, 1e-17), "s-", color=style.SERIES[1], lw=2, ms=6, mec="white", label="중앙 차분 (측정)")
    ax.loglog(hs, model_f, ":", color=style.SERIES[0], lw=2,
              label=r"전진 차분 이론 모델: $h\,|f''|/2 + 2\varepsilon |f|/h$")
    ax.loglog(hs, model_c, ":", color=style.SERIES[1], lw=2,
              label=r"중앙 차분 이론 모델: $h^2 |f'''|/6 + \varepsilon |f|/h$")
    for h_m, e_m, c in ((hopt_meas_f, fwd.min(), style.SERIES[0]), (hopt_meas_c, cen.min(), style.SERIES[1])):
        ax.plot([h_m], [e_m], "*", ms=20, color=c, mec=style.TEXT, mew=1, zorder=5)
    ax.annotate(f"최적 h ≈ {sci(hopt_meas_f)}", (hopt_meas_f, fwd.min()), xytext=(14, -4), textcoords="offset points",
                ha="left", va="top", fontsize=12, color=style.TEXT)
    ax.annotate(f"최적 h ≈ {sci(hopt_meas_c)}", (hopt_meas_c, cen.min()), xytext=(14, -2), textcoords="offset points",
                ha="left", va="center", fontsize=12, color=style.TEXT)
    ax.invert_xaxis()
    ax.set_xlabel("간격 h  (오른쪽일수록 작음)")
    ax.set_ylabel("절대 오차")
    ax.set_title(f"h를 너무 작게 하면 오히려 틀린다: {item['label']}에서의 미분 오차", fontsize=16, loc="left")
    ax.text(0.02, 0.97, "왼쪽 (h가 클 때): 잘림 오차 → h를 줄이면 오차 감소\n오른쪽 (h가 너무 작을 때): 반올림 오차 → h를 줄이면 오차 증가",
            transform=ax.transAxes, ha="left", va="top", fontsize=12, color=style.TEXT_2)
    ax.legend(fontsize=11, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "roundoff_error.png", dpi=130)
    plt.close(fig)
    print(f"  저장: {out_dir / 'roundoff_error.png'}")
    write_csv(out_dir / "roundoff.csv",
              [{"h": h, "forward_abs_error": e1, "central_abs_error": e2} for h, e1, e2 in zip(hs, fwd, cen)])

    rows = []
    for method, meas, theory, err in (("forward", hopt_meas_f, hopt_theory_f, fwd.min()),
                                      ("central", hopt_meas_c, hopt_theory_c, cen.min())):
        ratio = max(meas / theory, theory / meas)
        rows.append({"method": method, "method_ko": DIFF_NAMES_KO[method], "h_opt_measured": float(meas),
                     "h_opt_theory": float(theory), "ratio": round(float(ratio), 3),
                     "min_abs_error": float(err), "within_10x": bool(ratio <= 10)})
    write_csv(out_dir / "roundoff_optimal_h.csv", rows)
    return rows


def run_all(cfg, out_dir):
    print("[분석] 수치 적분 수렴 차수")
    orders = integration_study(cfg, out_dir)
    print("[분석] 수치 미분 수렴 차수")
    orders += differentiation_study(cfg, out_dir)
    write_csv(out_dir / "convergence_orders.csv", orders)
    print("[분석] 반올림 오차와 최적 h")
    roundoff = roundoff_study(cfg, out_dir)
    return orders, roundoff
