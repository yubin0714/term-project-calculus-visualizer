"""미적분, 눈으로 보기 — 실행 진입점.

사용 예 (저장소 맨 위 폴더에서 실행)
  python src/main.py --all                     # 장면 4개 영상 + 오차 분석 + 요약 (전체 재현)
  python src/main.py --scene secant            # 장면 하나만 (secant, derivative, riemann, ftc)
  python src/main.py --scene riemann --format gif
  python src/main.py --analysis                # 오차 분석 그래프·CSV만
  python src/main.py --scene derivative --func "sin(x)"   # 다른 함수로 새 영상 만들기
  python src/main.py --all --quick             # 저해상도 미리보기 (빠름)
"""
import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import style

style.use_offscreen_backend()  # 반드시 pyplot을 쓰는 모듈보다 먼저

import analysis  # noqa: E402
from scene_base import keyframe_strip  # noqa: E402
from scene_derivative import DerivativeScene  # noqa: E402
from scene_ftc import FTCScene  # noqa: E402
from scene_riemann import RiemannScene  # noqa: E402
from scene_secant import SecantScene  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# 장면 키 -> (클래스, 출력 파일 이름, 캡처할 순간들)
SCENES = {
    "secant": (SecantScene, "scene1_secant_to_tangent",
               [("secant", 1.0), ("shrink", 0.6), ("tangent", 1.0), ("zoom", 1.0)]),
    "derivative": (DerivativeScene, "scene2_derivative_graph",
                   [("sweep", 0.3), ("sweep", 0.65), ("outro", 1.0)]),
    "riemann": (RiemannScene, "scene3_riemann_area",
                [("n4", 1.0), ("n16", 1.0), ("limit", 1.0)]),
    "ftc": (FTCScene, "scene4_ftc_area_to_position",
            [("accumulate", 0.45), ("accumulate", 0.8), ("outro", 1.0)]),
}

# --func로 함수를 바꿀 때 지워야 하는 설정 (정답 식, 이름표, 보기 범위)
FUNC_OVERRIDE = {
    "secant": ("f", ["df", "label", "x_range", "y_range"]),
    "derivative": ("f", ["df", "label", "df_label"]),
    "riemann": ("f", ["F", "label"]),
    "ftc": ("v", ["s", "v_label", "s_label"]),
}


def load_config(path):
    with open(path, encoding="utf-8") as fp:
        return json.load(fp)


def override_function(key, scene_cfg, expr):
    field, drop = FUNC_OVERRIDE[key]
    new_cfg = {k: v for k, v in scene_cfg.items() if k not in drop}
    new_cfg[field] = expr
    return new_cfg


def render_scene(key, cfg, video_cfg, out_dir, fmt, func=None):
    cls, base_name, moments = SCENES[key]
    scene_cfg = cfg[key] if func is None else override_function(key, cfg[key], func)
    name = base_name if func is None else f"{base_name}_custom"
    print(f"[장면] {cls.step} {cls.title}" + (f"  (함수: {func})" if func else ""))
    start = time.time()
    scene = cls(scene_cfg, video_cfg)
    scene.setup()
    scene.render(out_dir / f"{name}.{fmt}", fmt)
    scene.save_records(out_dir / f"{name}_values.csv")
    capture_dir = out_dir / "captures"
    capture_dir.mkdir(exist_ok=True)
    keyframe_strip(scene, moments, out_dir / f"{name}_keyframes.png", capture_dir=capture_dir)
    scene.close()
    print(f"  걸린 시간: {time.time() - start:.1f}초")


# ------------------------------------------------------------------ 결과 요약 (README·발표용)
def read_csv(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def scene_accuracy(out_dir):
    """각 장면 CSV의 마지막 프레임 값과 해석해를 비교한다 (성공 기준: 상대오차 1% 이내)."""
    specs = [
        ("① 할선→접선", "scene1_secant_to_tangent", "secant_slope", "exact_slope", "h = {h}에서 할선 기울기"),
        ("② 도함수 그래프", "scene2_derivative_graph", "slope_numeric", "slope_exact", "x = {x}에서 기울기"),
        ("③ 직사각형 넓이", "scene3_riemann_area", "riemann_sum", "exact", "n = {n}일 때 넓이 합"),
        ("④ 미적분의 기본정리", "scene4_ftc_area_to_position", "area_numeric", "position_exact", "t = {t}에서 쌓인 넓이"),
    ]
    rows = []
    for title, base, num_key, exact_key, what in specs:
        data = read_csv(out_dir / f"{base}_values.csv")
        if not data:
            continue
        last = data[-1]
        num, exact = float(last[num_key]), float(last[exact_key])
        rel = abs(num - exact) / abs(exact) if exact else abs(num - exact)
        fmt = {k: f"{float(v):g}" for k, v in last.items() if k in ("h", "x", "n", "t")}
        rows.append({"scene": title, "what": what.format(**fmt), "numeric": num, "exact": exact,
                     "rel_error_pct": rel * 100, "pass": rel <= 0.01})
    return rows


def pct_text(pct):
    """아주 작은 퍼센트는 과학 표기로 (0.0000%로 뭉개지지 않게)."""
    return f"{pct:.4f}%" if pct >= 1e-3 else f"{pct:.1e}%"


def write_summary(out_dir):
    lines = ["# 결과 요약 (자동 생성: python src/main.py)", ""]
    acc = scene_accuracy(out_dir)
    if acc:
        lines += ["## 1. 애니메이션 마지막 프레임 값 vs 해석해 (기준: 상대오차 1% 이내)", "",
                  "| 장면 | 표시 값 | 수치 계산 | 정답 | 상대오차 | 통과 |", "|---|---|---|---|---|---|"]
        for r in acc:
            lines.append(f"| {r['scene']} | {r['what']} | {r['numeric']:.6f} | {r['exact']:.6f} | "
                         f"{pct_text(r['rel_error_pct'])} | {'O' if r['pass'] else 'X'} |")
        lines.append("")
    orders = read_csv(out_dir / "convergence_orders.csv")
    if orders:
        ok = sum(r["within_tolerance"] == "True" for r in orders)
        lines += [f"## 2. 수렴 차수 (LSM 기울기, 기준: 예상 차수 ±0.1) — {ok}/{len(orders)} 통과", "",
                  "| 종류 | 함수 | 방법 | 교과서 이론 차수 | 예상 차수 | 추정 차수 | R² | 통과 | 비고 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in orders:
            kind = "적분" if r["category"] == "integration" else "미분"
            lines.append(f"| {kind} | {r['function']} | {r['method_ko']} | {r['theory_order']} | {r['expected_order']} | "
                         f"{float(r['estimated_order']):.3f} | {float(r['r2']):.5f} | "
                         f"{'O' if r['within_tolerance'] == 'True' else 'X'} | {r['note']} |")
        lines.append("")
    ro = read_csv(out_dir / "roundoff_optimal_h.csv")
    if ro:
        lines += ["## 3. 반올림 오차: 최적 h (기준: 이론 예측과 10배 이내)", "",
                  "| 방법 | 측정한 최적 h | 이론 예측 | 배수 차이 | 최소 오차 | 통과 |", "|---|---|---|---|---|---|"]
        for r in ro:
            lines.append(f"| {r['method_ko']} | {float(r['h_opt_measured']):.2e} | {float(r['h_opt_theory']):.2e} | "
                         f"{float(r['ratio']):.2f}배 | {float(r['min_abs_error']):.2e} | "
                         f"{'O' if r['within_10x'] == 'True' else 'X'} |")
        lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"  저장: {out_dir / 'summary.md'}")


# ------------------------------------------------------------------ 진입점
def parse_args():
    parser = argparse.ArgumentParser(description="미분·적분 과정을 애니메이션으로 만드는 프로그램")
    parser.add_argument("--all", action="store_true", help="장면 4개 + 오차 분석 + 요약을 모두 실행")
    parser.add_argument("--scene", choices=list(SCENES), action="append", help="만들 장면 (여러 번 지정 가능)")
    parser.add_argument("--analysis", action="store_true", help="오차 분석(수렴 차수·반올림 오차)만 실행")
    parser.add_argument("--func", help="장면의 함수를 바꾼다. 예: \"sin(x)\" (ftc 장면은 t를 변수로)")
    parser.add_argument("--format", choices=["auto", "mp4", "gif"], default="auto",
                        help="영상 형식 (auto: ffmpeg가 있으면 mp4, 없으면 gif)")
    parser.add_argument("--quick", action="store_true", help="저해상도·저프레임 미리보기")
    parser.add_argument("--config", default=str(ROOT / "data" / "scenes.json"), help="장면 설정 파일")
    parser.add_argument("--out", default=str(ROOT / "results"), help="결과 저장 폴더")
    return parser.parse_args()


def main():
    args = parse_args()
    if not (args.all or args.scene or args.analysis):
        print("실행할 것을 지정하세요. 예) python src/main.py --all   (도움말: --help)")
        return 1
    if args.func and (args.all or not args.scene or len(args.scene) != 1):
        print("--func는 --scene 하나와 함께 쓰세요. 예) --scene derivative --func \"sin(x)\"")
        return 1

    style.setup_korean_font()
    cfg = load_config(args.config)
    video = dict(cfg["video"])
    if args.quick:
        video.update(fps=12, dpi=60)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    fmt = args.format
    if fmt == "auto":
        fmt = "mp4" if shutil.which("ffmpeg") else "gif"
        if fmt == "gif":
            print("[안내] ffmpeg가 없어 gif로 저장합니다. mp4가 필요하면 ffmpeg를 설치하세요.")

    keys = list(SCENES) if args.all else (args.scene or [])
    for key in keys:
        render_scene(key, cfg, video, out_dir, fmt, func=args.func)
    if args.all or args.analysis:
        analysis.run_all(cfg["analysis"], out_dir)
    if args.func is None:
        write_summary(out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
