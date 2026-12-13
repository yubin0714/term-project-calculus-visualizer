"""미적분, 눈으로 보기 — 실행 진입점.

사용 예 (저장소 맨 위 폴더에서 실행.  Windows에서 python이 안 되면 python 대신 py)
  python src/main.py --all                     # 장면 4개 영상 + 오차 분석 + 요약 (전체 재현)
  python src/main.py --scene secant            # 장면 하나만 (secant, derivative, riemann, ftc)
  python src/main.py --scene riemann --format gif
  python src/main.py --analysis                # 오차 분석 그래프·CSV만
  python src/main.py --scene derivative --func "sin(x)"   # 다른 함수로 새 영상 만들기
  python src/main.py --all --quick             # 저해상도 미리보기 (빠름)

실행 흐름
  1) 명령행 옵션 읽기 → 2) 글꼴 설정 → 3) 설정 파일(data/scenes.json) 읽기
  4) 장면마다: 영상 + 프레임별 표시값 CSV + 캡처 PNG 저장
  5) 오차 분석: 수렴 차수·반올림 오차 그래프와 판정표 CSV 저장
  6) 모든 CSV를 다시 읽어 성공 기준과 비교한 요약표 results/summary.md 생성
"""
import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import style

# 화면 창 없이 파일로만 그리도록 설정한다. matplotlib은 처음 그림 모듈을 불러올 때 그리기 방식이
# 정해지므로, pyplot을 쓰는 아래 모듈들을 import 하기 '전에' 호출해야 한다.
style.use_offscreen_backend()

import analysis  # noqa: E402  (위 설정 다음에 import 해야 하므로 파일 맨 위에 두지 않음)
from scene_base import keyframe_strip  # noqa: E402
from scene_derivative import DerivativeScene  # noqa: E402
from scene_ftc import FTCScene  # noqa: E402
from scene_riemann import RiemannScene  # noqa: E402
from scene_secant import SecantScene  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent      # 저장소 맨 위 폴더 (src의 부모)

# 장면 이름 → (장면 클래스, 출력 파일 이름, 캡처할 순간들 [(단계 이름, 단계 안 진행도), ...])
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

# --func 로 함수를 바꿀 때 장면별로 (바꿀 설정 이름, 지워야 할 설정 이름들).
# 원래 함수의 정답 식(예: x²의 도함수 2x)·이름표·화면 범위는 새 함수와 맞지 않으므로 지운다.
# 지워진 값은 각 장면이 스스로 정한다 (정답 대신 아주 작은 h의 차분, 이름표는 수식으로, 범위는 자동).
FUNC_OVERRIDE = {
    "secant": ("f", ["df", "label", "x_range", "y_range"]),
    "derivative": ("f", ["df", "label", "df_label"]),
    "riemann": ("f", ["F", "label"]),
    "ftc": ("v", ["s", "v_label", "s_label"]),
}

SUCCESS_REL_ERROR = 0.01     # 성공 기준: 장면 마지막 프레임의 상대오차 1% 이내 (계획서 ⑤)


def load_config(path):
    """설정 파일(JSON)을 읽어 딕셔너리로 돌려준다."""
    with open(path, encoding="utf-8") as fp:
        return json.load(fp)


def override_function(key, scene_cfg, expr):
    """장면 설정에서 함수를 expr로 바꾼 '새 설정'을 만든다 (원래 설정은 그대로 둔다)."""
    field, drop = FUNC_OVERRIDE[key]
    new_cfg = {k: v for k, v in scene_cfg.items() if k not in drop}
    new_cfg[field] = expr
    return new_cfg


def render_scene(key, cfg, video_cfg, out_dir, fmt, func=None):
    """장면 하나를 만든다: 준비 → 영상 → 프레임별 표시값 CSV → 캡처(낱장 + 이어 붙인 그림).

    매개변수
        key       : 장면 이름 ("secant", "derivative", "riemann", "ftc")
        cfg       : 설정 파일 전체
        video_cfg : 영상 설정 (fps, dpi, 크기)
        out_dir   : 결과 폴더
        fmt       : "mp4" 또는 "gif"
        func      : --func 로 받은 새 함수 (없으면 설정 파일의 함수 사용). 결과 파일 이름 끝에 _custom이 붙는다.
    """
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


# ====================================================================== 결과 요약 (README·발표용)
def read_csv(path):
    """CSV 파일을 읽어 행(딕셔너리) 목록으로 돌려준다. 파일이 없으면 빈 목록."""
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def scene_accuracy(out_dir):
    """각 장면 CSV의 마지막 프레임 값과 정답(해석해)을 비교한다 (성공 기준: 상대오차 1% 이내).

    반환값: 장면마다 {장면, 무엇을 비교했는지, 수치 계산 값, 정답, 상대오차(%), 통과 여부}
    """
    # (표 제목, CSV 이름, 수치 값 열, 정답 열, 설명 형식)
    specs = [
        ("① 할선→접선", "scene1_secant_to_tangent", "secant_slope", "exact_slope", "h = {h}에서 할선 기울기"),
        ("② 도함수 그래프", "scene2_derivative_graph", "slope_numeric", "slope_exact", "x = {x}에서 기울기"),
        ("③ 직사각형 넓이", "scene3_riemann_area", "riemann_sum", "exact", "n = {n}일 때 넓이 합"),
        ("④ 미적분의 기본정리", "scene4_ftc_area_to_position", "area_numeric", "position_exact", "t = {t}에서 쌓인 넓이"),
    ]
    rows = []
    for title, base, num_key, exact_key, what in specs:
        data = read_csv(out_dir / f"{base}_values.csv")
        if not data:          # 그 장면을 만들지 않았으면 건너뜀
            continue
        last = data[-1]       # 마지막 프레임 = 극한에 가장 가까운 상태
        num, exact = float(last[num_key]), float(last[exact_key])
        rel = abs(num - exact) / abs(exact) if exact else abs(num - exact)
        fmt = {k: f"{float(v):g}" for k, v in last.items() if k in ("h", "x", "n", "t")}
        rows.append({"scene": title, "what": what.format(**fmt), "numeric": num, "exact": exact,
                     "rel_error_pct": rel * 100, "pass": rel <= SUCCESS_REL_ERROR})
    return rows


def pct_text(pct):
    """퍼센트 표시. 0.001% 미만의 아주 작은 값은 0.0000%로 뭉개지지 않게 과학 표기(1.2e-07%)로."""
    return f"{pct:.4f}%" if pct >= 1e-3 else f"{pct:.1e}%"


def pass_mark(passed):
    """판정표의 통과 표시: 통과 O, 실패 X."""
    return "O" if passed else "X"


def scene_table(acc):
    """표 1: 장면 마지막 프레임 값 vs 정답 (마크다운 줄 목록)."""
    lines = ["## 1. 애니메이션 마지막 프레임 값 vs 해석해 (기준: 상대오차 1% 이내)", "",
             "| 장면 | 표시 값 | 수치 계산 | 정답 | 상대오차 | 통과 |", "|---|---|---|---|---|---|"]
    for r in acc:
        lines.append(f"| {r['scene']} | {r['what']} | {r['numeric']:.6f} | {r['exact']:.6f} | "
                     f"{pct_text(r['rel_error_pct'])} | {pass_mark(r['pass'])} |")
    return lines + [""]


def order_table(orders):
    """표 2: 수렴 차수 판정 (analysis.py 가 만든 convergence_orders.csv 의 행들)."""
    ok = sum(r["within_tolerance"] == "True" for r in orders)    # CSV에서 읽으면 True/False가 글자로 들어 있음
    lines = [f"## 2. 수렴 차수 (LSM 기울기, 기준: 예상 차수 ±0.1) — {ok}/{len(orders)} 통과", "",
             "| 종류 | 함수 | 방법 | 교과서 이론 차수 | 예상 차수 | 추정 차수 | R² | 통과 | 비고 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in orders:
        kind = "적분" if r["category"] == "integration" else "미분"
        lines.append(f"| {kind} | {r['function']} | {r['method_ko']} | {r['theory_order']} | {r['expected_order']} | "
                     f"{float(r['estimated_order']):.3f} | {float(r['r2']):.5f} | "
                     f"{pass_mark(r['within_tolerance'] == 'True')} | {r['note']} |")
    return lines + [""]


def roundoff_table(ro):
    """표 3: 반올림 오차의 최적 h 판정 (roundoff_optimal_h.csv 의 행들)."""
    lines = ["## 3. 반올림 오차: 최적 h (기준: 이론 예측과 10배 이내)", "",
             "| 방법 | 측정한 최적 h | 이론 예측 | 배수 차이 | 최소 오차 | 통과 |", "|---|---|---|---|---|---|"]
    for r in ro:
        lines.append(f"| {r['method_ko']} | {float(r['h_opt_measured']):.2e} | {float(r['h_opt_theory']):.2e} | "
                     f"{float(r['ratio']):.2f}배 | {float(r['min_abs_error']):.2e} | "
                     f"{pass_mark(r['within_10x'] == 'True')} |")
    return lines + [""]


def write_summary(out_dir):
    """결과 CSV들을 모아 성공 기준 판정표 summary.md(마크다운 표 최대 3개)를 만든다.

    해당 결과가 없는 표(예: 장면만 만들고 분석은 안 한 경우)는 빼고 만든다.
    """
    lines = ["# 결과 요약 (자동 생성: python src/main.py)", ""]
    acc = scene_accuracy(out_dir)
    if acc:
        lines += scene_table(acc)
    orders = read_csv(out_dir / "convergence_orders.csv")
    if orders:
        lines += order_table(orders)
    ro = read_csv(out_dir / "roundoff_optimal_h.csv")
    if ro:
        lines += roundoff_table(ro)
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"  저장: {out_dir / 'summary.md'}")


# ====================================================================== 진입점
def parse_args():
    """명령행 옵션을 정의하고 읽는다 (python src/main.py --help 로 전체 설명을 볼 수 있다)."""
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
    """프로그램 전체 흐름. 성공하면 0, 옵션이 잘못되면 1을 돌려준다 (프로그램 종료 코드)."""
    args = parse_args()

    # 옵션 검사: 무엇을 실행할지 하나는 골라야 하고, --func는 장면 하나와만 함께 쓸 수 있다.
    if not (args.all or args.scene or args.analysis):
        print("실행할 것을 지정하세요. 예) python src/main.py --all   (도움말: --help)")
        return 1
    if args.func and (args.all or not args.scene or len(args.scene) != 1):
        print("--func는 --scene 하나와 함께 쓰세요. 예) --scene derivative --func \"sin(x)\"")
        return 1

    style.setup_korean_font()
    cfg = load_config(args.config)
    video = dict(cfg["video"])          # 원래 설정을 바꾸지 않도록 복사
    if args.quick:                      # 미리보기: 초당 12프레임, 해상도 60% → 훨씬 빠름
        video.update(fps=12, dpi=60)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 영상 형식: auto면 ffmpeg 설치 여부를 확인해 mp4, 없으면 gif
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
    if args.func is None:               # 함수를 바꾼 실행은 정답 비교 기준이 달라 요약표를 만들지 않음
        write_summary(out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
