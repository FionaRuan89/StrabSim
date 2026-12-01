"""生成可移植的单文件查看器（离线 HTML，数据全部内嵌）。

用法：python scripts/export_viewer.py [--out viewer/StrabSim-viewer.html] [--cases C2-severe-A0 ...] [--representative]
缺省导出全部 120 个病例（C3 的不可达注视位求解较慢，全部导出建议用 --workers 并行）。
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from viz.export import build  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "viewer/StrabSim-viewer.html"))
    ap.add_argument("--cases", nargs="*", help="病例编号；缺省为 benchmark/index.csv 中的全部病例")
    ap.add_argument("--workers", type=int, default=1, help="并行进程数")
    ap.add_argument("--representative", action="store_true", help="只导出 12 个代表病例（标准解剖 A0）")
    a = ap.parse_args(argv)
    rows = list(csv.DictReader(open(ROOT / "benchmark/index.csv")))
    if a.cases:
        ids = a.cases
    elif a.representative:
        ids = [r["case_id"] for r in rows if r["representative"] == "True"]
    else:
        ids = [r["case_id"] for r in rows]
    out = build(ids, a.out, progress=lambda c: print(c, flush=True), workers=a.workers)
    print(f"已写出 {out}（{out.stat().st_size / 1e6:.2f} MB，{len(ids)} 个病例）")


if __name__ == "__main__":
    main()
