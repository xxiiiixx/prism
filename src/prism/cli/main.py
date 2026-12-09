"""prism 统一 CLI。

用法:
    prism prepare
    prism masks
    prism eval [--split val --mech mcar --rate 0.3]
    prism train-stage1 [hydra 覆盖项，如 smoke=true exp_name=dvm_plr]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / "scripts"

COMMANDS = {
    "prepare": "01_prepare_dvm.py",
    "masks": "01_prepare_masks.py",
    "eval": "02_eval_imputation.py",
    "train-stage1": "03_train_stage1.py",
}


def _run(script: str, extra: list[str]) -> int:
    cmd = [sys.executable, str(SCRIPTS / script), *extra]
    return subprocess.call(cmd)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="prism")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare", help="生成 DVM 预处理产物")
    sub.add_parser("masks", help="生成 60 个固定缺失掩码")
    sub.add_parser("eval", help="用固定掩码评测插补结果")
    train = sub.add_parser("train-stage1", help="Stage 1 训练（Hydra 配置）")
    train.add_argument("overrides", nargs=argparse.REMAINDER, help="Hydra 覆盖项")

    args = parser.parse_args(argv)
    if args.cmd == "train-stage1":
        return _run(COMMANDS[args.cmd], args.overrides)
    # 其余脚本仍用 argparse，把剩余参数透传
    _, extra = parser.parse_known_args(argv)
    return _run(COMMANDS[args.cmd], extra)


if __name__ == "__main__":
    raise SystemExit(main())
