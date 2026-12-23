"""从仓库根目录运行 python -m experiments.internal_ablations。"""
import argparse
from pathlib import Path

from .protocol import FOLDS, MODELS, SEEDS, jobs


def main(argv=None):
    cli = argparse.ArgumentParser(description="三个主模型内部消融，第一轮五折")
    commands = cli.add_subparsers(dest="command", required=True)
    check_cmd = commands.add_parser("check", help="从逐人混淆矩阵核对成绩和网格，无需 EEG")
    check_cmd.add_argument("--counts", type=Path, help="同时核对一份全量运行产生的 counts.csv")
    for action in ("plan", "run"):
        p = commands.add_parser(action, help="列出任务" if action == "plan" else "重训或加载已训练权重")
        p.add_argument("--model", choices=["core", *MODELS], default="core")
        p.add_argument("--condition", default="all", help="单项条件编号，另带同折基准")
        p.add_argument("--fold", choices=["all", *FOLDS], default="all")
        p.add_argument("--seed", choices=["all", *map(str, SEEDS)], default="all",
                       help="仅选择随机训练和随机投影的种子，确定性 SVM 仍用 113")
        if action == "run":
            cmd = p.add_mutually_exclusive_group(required=True)
            cmd.add_argument("--replay", type=Path, metavar="DIR", help="解压后含 weights 的目录，不训练")
            cmd.add_argument("--fit", action="store_true", help="按原参数训练改动，原始基准仍从主模型权重读取")
            p.add_argument("--subjects", type=Path, help="预处理的受试者 NPZ 目录")
            p.add_argument("--models", type=Path, help="主实验的 models 目录，默认读取仓库内的 models")
    args = cli.parse_args(argv)
    try:
        if args.command == "check":
            from .check import check
            check(args.counts)
            return
        plan = list(jobs(args.model, args.condition, args.fold, args.seed))
        for model, label in MODELS.items():
            chosen = [j for j in plan if j.model == model]
            if chosen:
                base = sum(j.condition == "base" for j in chosen)
                print(f"{label}　{len({j.condition for j in chosen}) - 1} 项改动，"
                      f"{len(chosen)-base} 份变体，{base} 份基准")
        print(f"合计 {len(plan)} 份。基准沿用完整模型。")
        if args.command == "run":
            from .run import run
            selection = (args.model, args.condition, args.fold, args.seed)
            subset = None if selection == ("core", "all", "all", "all") else "-".join(selection)
            run(plan, args.subjects, args.models, args.replay, subset)
    except (FileNotFoundError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
