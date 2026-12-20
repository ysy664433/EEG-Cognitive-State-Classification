"""从仓库根目录运行 python -m experiments.ablations。"""
import argparse
from collections import Counter
from pathlib import Path

from .protocol import FOLDS, MODELS, SEEDS, STUDIES, jobs, selections


def parser():
    cli = argparse.ArgumentParser(prog="python -m experiments.ablations",
                                  description="三个主模型的时间窗、电极和频带对照实验")
    commands = cli.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("prepare", help="从原始 EDF 生成五个时间窗")
    prepare.add_argument("--raw-dir", type=Path, help="含 S001 至 S109 的目录，默认 data/raw/eegmmidb")
    for command, help_text in (("plan", "查看任务数量，不读取脑电或训练"),
                               ("run", "训练并测试，或加载已有权重进行测试")):
        cmd = commands.add_parser(command, help=help_text)
        cmd.add_argument("study", choices=(*STUDIES, "all"),
                         help="windows 时间窗，electrodes 电极，bands 频带，all 全部")
        cmd.add_argument("--model", choices=(*MODELS, "core"), default="core", help="默认三个主模型")
        cmd.add_argument("--fold", choices=(*FOLDS, "all"), default="all", help="默认第一轮全部五折")
        cmd.add_argument("--seed", choices=(*map(str, SEEDS), "all"), default="all",
                         help="默认网络各三个种子，FBCSP + SVM 只有 113")
        source = cmd.add_mutually_exclusive_group()
        source.add_argument("--train-base", action="store_true", help="本地从头拟合基准，无需下载权重")
        source.add_argument("--replay", type=Path, metavar="DIR", help="读取已解压的补充权重，不训练")
    return cli


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        if args.action == "prepare":
            from data.preprocess import RAW_DIR
            from .signals import prepare
            prepare(args.raw_dir or RAW_DIR)
            return
        studies = STUDIES if args.study == "all" else (args.study,)
        choices = selections()
        plan = list(jobs(studies, args.model, args.fold, args.seed, choices))
        counts = Counter(job.study for job in plan)
        print(f"基准 {counts['main']} 份（{'本地拟合' if args.train_base else '读取主实验权重'}）")
        source = "读取补充权重" if args.replay else "本地拟合，已完成的可续用"
        if "windows" in studies:
            print(f"时间窗 {counts['windows']} 份（{source}）。比较 0–3 秒与 1–4 秒，以及提示前后的三个一秒窗。")
        if "electrodes" in studies:
            print(f"电极 {counts['electrodes']} 份（{source}）。比较全部电极、中央三个、运动区和后部两组。")
        if "bands" in studies:
            print("频带屏蔽沿用基准权重，在测试时分别去掉 4–8、8–13、13–30、30–40 Hz。")
        if args.action == "run":
            from .run import run
            run(args, studies, plan, choices)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
