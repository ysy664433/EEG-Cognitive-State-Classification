import argparse
import json

from .api import ALL_MODELS, CORE_MODELS, EPOCHS, SEEDS, folds, predict, seeds, test, train


def main(argv=None):
    parser = argparse.ArgumentParser(description="EEGMMIDB 模型统一入口")
    groups = {"all": ALL_MODELS, "core": CORE_MODELS, "course": CORE_MODELS}
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("train", "test", "predict"):
        cmd = commands.add_parser(action)
        cmd.add_argument("model", nargs="?", default="all", choices=(*ALL_MODELS, *groups),
                         help="单个模型名、core（三个核心模型，兼容 course）或 all（全部十个模型，默认）")
        if action == "predict":
            cmd.add_argument("input", help="被试编号或预处理后的 NPZ 路径")
        if action == "train":
            cmd.add_argument("--epochs", type=int, default=EPOCHS)
        cmd.add_argument("--fold", default="r1f1", help="r1f1 至 r3f5，或 all")
        cmd.add_argument("--seed", default=str(SEEDS[0]), help="随机种子或 all")

    args = parser.parse_args(argv)
    names = groups.get(args.model, [args.model])
    keys = folds() if args.fold == "all" else [args.fold]
    seed = None if args.seed == "all" else int(args.seed)
    for name in names:
        for key in keys:
            if args.action == "train":
                print(name, key, "training", flush=True)
                print(train(name, key, seed, args.epochs), flush=True)
                continue
            for s in seeds(name) if seed is None else [seed]:
                if args.action == "test":
                    result = test(name, key, s)
                else:
                    labels, scores = predict(name, args.input, key, s)
                    result = {"pred": labels.tolist(), "score": scores.tolist()}
                print(name, key, s, json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
