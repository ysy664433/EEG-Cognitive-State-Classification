import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.common import grouped


def main():
    grouped(__file__, "Band power ablation")


if __name__ == "__main__":
    main()
