"""CNN-LSTM · test"""
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from models.__main__ import main

    main(["test", "cnn_lstm", *sys.argv[1:]])
