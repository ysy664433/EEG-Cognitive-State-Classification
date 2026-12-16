from torch import nn


class LSTM(nn.Module):
    def __init__(self, channels, readout):
        super().__init__()
        self.readout = readout
        self.sequence = nn.LSTM(channels, 32, batch_first=True)
        self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(32, 2))

    def forward(self, x):
        sequence, _ = self.sequence(x.transpose(1, 2).contiguous())
        return self.classifier(sequence.mean(1) if self.readout == "mean" else sequence[:, -1])


def build(channels, times, params):
    return LSTM(channels, params["readout"])
