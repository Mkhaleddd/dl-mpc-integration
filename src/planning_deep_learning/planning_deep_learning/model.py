"""Seq2Seq LSTM trajectory model with optional stateful hidden-state persistence."""

import os
import sys

try:
    import torch
except ImportError:
    _user_site = os.path.expanduser("~/.local/lib/python3.10/site-packages")
    if os.path.isdir(_user_site) and _user_site not in sys.path:
        sys.path.append(_user_site)
    import torch
import torch.nn as nn

seed = 42
torch.manual_seed(seed)


class Seq2Seq(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=32, output_dim=2, num_layers=3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim
        self.input_dim = input_dim

        self.encoder = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.decoder = nn.LSTM(hidden_dim + output_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

        self.hidden = None
        self.cell = None

    def empty_state(self):
        """Reset persisted encoder LSTM hidden and cell states."""
        self.hidden = None
        self.cell = None

    def forward(self, x, target_seq_len=15):
        batch_size, _, _ = x.shape
        target_seq_len = 15

        state = (self.hidden, self.cell) if self.hidden is not None else None
        _, (hidden, cell) = self.encoder(x, state)
        self.hidden, self.cell = None, None

        decoder_input = torch.zeros(
            batch_size, 1, self.hidden_dim + self.output_dim, device=x.device
        )
        outputs = []

        for _ in range(target_seq_len):
            decoder_output, (hidden, cell) = self.decoder(decoder_input, (hidden, cell))
            output = self.fc(decoder_output[:, -1, :])
            outputs.append(output.unsqueeze(1))
            decoder_input = torch.cat((decoder_output, output.unsqueeze(1)), dim=-1)

        return torch.cat(outputs, dim=1)

    def predict(self, x, persist_state: bool = False):
        """Run inference for a single frame `(N, C)` or batch `(1, N, C)`."""
        was_2d = x.dim() == 2
        if was_2d:
            x = x.unsqueeze(0)

        target_seq_len = 15
        state = (self.hidden, self.cell) if (persist_state and self.hidden is not None) else None
        _, (hidden, cell) = self.encoder(x, state)

        if persist_state:
            self.hidden = hidden.detach()
            self.cell = cell.detach()
        else:
            self.hidden, self.cell = None, None

        decoder_input = torch.zeros(
            x.shape[0], 1, self.hidden_dim + self.output_dim, device=x.device
        )
        outputs = []

        for _ in range(target_seq_len):
            decoder_output, (hidden, cell) = self.decoder(decoder_input, (hidden, cell))
            output = self.fc(decoder_output[:, -1, :])
            outputs.append(output)
            decoder_input = torch.cat((decoder_output, output.unsqueeze(1)), dim=-1)

        outputs = torch.stack(outputs, dim=1)
        if was_2d:
            outputs = outputs.squeeze(0)
        return outputs


def createModel(path: str, device=None) -> Seq2Seq:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    input_dim = 2 if "colorless" in path.lower() else 4
    net = Seq2Seq(input_dim=input_dim)

    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    clean_state = {
        (k[len("module."):] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }
    net.load_state_dict(clean_state, strict=True)
    net.eval()
    net.empty_state()

    if device.type == "cuda":
        try:
            net.to(device)
            dummy = torch.zeros(1, 10, input_dim, dtype=torch.float32, device=device)
            with torch.no_grad():
                net.predict(dummy)
            net.empty_state()
        except RuntimeError:
            torch.backends.cudnn.enabled = False
            try:
                net.to(device)
                dummy = torch.zeros(1, 10, input_dim, dtype=torch.float32, device=device)
                with torch.no_grad():
                    net.predict(dummy)
                net.empty_state()
            except RuntimeError:
                net.to(torch.device("cpu"))
                net.empty_state()
    else:
        net.to(device)
    return net
