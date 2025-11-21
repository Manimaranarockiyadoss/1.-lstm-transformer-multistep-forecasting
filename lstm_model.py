import torch
import torch.nn as nn


class LSTMSeq2Seq(nn.Module):
    """
    Encoder-decoder LSTM for multi-step forecasting.
    - encoder input: past context window of multivariate features
    - decoder input: previous target values (teacher forcing during training)
    - output: H-step forecast for target variable
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        horizon: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.horizon = horizon
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )

        # Decoder takes previous target (1-dim) at each step
        self.decoder = nn.LSTM(
            input_size=1,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )

        self.output_layer = nn.Linear(hidden_dim, 1)

    def forward(self, enc_inputs, dec_inputs):
        """
        enc_inputs: (batch, enc_len, input_dim)
        dec_inputs: (batch, horizon, 1)  -> previous target values
        Returns:
            preds: (batch, horizon)
        """
        batch_size = enc_inputs.size(0)

        _, (h, c) = self.encoder(enc_inputs)

        outputs = []
        dec_input = dec_inputs[:, 0:1, :]  # first decoder step

        for t in range(self.horizon):
            dec_output, (h, c) = self.decoder(dec_input, (h, c))
            step_pred = self.output_layer(dec_output)  # (batch, 1, 1)
            outputs.append(step_pred)

            # next input = ground truth (teacher forcing) if available, else previous prediction
            if t + 1 < self.horizon:
                dec_input = dec_inputs[:, t + 1:t + 2, :]
            else:
                dec_input = step_pred

        outputs = torch.cat(outputs, dim=1)  # (batch, horizon, 1)
        return outputs.squeeze(-1)           # (batch, horizon)
