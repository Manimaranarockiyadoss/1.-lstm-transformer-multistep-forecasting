import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) *
            (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        """
        x: (batch, seq_len, d_model)
        """
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]


class TransformerSeq2Seq(nn.Module):
    """
    Transformer encoder-decoder for multi-step forecasting.
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        nhead: int,
        num_encoder_layers: int,
        num_decoder_layers: int,
        dim_feedforward: int,
        horizon: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.horizon = horizon
        self.d_model = d_model

        self.input_proj = nn.Linear(input_dim, d_model)
        self.target_proj = nn.Linear(1, d_model)

        self.pos_encoder = PositionalEncoding(d_model)
        self.pos_decoder = PositionalEncoding(d_model)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )

        self.output_layer = nn.Linear(d_model, 1)

    def forward(self, enc_inputs, dec_inputs):
        """
        enc_inputs: (batch, enc_len, input_dim)
        dec_inputs: (batch, horizon, 1)  -> previous target values (teacher forcing)
        Returns:
            preds: (batch, horizon)
        """
        src = self.input_proj(enc_inputs)
        tgt = self.target_proj(dec_inputs)

        src = self.pos_encoder(src)
        tgt = self.pos_decoder(tgt)

        # Causal mask for decoder (no peeking into future)
        seq_len = tgt.size(1)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(
            tgt.device
        )

        out = self.transformer(
            src=src,
            tgt=tgt,
            tgt_mask=tgt_mask,
        )
        out = self.output_layer(out)  # (batch, horizon, 1)
        return out.squeeze(-1)        # (batch, horizon)
