import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

from lstm_model import LSTMSeq2Seq
from transformer_model import TransformerSeq2Seq

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MultiStepDataset(Dataset):
    """
    Creates samples:
      encoder_input: past context window of all features
      decoder_input: previous target values for next horizon
      target:        next horizon target values
    """

    def __init__(self, data, context_len: int, horizon: int):
        """
        data: numpy array with columns [energy, temp, humidity, events, load]
        """
        self.data = data
        self.context_len = context_len
        self.horizon = horizon

        self.X = []
        self.dec_in = []
        self.y = []

        target = data[:, 0]  # energy is first column

        max_idx = len(data) - context_len - horizon
        for i in range(max_idx):
            context_slice = data[i : i + context_len, :]           # (context_len, features)
            future_target = target[i + context_len : i + context_len + horizon]  # (horizon,)

            # decoder input: shifted target (first value is last known energy)
            first_dec_val = target[i + context_len - 1]
            dec_input = np.concatenate([[first_dec_val], future_target[:-1]])

            self.X.append(context_slice)
            self.dec_in.append(dec_input.reshape(-1, 1))
            self.y.append(future_target)

        self.X = np.stack(self.X)
        self.dec_in = np.stack(self.dec_in)
        self.y = np.stack(self.y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.X[idx], dtype=torch.float32),
            torch.tensor(self.dec_in[idx], dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.float32),
        )


def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    for enc_x, dec_x, y in loader:
        enc_x = enc_x.to(DEVICE)
        dec_x = dec_x.to(DEVICE)
        y = y.to(DEVICE)

        preds = model(enc_x, dec_x)
        loss = criterion(preds, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * enc_x.size(0)

    return total_loss / len(loader.dataset)


def evaluate(model, loader):
    model.eval()
    all_true = []
    all_pred = []
    with torch.no_grad():
        for enc_x, dec_x, y in loader:
            enc_x = enc_x.to(DEVICE)
            dec_x = dec_x.to(DEVICE)
            y = y.to(DEVICE)

            preds = model(enc_x, dec_x)

            all_true.append(y.cpu().numpy())
            all_pred.append(preds.cpu().numpy())

    all_true = np.concatenate(all_true, axis=0).reshape(-1)
    all_pred = np.concatenate(all_pred, axis=0).reshape(-1)

    rmse = mean_squared_error(all_true, all_pred, squared=False)
    mae = mean_absolute_error(all_true, all_pred)
    return rmse, mae


def main():
    # Hyperparameters
    context_len = 48
    horizon = 10
    batch_size = 32
    num_epochs = 20
    lr = 1e-3

    # Load and scale data
    df = pd.read_csv("synthetic_energy.csv")
    features = ["energy", "temp", "humidity", "events", "load"]
    data = df[features].values

    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)

    # Train/val/test split (70/15/15)
    n = len(data_scaled)
    train_end = int(0.7 * n)
    val_end = int(0.85 * n)

    train_data = data_scaled[:train_end]
    val_data = data_scaled[train_end:val_end]
    test_data = data_scaled[val_end:]

    train_ds = MultiStepDataset(train_data, context_len, horizon)
    val_ds = MultiStepDataset(val_data, context_len, horizon)
    test_ds = MultiStepDataset(test_data, context_len, horizon)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    input_dim = train_ds.X.shape[-1]

    # ---------------- LSTM MODEL ----------------
    lstm = LSTMSeq2Seq(
        input_dim=input_dim,
        hidden_dim=64,
        num_layers=2,
        horizon=horizon,
        dropout=0.1,
    ).to(DEVICE)

    lstm_opt = torch.optim.Adam(lstm.parameters(), lr=lr)
    criterion = nn.MSELoss()

    print("Training LSTM model...")
    for epoch in range(1, num_epochs + 1):
        train_loss = train_epoch(lstm, train_loader, lstm_opt, criterion)
        print(f"[LSTM] Epoch {epoch}/{num_epochs} - Train Loss: {train_loss:.4f}")

    lstm_rmse, lstm_mae = evaluate(lstm, test_loader)
    print(f"[LSTM] Test RMSE: {lstm_rmse:.4f}, MAE: {lstm_mae:.4f}")

    # ---------------- TRANSFORMER MODEL ----------------
    transformer = TransformerSeq2Seq(
        input_dim=input_dim,
        d_model=64,
        nhead=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dim_feedforward=128,
        horizon=horizon,
        dropout=0.1,
    ).to(DEVICE)

    trans_opt = torch.optim.Adam(transformer.parameters(), lr=lr)

    print("\nTraining Transformer model...")
    for epoch in range(1, num_epochs + 1):
        train_loss = train_epoch(transformer, train_loader, trans_opt, criterion)
        print(f"[Transformer] Epoch {epoch}/{num_epochs} - Train Loss: {train_loss:.4f}")

    trans_rmse, trans_mae = evaluate(transformer, test_loader)
    print(f"[Transformer] Test RMSE: {trans_rmse:.4f}, MAE: {trans_mae:.4f}")

    # Final comparison
    print("\n=== Final Comparison (Test Set) ===")
    print(f"LSTM       -> RMSE: {lstm_rmse:.4f}, MAE: {lstm_mae:.4f}")
    print(f"Transformer-> RMSE: {trans_rmse:.4f}, MAE: {trans_mae:.4f}")


if __name__ == "__main__":
    main()
