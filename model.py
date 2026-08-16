from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn
from torch.nn.modules.transformer import LayerNorm, Linear, MultiheadAttention

DEFAULT_EMBEDDING_SIZE = 96
DEFAULT_NUM_ATTENTION_HEADS = 4
DEFAULT_MLP_HIDDEN_SIZE = 192
DEFAULT_NUM_LAYERS = 3
DEFAULT_NUM_OUTPUTS = 2


class NanoTabPFNModel(nn.Module):
    def __init__(
        self,
        embedding_size: int = DEFAULT_EMBEDDING_SIZE,
        num_attention_heads: int = DEFAULT_NUM_ATTENTION_HEADS,
        mlp_hidden_size: int = DEFAULT_MLP_HIDDEN_SIZE,
        num_layers: int = DEFAULT_NUM_LAYERS,
        num_outputs: int = DEFAULT_NUM_OUTPUTS,
    ) -> None:
        super().__init__()
        self.feature_encoder = FeatureEncoder(embedding_size)
        self.target_encoder = TargetEncoder(embedding_size)
        self.transformer_blocks = nn.ModuleList(
            TransformerEncoderLayer(
                embedding_size, num_attention_heads, mlp_hidden_size
            )
            for _ in range(num_layers)
        )
        self.decoder = Decoder(embedding_size, mlp_hidden_size, num_outputs)

    def encode_table(
        self,
        src: tuple[torch.Tensor, torch.Tensor],
        train_test_split_index: int,
    ) -> torch.Tensor:
        x_src, y_src = src
        if y_src.ndim < x_src.ndim:
            y_src = y_src.unsqueeze(-1)
        x_src = self.feature_encoder(x_src, train_test_split_index)
        y_src = self.target_encoder(y_src, x_src.shape[1])
        table = torch.cat((x_src, y_src), dim=2)
        for block in self.transformer_blocks:
            table = block(table, train_test_split_index)
        return table

    def forward(
        self,
        src: tuple[torch.Tensor, torch.Tensor],
        train_test_split_index: int,
    ) -> torch.Tensor:
        table = self.encode_table(src, train_test_split_index)
        return self.decoder(table[:, train_test_split_index:, -1])

    def cell_embeddings(
        self,
        src: tuple[torch.Tensor, torch.Tensor],
        train_test_split_index: int,
    ) -> torch.Tensor:
        table = self.encode_table(src, train_test_split_index)
        return table[:, train_test_split_index:, :-1]


class FeatureEncoder(nn.Module):
    def __init__(self, embedding_size: int) -> None:
        super().__init__()
        self.linear_layer = nn.Linear(1, embedding_size)

    def forward(self, x: torch.Tensor, train_test_split_index: int) -> torch.Tensor:
        x = x.unsqueeze(-1)
        context = x[:, :train_test_split_index]
        x = (x - context.mean(dim=1, keepdim=True)) / (
            context.std(dim=1, keepdim=True) + 1e-20
        )
        return self.linear_layer(torch.clip(x, min=-100, max=100))


class TargetEncoder(nn.Module):
    def __init__(self, embedding_size: int) -> None:
        super().__init__()
        self.linear_layer = nn.Linear(1, embedding_size)

    def forward(self, y_train: torch.Tensor, num_rows: int) -> torch.Tensor:
        padding = y_train.mean(dim=1, keepdim=True).repeat(
            1, num_rows - y_train.shape[1], 1
        )
        return self.linear_layer(torch.cat((y_train, padding), dim=1).unsqueeze(-1))


class TransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        embedding_size: int,
        nhead: int,
        mlp_hidden_size: int,
        layer_norm_eps: float = 1e-5,
        batch_first: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.self_attention_between_datapoints = MultiheadAttention(
            embedding_size,
            nhead,
            batch_first=batch_first,
            device=device,
            dtype=dtype,
        )
        self.self_attention_between_features = MultiheadAttention(
            embedding_size,
            nhead,
            batch_first=batch_first,
            device=device,
            dtype=dtype,
        )
        self.linear1 = Linear(
            embedding_size, mlp_hidden_size, device=device, dtype=dtype
        )
        self.linear2 = Linear(
            mlp_hidden_size, embedding_size, device=device, dtype=dtype
        )
        self.norm1 = LayerNorm(
            embedding_size, eps=layer_norm_eps, device=device, dtype=dtype
        )
        self.norm2 = LayerNorm(
            embedding_size, eps=layer_norm_eps, device=device, dtype=dtype
        )
        self.norm3 = LayerNorm(
            embedding_size, eps=layer_norm_eps, device=device, dtype=dtype
        )

    def forward(self, src: torch.Tensor, train_test_split_index: int) -> torch.Tensor:
        batch_size, rows_size, col_size, embedding_size = src.shape

        src = src.reshape(batch_size * rows_size, col_size, embedding_size)
        src = self.self_attention_between_features(src, src, src)[0] + src
        src = self.norm1(
            src.reshape(batch_size, rows_size, col_size, embedding_size)
        )

        src = src.transpose(1, 2).reshape(
            batch_size * col_size, rows_size, embedding_size
        )
        context = src[:, :train_test_split_index]
        train = self.self_attention_between_datapoints(
            context, context, context
        )[0]
        query = self.self_attention_between_datapoints(
            src[:, train_test_split_index:], context, context
        )[0]
        src = torch.cat((train, query), dim=1) + src
        src = src.reshape(batch_size, col_size, rows_size, embedding_size).transpose(
            2, 1
        )
        src = self.norm2(src)
        return self.norm3(self.linear2(F.gelu(self.linear1(src))) + src)


class Decoder(nn.Module):
    def __init__(
        self, embedding_size: int, mlp_hidden_size: int, num_outputs: int
    ) -> None:
        super().__init__()
        self.linear1 = nn.Linear(embedding_size, mlp_hidden_size)
        self.linear2 = nn.Linear(mlp_hidden_size, num_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(F.gelu(self.linear1(x)))


class NanoTabPFNClassifier:
    def __init__(self, model: NanoTabPFNModel, device: torch.device | str) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, device: torch.device | str
    ) -> 'NanoTabPFNClassifier':
        model = NanoTabPFNModel()
        state_dict = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        return cls(model, device)

    def fit(self, X_train: NDArray, y_train: NDArray) -> 'NanoTabPFNClassifier':
        X_train = np.asarray(X_train, dtype=np.float32)
        observed = np.isfinite(X_train)
        counts = observed.sum(axis=0)
        sums = np.where(observed, X_train, 0.0).sum(axis=0)
        self.feature_means = np.divide(
            sums,
            counts,
            out=np.zeros_like(sums, dtype=np.float32),
            where=counts > 0,
        )
        self.X_train = np.where(observed, X_train, self.feature_means)
        self.y_train = np.asarray(y_train, dtype=np.float32)
        self.num_classes = int(self.y_train.max()) + 1
        return self

    def _input_tensors(
        self, X_test: NDArray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        X_test = np.asarray(X_test, dtype=np.float32)
        X_test = np.where(np.isfinite(X_test), X_test, self.feature_means)
        x = torch.from_numpy(np.concatenate((self.X_train, X_test))).unsqueeze(0)
        y = torch.from_numpy(self.y_train).unsqueeze(0)
        return x.to(self.device), y.to(self.device)

    def predict_proba(self, X_test: NDArray) -> NDArray:
        x, y = self._input_tensors(X_test)
        with torch.no_grad():
            logits = self.model(
                (x, y), train_test_split_index=len(self.X_train)
            ).squeeze(0)
        return F.softmax(logits[:, : self.num_classes], dim=1).cpu().numpy()

    def get_cell_embeddings(self, X_test: NDArray) -> NDArray[np.float32]:
        x, y = self._input_tensors(X_test)
        with torch.no_grad():
            embeddings = self.model.cell_embeddings(
                (x, y), train_test_split_index=len(self.X_train)
            ).squeeze(0)
        return embeddings.float().cpu().numpy()

    def predict(self, X_test: NDArray) -> NDArray:
        return self.predict_proba(X_test).argmax(axis=1)
