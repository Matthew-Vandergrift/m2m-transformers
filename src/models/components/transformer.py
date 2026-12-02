import torch
import math
from dataclasses import dataclass
import torch.nn as nn
from src.models.components.mlp import mlp, SkipMLP, TimestepEmbedder


@dataclass(eq=False)
class GlobalTransformer(nn.Module):
    D: int = 2
    num_temporal_freqs: int = 3
    num_spatial_samples: int = 128
    spatial_feat_scale: float = 0.01
    t_embedding_dim: int = 128
    num_hidden_transformer: int = 512
    num_layers_transformer: int = 3
    num_heads: int = 8
    num_hidden_decoder: int = 512
    num_layers_decoder: int = 4
    num_treat_conditions: int = None
    num_cell_conditions: int = None
    skip_connections: bool = True

    def __post_init__(self):
        super().__init__()

        input_dim = self.D if self.num_cell_conditions is None else self.D + self.num_cell_conditions
        self.input_projection = nn.Linear(input_dim, self.num_hidden_transformer)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.num_hidden_transformer,
            nhead=self.num_heads,
            dim_feedforward=self.num_hidden_transformer * 4,
            activation="relu",
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.num_layers_transformer)

        self.cls_token = nn.Parameter(torch.randn(1, 1, self.num_hidden_transformer))

        self.output_projection = nn.Linear(self.num_hidden_transformer, self.num_hidden_transformer)

        input_size = (
            self.num_hidden_transformer + self.t_embedding_dim + 2 * self.num_spatial_samples + self.D
        )
        if self.num_treat_conditions is not None:
            input_size += self.num_treat_conditions

        if self.skip_connections:
            self.decoder = SkipMLP(input_size, self.D, self.num_hidden_decoder, self.num_layers_decoder)
        else:
            self.decoder = mlp(input_size, self.D, self.num_hidden_decoder, self.num_layers_decoder)

        self.temporal_freqs = (
            torch.arange(1, self.num_temporal_freqs + 1, device="cuda") * torch.pi
        )
        self.B = (
            torch.randn((self.D, self.num_spatial_samples), device="cuda") * self.spatial_feat_scale
        )

    def embed_source(self, source_samples, cond=None):
        x = source_samples
        if cond is not None:
            x = torch.cat([x, cond], dim=-1)

        x = self.input_projection(x)

        if x.dim() == 2:
            x = x.unsqueeze(0)  # (1, n, d)

        batch_size = x.shape[0]
        cls_token = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_token, x], dim=1)  # (batch_size, n + 1, hidden_dim)

        x = self.transformer_encoder(x)

        z = self.output_projection(x[:, 0, :])  # (batch_size, hidden_dim)

        z_norm = torch.norm(z, dim=-1, keepdim=True)
        z = z / (z_norm + 1e-8)

        if z.shape[0] == 1:
            return z
        else:
            return z.mean(dim=0, keepdim=True)

    def get_timestep_embedding(self, t, max_positions=10000):
        assert len(t.shape) == 1
        half_dim = self.t_embedding_dim // 2
        emb = torch.tensor(math.log(max_positions) / (half_dim - 1))
        emb = torch.exp(torch.arange(half_dim) * -emb).to(t)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], axis=1)
        if self.t_embedding_dim % 2 == 1:
            emb = torch.nn.functional.pad(emb, [[0, 0], [0, 1]])
        assert emb.shape == (t.shape[0], self.t_embedding_dim)
        return emb

    def flow(self, embedding, t, y):
        assert y.ndim == 2
        if len(t.shape) != 1:
            t = t.unsqueeze(0)
        t = self.get_timestep_embedding(t)
        t = t.expand(*y.shape[:-1], -1)

        orig_y = y
        y = 2.0 * torch.pi * y[:, :self.D] @ self.B
        y = torch.cat((y.cos(), y.sin()), dim=-1)

        embedding = embedding.expand(y.shape[0], -1)
        return self.decoder(torch.cat((embedding, t, y, orig_y), dim=-1))

    def update_embedding_for_inference(self, source_samples, cond=None):
        self.embedding = self.embed_source(source_samples, cond=cond).detach()

    def forward(self, t, x):
        return self.flow(self.embedding, t, x)


@dataclass(eq=False)
class SimpleAttentionMap(nn.Module):
    """Transformer map x0 -> x1 with zero-initialized residual gates (LayerScale)."""
    D: int = 2
    hidden_dim: int = 512
    num_flow_layers: int = 6
    num_heads: int = 8
    dropout: float = 0.1
    activation: nn.Module = nn.GELU
    num_spatial_samples: int = 128
    spatial_feat_scale: float = 0.01
    time_varying: bool = False
    time_embedding_dim: int = 128

    def __post_init__(self):
        super().__init__()

        self.time_embedder = TimestepEmbedder(self.hidden_dim)

        if self.time_varying:
            self.input_projection = nn.Linear(
                self.D + 2*self.num_spatial_samples + self.hidden_dim,
                self.hidden_dim
                )
        else:
            self.input_projection = nn.Linear(
                self.D + 2*self.num_spatial_samples,
                self.hidden_dim
                )

        self.flow_layers = nn.ModuleList()
        self.gate_attn = nn.ParameterList()
        self.gate_ffn = nn.ParameterList()

        for _ in range(self.num_flow_layers):
            self.flow_layers.append(nn.ModuleDict({
                'self_attn': nn.MultiheadAttention(
                    self.hidden_dim, self.num_heads, dropout=self.dropout, batch_first=True
                ),
                'norm1': nn.LayerNorm(self.hidden_dim),
                'norm2': nn.LayerNorm(self.hidden_dim),
                'ffn': nn.Sequential(
                    nn.Linear(self.hidden_dim, 4 * self.hidden_dim),
                    self.activation(),
                    nn.Dropout(self.dropout),
                    nn.Linear(4 * self.hidden_dim, self.hidden_dim),
                    nn.Dropout(self.dropout)
                )
            }))

            self.gate_attn.append(nn.Parameter(torch.zeros(1)))
            self.gate_ffn.append(nn.Parameter(torch.zeros(1)))

        self.output_projection = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.D)
        )

        self.B = (
            torch.randn((self.D, self.num_spatial_samples), device="cuda") * self.spatial_feat_scale
        )

    def get_timestep_embedding(self, t, max_positions=10000):
        assert len(t.shape) == 1
        half_dim = self.time_embedding_dim // 2
        emb = torch.tensor(math.log(max_positions) / (half_dim - 1))
        emb = torch.exp(torch.arange(half_dim) * -emb).to(t)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], axis=1)
        if self.time_embedding_dim % 2 == 1:  # zero pad
            emb = torch.nn.functional.pad(emb, [[0, 0], [0, 1]])
        assert emb.shape == (t.shape[0], self.time_embedding_dim)
        return emb

    def forward(self, t, y):
        # y: [Batch, Seq_Len, D] or [Batch, D]
        squeeze_output = False
        if y.dim() == 2:
            y = y.unsqueeze(1)
            squeeze_output = True

        batch_size, seq_len, _ = y.shape

        orig_y = y

        y_proj = 2.0 * torch.pi * y[:, :, :self.D] @ self.B
        y_spatial = torch.cat((y_proj.cos(), y_proj.sin()), dim=-1)

        if self.time_varying:
            # t is a scalar, one value per measure [Batch], or dense [Batch, Seq]
            t = torch.as_tensor(t, device=y.device, dtype=y.dtype)
            if t.ndim >= 2 and t.numel() == batch_size * seq_len:
                t_dense = t.reshape(batch_size, seq_len)
            elif t.numel() == 1:
                t_dense = t.reshape(1, 1).expand(batch_size, seq_len)
            else:
                t_dense = t.reshape(batch_size, 1).expand(batch_size, seq_len)
            t_emb_flat = self.time_embedder(t_dense.reshape(-1))
            t_emb = t_emb_flat.view(batch_size, seq_len, -1)
            z = torch.cat((orig_y, y_spatial, t_emb), dim=-1)
        else:
            z = torch.cat((orig_y, y_spatial), dim=-1)

        x = self.input_projection(z)

        for i, layer in enumerate(self.flow_layers):
            res = x
            x = layer['norm1'](x)

            x_attn, _ = layer['self_attn'](x, x, x)

            x = res + self.gate_attn[i] * x_attn

            res = x
            x = layer['norm2'](x)

            x = res + self.gate_ffn[i] * layer['ffn'](x)

        x1 = self.output_projection(x)

        if squeeze_output:
            x1 = x1.squeeze(1)

        return x1


class AdaLNBlock(nn.Module):
    def __init__(
            self,
            hidden_dim,
            num_heads,
            num_ffn_layers,
            num_ffn_hidden=None,
            dropout=0.1,
            alpha=None,
            activation=nn.GELU,
            ):
        super().__init__()

        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False)

        ffn_layers = []
        in_dim = hidden_dim
        h_dim = num_ffn_hidden if num_ffn_hidden is not None else 4 * hidden_dim
        for _ in range(num_ffn_layers - 1):
            ffn_layers.extend([
                nn.Linear(in_dim, h_dim),
                activation(),
                nn.Dropout(dropout)
            ])
            in_dim = h_dim

        ffn_layers.extend([
            nn.Linear(in_dim, hidden_dim),
            nn.Dropout(dropout)
        ])
        self.ffn = nn.Sequential(*ffn_layers)

        # shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 6 * hidden_dim, bias=True)
        )

        with torch.no_grad():
            self.adaLN_modulation[1].weight.zero_()
            self.adaLN_modulation[1].bias.zero_()

    def forward(self, x, t_emb):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(t_emb).chunk(6, dim=-1)

        x_norm1 = self.norm1(x) * (1 + scale_msa) + shift_msa

        attn_out, _ = self.attn(x_norm1, x_norm1, x_norm1, need_weights=False)
        x = x + gate_msa * attn_out

        x_norm2 = self.norm2(x) * (1 + scale_mlp) + shift_mlp
        ffn_out = self.ffn(x_norm2)
        x = x + gate_mlp * ffn_out

        return x


@dataclass(eq=False)
class ConditionalAttentionFlow(nn.Module):
    """
    Parameterizes time dependent vector field
    """
    D: int = 2
    num_hidden: int = 512
    num_layers: int = 3
    num_heads: int = 8
    num_ffn_layers: int = 4
    num_ffn_hidden: int = 512
    num_conditions: int = None
    activation: nn.Module = nn.GELU
    dropout: float = 0.1
    use_spatial_feat: bool = True
    num_spatial_samples: int = 128
    spatial_feat_scale: float = 0.01

    def __post_init__(self):
        super().__init__()

        input_dim = self.D
        if self.use_spatial_feat:
            input_dim += 2 * self.num_spatial_samples
            self.register_buffer("B", torch.randn((self.D, self.num_spatial_samples)) * self.spatial_feat_scale)

        self.input_projection = nn.Linear(input_dim, self.num_hidden)

        if self.num_conditions is None or self.num_conditions <= 0:
            self.num_conditions = 0

        self.cond_projection = nn.Sequential(
            nn.Linear(self.num_conditions, self.num_hidden),
            nn.SiLU(),
            nn.Linear(self.num_hidden, self.num_hidden)
        )

        self.time_embedder = TimestepEmbedder(self.num_hidden)

        self.blocks = nn.ModuleList([
           AdaLNBlock(
               self.num_hidden,
               self.num_heads,
               self.num_ffn_layers,
               self.num_ffn_hidden,
               dropout=self.dropout,
               activation=self.activation,
           )
           for _ in range(self.num_layers)
        ])

        self.final_norm = nn.LayerNorm(self.num_hidden, elementwise_affine=False)
        self.output_projection = nn.Linear(self.num_hidden, self.D)

        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, t, y, cond=None):
        # y: [Batch, Seq_Len, D]
        batch_size = y.shape[0]
        seq_len = y.shape[1]

        if self.use_spatial_feat:
            y_proj = 2.0 * torch.pi * y @ self.B
            y_spatial = torch.cat([torch.cos(y_proj), torch.sin(y_proj)], dim=-1)
            x = torch.cat([y, y_spatial], dim=-1)
        else:
            x = y

        x = self.input_projection(x)

        t = t * 1000.0

        if t.numel() == 1:
            # single time for all points: embed once and broadcast
            t_emb = self.time_embedder(t.reshape(1))
            t_emb = t_emb.view(1, 1, -1).expand(batch_size, seq_len, -1)

        else:
            t_flat = t.reshape(-1)
            t_emb = self.time_embedder(t_flat)
            t_emb = t_emb.view(batch_size, seq_len, -1)

        if cond is not None:
            cond_emb = self.cond_projection(cond)
            if cond_emb.ndim == 2:
                cond_emb = cond_emb.unsqueeze(1).expand(-1, seq_len, -1)
            adaLN_input = t_emb + cond_emb
        else:
            adaLN_input = t_emb

        for block in self.blocks:
            x = block(x, adaLN_input)

        x = self.final_norm(x)
        out = self.output_projection(x)

        return out


@dataclass(eq=False)
class ConditionalAttentionMap(nn.Module):
    """
    Directly parameterizes a map x_1 = T(x_0; c) without time.
    """
    D: int = 2
    num_hidden: int = 512
    num_layers: int = 3
    num_heads: int = 8
    num_ffn_layers: int = 4
    num_ffn_hidden: int = 512
    num_conditions: int = None
    activation: nn.Module = nn.GELU
    dropout: float = 0.1
    use_spatial_feat: bool = True
    num_spatial_samples: int = 128
    spatial_feat_scale: float = 0.01

    def __post_init__(self):
        super().__init__()

        input_dim = self.D
        if self.use_spatial_feat:
            input_dim += 2 * self.num_spatial_samples
            self.register_buffer("B", torch.randn((self.D, self.num_spatial_samples)) * self.spatial_feat_scale)

        self.input_projection = nn.Linear(input_dim, self.num_hidden)

        if self.num_conditions is None or self.num_conditions <= 0:
            raise ValueError("ConditionalFlatMap requires num_conditions > 0")

        self.cond_projection = nn.Sequential(
            nn.Linear(self.num_conditions, self.num_hidden),
            nn.SiLU(),
            nn.Linear(self.num_hidden, self.num_hidden)
        )

        self.blocks = nn.ModuleList([
            AdaLNBlock(
                self.num_hidden,
                self.num_heads,
                self.num_ffn_layers,
                self.num_ffn_hidden,
                dropout=self.dropout,
                activation=self.activation,
            )
            for _ in range(self.num_layers)
        ])

        self.final_norm = nn.LayerNorm(self.num_hidden, elementwise_affine=False)
        self.output_projection = nn.Linear(self.num_hidden, self.D)

        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def forward(self, y, cond):
        # y: [Batch, Seq_Len, D]
        if self.use_spatial_feat:
            y_proj = 2.0 * torch.pi * y @ self.B
            y_spatial = torch.cat([torch.cos(y_proj), torch.sin(y_proj)], dim=-1)
            x = torch.cat([y, y_spatial], dim=-1)
        else:
            x = y

        x = self.input_projection(x)

        if cond is None:
            raise ValueError("Condition expected")

        adaLN_input = self.cond_projection(cond)

        # [Batch, Hidden] -> [Batch, 1, Hidden] to broadcast over the set
        if adaLN_input.ndim == 2:
            adaLN_input = adaLN_input.unsqueeze(1)

        for block in self.blocks:
            x = block(x, adaLN_input)

        x = self.final_norm(x)
        out = self.output_projection(x)

        return out
