import torch
import torch.nn as nn
from einops import rearrange


class ResidualBlock2D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=(3, 1), dropout=0.0):
        super().__init__()
        padding = (kernel_size[0] // 2, kernel_size[1] // 2)

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.bn1 = nn.BatchNorm2d(out_channels)
        # self.relu = nn.ReLU(inplace=True)
        self.relu = nn.ReLU(inplace=False)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        self.skip = nn.Identity()
        if in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x):
        residual = self.skip(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x = self.relu(x + residual)
        return self.dropout(x)


class BandTemporalAdapter(nn.Module):
    def __init__(
        self,
        hidden_dim,
        kernel_size=3,
        dropout=0.0,
        in_channels=None,
    ):
        super().__init__()

        self.hidden_dim = int(hidden_dim)
        self.kernel_size = int(kernel_size)
        self.in_channels = (
            self.hidden_dim
            if in_channels is None
            else int(in_channels)
        )

        if self.kernel_size < 1:
            raise ValueError(
                f"kernel_size must be positive, got {self.kernel_size}"
            )

        if self.in_channels == self.hidden_dim:
            self.input_projection = nn.Identity()
        else:
            self.input_projection = nn.Sequential(
                nn.Conv1d(
                    self.in_channels,
                    self.hidden_dim,
                    kernel_size=1,
                    bias=False,
                ),
                nn.BatchNorm1d(self.hidden_dim),
                nn.ReLU(inplace=False),
            )

        self.net = nn.Sequential(
            nn.Conv1d(
                self.hidden_dim,
                self.hidden_dim,
                kernel_size=self.kernel_size,
                padding=0,
                groups=self.hidden_dim,
            ),
            nn.BatchNorm1d(self.hidden_dim),
            nn.ReLU(inplace=False),
            (
                nn.Dropout(dropout)
                if dropout > 0
                else nn.Identity()
            ),
            nn.Conv1d(
                self.hidden_dim,
                self.hidden_dim,
                kernel_size=1,
            ),
            nn.BatchNorm1d(self.hidden_dim),
            nn.ReLU(inplace=False),
        )

        self.temporal_projection = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels=self.hidden_dim,
                out_channels=self.hidden_dim,
                kernel_size=(self.kernel_size, 1),
                stride=(1, 1),
                padding=(0, 0),
                output_padding=(0, 0),
                groups=self.hidden_dim,
                bias=False,
                dilation=(1, 1),
            ),
            nn.BatchNorm2d(self.hidden_dim),
        )

        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        if x.shape[-1] < self.kernel_size:
            raise ValueError(
                f"Input sequence length {x.shape[-1]} "
                f"is shorter than kernel size {self.kernel_size}"
            )

        x = self.input_projection(x)
        residual = x

        out = self.net(x)
        out = out.unsqueeze(-1)
        out = self.temporal_projection(out)
        out = out.squeeze(-1)

        if out.shape != residual.shape:
            raise RuntimeError(
                f"Residual shape {residual.shape} does not match "
                f"projected shape {out.shape}"
            )

        return self.relu(residual + out)


class Wave2Vector(nn.Module):
    def __init__(
        self,
        n_channels=96,
        hidden_dim=32,
        num_blocks_per_band=2,
        output_dim=2,
        dropout=0.2,
        n_bands=1,
        use_dynamic_gate=False,
        uniform_fusion=False,
        segment_output=False,
        band_kernel_size=None,
        use_shared_encoder=True,
    ):
        super().__init__()

        self.n_channels = int(n_channels)
        self.n_bands = int(n_bands)
        self.hidden_dim = int(hidden_dim)
        self.use_dynamic_gate = bool(use_dynamic_gate)
        self.uniform_fusion = bool(uniform_fusion)
        self.segment_output = bool(segment_output)
        self.use_shared_encoder = bool(use_shared_encoder)
        self.band_kernel_size = band_kernel_size

        if self.use_dynamic_gate and self.uniform_fusion:
            raise ValueError(
                "use_dynamic_gate and uniform_fusion "
                "cannot both be enabled"
            )

        default_kernel_sizes = [
            31,
            21,
            15,
            11,
            7,
            5,
            3,
        ]

        if band_kernel_size is not None:
            band_kernel_size = int(
                band_kernel_size
            )

            if band_kernel_size < 1:
                raise ValueError(
                    "band_kernel_size must be positive"
                )

            band_kernel_sizes = [
                band_kernel_size
            ] * self.n_bands
        elif self.n_bands <= len(
            default_kernel_sizes
        ):
            band_kernel_sizes = (
                default_kernel_sizes[
                    :self.n_bands
                ]
            )
        else:
            band_kernel_sizes = (
                default_kernel_sizes
                + [3]
                * (
                    self.n_bands
                    - len(
                        default_kernel_sizes
                    )
                )
            )

        self.band_kernel_sizes = (
            band_kernel_sizes
        )

        def build_encoder():
            return nn.Sequential(
                nn.Conv2d(
                    1,
                    self.hidden_dim,
                    kernel_size=(3, 1),
                    padding=(1, 0),
                ),
                nn.BatchNorm2d(
                    self.hidden_dim
                ),
                nn.ReLU(inplace=False),
                (
                    nn.Dropout2d(dropout)
                    if dropout > 0
                    else nn.Identity()
                ),
                *[
                    ResidualBlock2D(
                        self.hidden_dim,
                        self.hidden_dim,
                        kernel_size=(3, 1),
                        dropout=dropout,
                    )
                    for _ in range(
                        num_blocks_per_band
                    )
                ],
            )

        def build_channel_pool():
            return nn.Sequential(
                    nn.Conv2d(
                        self.hidden_dim,
                        self.hidden_dim,
                        kernel_size=(
                            1,
                            self.n_channels,
                        ),
                    ),
                    nn.BatchNorm2d(
                        self.hidden_dim
                    ),
                    nn.ReLU(
                        inplace=False
                    ),
                )

        if self.use_shared_encoder:
            self.encoder = build_encoder()
            self.channel_pool = build_channel_pool()
            self.encoders = None
            self.channel_pools = None
        else:
            self.encoder = None
            self.channel_pool = None
            self.encoders = nn.ModuleList(
                [build_encoder() for _ in range(self.n_bands)]
            )
            self.channel_pools = nn.ModuleList(
                [build_channel_pool() for _ in range(self.n_bands)]
            )

        self.band_adapters = (
            nn.ModuleList(
                [
                    BandTemporalAdapter(
                        hidden_dim=(
                            self.hidden_dim
                        ),
                        kernel_size=kernel,
                        dropout=dropout,
                        in_channels=self.hidden_dim,
                    )
                    for kernel
                    in self.band_kernel_sizes
                ]
            )
        )

        self.decoder = nn.Sequential(
            nn.Conv1d(
                self.hidden_dim,
                self.hidden_dim,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm1d(
                self.hidden_dim
            ),
            nn.ReLU(inplace=False),
            (
                nn.Dropout(dropout)
                if dropout > 0
                else nn.Identity()
            ),
            nn.Conv1d(
                self.hidden_dim,
                self.hidden_dim,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm1d(
                self.hidden_dim
            ),
            nn.ReLU(inplace=False),
        )

        if self.use_dynamic_gate:
            if self.segment_output:
                self.gate_head = (
                    nn.Linear(
                        self.hidden_dim,
                        1,
                    )
                )
            else:
                self.gate_head = (
                    nn.Conv1d(
                        self.hidden_dim,
                        1,
                        kernel_size=1,
                    )
                )
        elif not self.uniform_fusion:
            self.band_logits = (
                nn.Parameter(
                    torch.zeros(
                        self.n_bands
                    )
                )
            )

        if self.segment_output:
            self.output_layer = nn.Linear(
                self.hidden_dim,
                output_dim,
            )
        else:
            self.output_layer = nn.Conv1d(
                self.hidden_dim,
                output_dim,
                kernel_size=1,
            )

    def get_static_band_weights(self):
        return torch.softmax(
            self.band_logits,
            dim=0,
        )

    def forward(self, x):
        N, F, T, C = x.shape

        if F != self.n_bands:
            raise ValueError(
                f"Expected {self.n_bands} bands, got {F}"
            )

        if C != self.n_channels:
            raise ValueError(
                f"Expected {self.n_channels} channels, got {C}"
            )

        if self.use_shared_encoder:
            shared = rearrange(
                x,
                "n f t c -> (n f) 1 t c",
            )

            shared = self.encoder(
                shared
            )

            shared = self.channel_pool(
                shared
            ).squeeze(-1)

            band_features = rearrange(
                shared,
                "(n f) h t -> n f h t",
                n=N,
                f=F,
            )
        else:
            independent_features = []
            for band_idx in range(F):
                band_input = x[:, band_idx].unsqueeze(1)
                band_input = self.encoders[band_idx](band_input)
                band_input = self.channel_pools[band_idx](band_input).squeeze(-1)
                independent_features.append(band_input)
            band_features = torch.stack(independent_features, dim=1)

        adapted_features = []

        for band_idx in range(F):
            band_input = band_features[
                :,
                band_idx,
            ]

            band_output = (
                self.band_adapters[
                    band_idx
                ](
                    band_input
                )
            )

            adapted_features.append(
                band_output
            )

        band_features = torch.stack(
            adapted_features,
            dim=1,
        )

        if self.segment_output:
            if self.use_dynamic_gate:
                band_vectors = (
                    band_features.mean(
                        dim=-1
                    )
                )

                gate_scores = (
                    self.gate_head(
                        band_vectors
                    ).squeeze(-1)
                )

                band_weights = (
                    torch.softmax(
                        gate_scores,
                        dim=1,
                    ).view(
                        N,
                        F,
                        1,
                        1,
                    )
                )

            elif self.uniform_fusion:
                band_weights = (
                    band_features.new_full(
                        (
                            1,
                            F,
                            1,
                            1,
                        ),
                        1.0 / F,
                    )
                )

            else:
                band_weights = (
                    self.get_static_band_weights()
                    .view(
                        1,
                        F,
                        1,
                        1,
                    )
                )

            fused = (
                band_features
                * band_weights
            ).sum(
                dim=1
            )

            decoded = self.decoder(
                fused
            )

            stable = decoded.mean(
                dim=-1
            )

            return self.output_layer(
                stable
            )

        if self.use_dynamic_gate:
            gate_input = rearrange(
                band_features,
                "n f h t -> (n f) h t",
            )

            gate_scores = self.gate_head(
                gate_input
            )

            gate_scores = rearrange(
                gate_scores,
                "(n f) one t -> n f one t",
                n=N,
                f=F,
            )

            band_weights = (
                torch.softmax(
                    gate_scores,
                    dim=1,
                )
            )

        elif self.uniform_fusion:
            band_weights = (
                band_features.new_full(
                    (
                        1,
                        F,
                        1,
                        1,
                    ),
                    1.0 / F,
                )
            )

        else:
            band_weights = (
                self.get_static_band_weights()
                .view(
                    1,
                    F,
                    1,
                    1,
                )
            )

        fused = (
            band_features
            * band_weights
        ).sum(
            dim=1
        )

        decoded = self.decoder(
            fused
        )

        output = self.output_layer(
            decoded
        )

        return rearrange(
            output,
            "n d t -> n t d",
        )
