import torch
import torch.nn as nn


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
    def __init__(self, hidden_dim, kernel_size=3, dropout=0.0):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv1d(
                hidden_dim,
                hidden_dim,
                kernel_size=kernel_size,
                padding=0,
                groups=hidden_dim,
            ),
            nn.BatchNorm1d(hidden_dim),
            # nn.ReLU(inplace=True),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1),
            nn.BatchNorm1d(hidden_dim),
            # nn.ReLU(inplace=True),
            nn.ReLU(inplace=False),
        )
        # self.relu = nn.ReLU(inplace=True)
        # self.temporal_projection = nn.Sequential(
        #     nn.ConvTranspose1d(
        #         hidden_dim,
        #         hidden_dim,
        #         kernel_size=kernel_size,
        #         stride=1,
        #         padding=0,
        #         groups=hidden_dim,
        #         bias=False,
        #     ),
        #     nn.BatchNorm1d(hidden_dim),
        # )
        self.temporal_projection = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels=hidden_dim,
                out_channels=hidden_dim,
                kernel_size=(kernel_size, 1),
                stride=(1, 1),
                padding=(0, 0),
                output_padding=(0, 0),
                groups=hidden_dim,
                bias=False,
                dilation=(1, 1),
            ),
            nn.BatchNorm2d(hidden_dim),
        )
        # self.relu = nn.ReLU(inplace=True)
        self.relu = nn.ReLU(inplace=False)

    # def forward(self, x):
    #     residual = x

    #     out = self.net(x)
    #     out = self.temporal_projection(out)

    #     assert out.shape == residual.shape, (
    #         f"Residual shape {residual.shape} does not match "
    #         f"projected shape {out.shape}"
    #     )

    #     # return self.relu(x + self.net(x))
    #     return self.relu(residual + out)
    
    def forward(self, x):
        residual = x                         # [B, H, 50]
        out = self.net(x)                    # [B, H, 50-k+1]
        out = out.unsqueeze(-1)              # [B, H, 50-k+1, 1]
        out = self.temporal_projection(out)  # [B, H, 50, 1]
        out = out.squeeze(-1)                # [B, H, 50]

        # assert out.shape == residual.shape, (
        #     f"Residual shape {residual.shape} does not match "
        #     f"projected shape {out.shape}"
        # )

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
        segment_output = False
    ):
        super().__init__()

        self.n_channels = n_channels
        self.n_bands = n_bands
        self.use_dynamic_gate = use_dynamic_gate
        self.segment_output = segment_output
        self.uniform_fusion = uniform_fusion

        if self.use_dynamic_gate and self.uniform_fusion:
            raise ValueError(
                "use_dynamic_gate and uniform_fusion cannot both be enabled"
            )

        # different kernels for different bands
        # default_kernel_sizes = [21, 15, 11, 9, 7, 5, 3]
        default_kernel_sizes = [31, 21, 15, 11, 7, 5, 3]

        if n_bands <= len(default_kernel_sizes):
            band_kernel_sizes = default_kernel_sizes[:n_bands]
        else:
            band_kernel_sizes = default_kernel_sizes + [3] * (n_bands - len(default_kernel_sizes))

        self.band_adapters = nn.ModuleList([
            BandTemporalAdapter(
                hidden_dim=hidden_dim,
                kernel_size=k,
                dropout=dropout,
            )
            for k in band_kernel_sizes
        ])

        self.encoder = nn.Sequential(
            nn.Conv2d(1, hidden_dim, kernel_size=(3, 1), padding=(1, 0)),
            nn.BatchNorm2d(hidden_dim),
            # nn.ReLU(inplace=True),
            nn.ReLU(inplace=False),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            *[
                ResidualBlock2D(
                    hidden_dim,
                    hidden_dim,
                    kernel_size=(3, 1),
                    dropout=dropout,
                )
                for _ in range(num_blocks_per_band)
            ]
        )

        self.channel_pool = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=(1, n_channels)),
            nn.BatchNorm2d(hidden_dim),
            # nn.ReLU(inplace=True),
            nn.ReLU(inplace=False),
        )

        self.decoder = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            # nn.ReLU(inplace=True),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            # nn.ReLU(inplace=True),
            nn.ReLU(inplace=False),
        )

        if use_dynamic_gate:
            if segment_output:
                self.gate_head = nn.Linear(hidden_dim, 1)
            else:
                self.gate_head = nn.Conv1d(hidden_dim, 1, kernel_size=1)

        elif not uniform_fusion:
            self.band_logits = nn.Parameter(torch.zeros(n_bands))
            
        if segment_output:
            self.output_layer = nn.Linear(hidden_dim, output_dim)
        else:
            self.output_layer = nn.Conv1d(hidden_dim, output_dim, kernel_size=1)


    def get_static_band_weights(self):
        return torch.softmax(self.band_logits, dim=0)

    def forward(self, x):
        N, F, T, C = x.shape

        # assert F == self.n_bands, f"Expected {self.n_bands} bands, got {F}"
        # assert C == self.n_channels, f"Expected {self.n_channels} channels, got {C}"

        # [N, F, T, C] -> [N*F, 1, T, C]
        # x = rearrange(x, "n f t c -> (n f) 1 t c")
        x = x.reshape(N * F, 1, T, C)

        # [N*F, 1, T, C] -> [N*F, H, T, C]
        x = self.encoder(x)

        # [N*F, H, T, C] -> [N*F, H, T, 1] -> [N*F, H, T]
        x = self.channel_pool(x).squeeze(-1)

        # [N*F, H, T] -> [N, F, H, T]
        # band_features = rearrange(x, "(n f) h t -> n f h t", n=N, f=F)
        H = x.shape[1]
        band_features = x.reshape(N, F, H, T)

        adapted_features = []
        for band_idx in range(self.n_bands):
            z = band_features[:, band_idx]  # [N, H, T]
            z = self.band_adapters[band_idx](z)
            adapted_features.append(z)

        band_features = torch.stack(adapted_features, dim=1)  # [N, F, H, T]


        if self.segment_output:

            if self.use_dynamic_gate:

                band_vectors = band_features.mean(dim=-1)       # [N, F, H]
                gate_scores = self.gate_head(band_vectors).squeeze(-1)
                band_weights = torch.softmax(
                    gate_scores, dim=1
                ).view(N, F, 1, 1)

            elif self.uniform_fusion:

                band_weights = band_features.new_full(
                    (1, F, 1, 1),
                    1.0 / F,
                )

            else:

                band_weights = self.get_static_band_weights().view(
                    1, F, 1, 1
                )

            # [N, F, H, T] * [N/1, F, 1, 1] -> [N, F, H, T]
            # sum over F -> [N, H, T]
            fused = (band_features * band_weights).sum(dim=1)
            
            # [N, H, T] -> [N, H, T]
            decoded = self.decoder(fused)
            # [N, H, T] -> [N, H]
            stable = decoded.mean(dim=-1)
            # [N, H] -> [N, 2]
            out = self.output_layer(stable)

            return out


        if self.use_dynamic_gate:
            # gate_input = rearrange(
            #     band_features,
            #     "n f h t -> (n f) h t",
            # )
            H = band_features.shape[2]
            gate_input = band_features.reshape(N * F, H, T)

            gate_scores = self.gate_head(gate_input)

            # gate_scores = rearrange(
            #     gate_scores,
            #     "(n f) one t -> n f one t",
            #     n=N,
            #     f=F,
            # )
            gate_scores = gate_scores.reshape(N, F, 1, T)

            band_weights = torch.softmax(gate_scores, dim=1)

        elif self.uniform_fusion:
            # [1, F, 1, 1]
            band_weights = band_features.new_full(
                (1, F, 1, 1),
                1.0 / F,
            )

        else:
            band_weights = self.get_static_band_weights().view(
                1, F, 1, 1
            )

        # [N, F, H, T] * [N/1, F, 1, T/1] -> [N, F, H, T]
        # sum over F -> [N, H, T]
        fused = (band_features * band_weights).sum(dim=1)

        # [N, H, T] -> [N, 2, T]
        decoded = self.decoder(fused)

        # [N, 2, T] -> [N, T, 2]
        out = self.output_layer(decoded) 
        # out = rearrange(out, "n d t -> n t d")
        out = out.permute(0, 2, 1).contiguous()

        return out
