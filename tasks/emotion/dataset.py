import torch
from torch.utils.data import Dataset
from einops import rearrange


# class MovieClassificationDataset(Dataset):
#     def __init__(self, pt_files):
#         self.pt_files = pt_files
#         xs = []
#         ys = []

#         for f in pt_files:
#             data = torch.load(f, map_location="cpu", weights_only=True)
#             xs.append(data["lfp"])
#             ys.append(data["label"].view(()))

#         self.x = torch.stack(xs, dim=0)
#         self.y = torch.stack(ys, dim=0).long()

#         print("Loaded movie dataset")
#         print(f"  Files: {len(pt_files)}")
#         print(f"  X shape: {self.x.shape}")
#         print(f"  y shape: {self.y.shape}")
#         print(f"  label counts: {torch.bincount(self.y)}")

#     def __len__(self):
#         return len(self.y)

#     def __getitem__(self, idx):
#         x = self.x[idx]

#         if x.ndim == 2:
#             # raw: [T, C] -> [1, T, C]
#             x = rearrange(x, "t c -> 1 t c")
#         elif x.ndim == 3:
#             # harmonic: [T, C, F] -> [F, T, C]
#             x = rearrange(x, "t c f -> f t c")
#         else:
#             raise ValueError(f"Unsupported x shape: {x.shape}")

#         y = self.y[idx]
#         return x.float(), y

#     def compute_normalization_stats(self):
#         if self.x.ndim == 3:
#             # [N, T, C]
#             reduce_dims = (0, 1)
#         elif self.x.ndim == 4:
#             # [N, T, C, F]
#             reduce_dims = (0, 1)
#         else:
#             raise ValueError(f"Unsupported x shape: {self.x.shape}")

#         return {
#             "x_mean": self.x.float().mean(dim=reduce_dims, keepdim=True),
#             "x_std": self.x.float().std(dim=reduce_dims, keepdim=True).clamp(min=1e-6),
#         }

#     def apply_normalization(self, stats):
#         self.x = (self.x.float() - stats["x_mean"]) / stats["x_std"]


class MovieClassificationDataset(Dataset):
    # def __init__(self, pt_files, stage="emotion", pool_size=100, label_key="label"):
    #     self.pt_files = pt_files
    #     self.stage = stage
    #     self.pool_size = pool_size
    #     self.label_key = label_key

    #     xs = []
    #     ys = []

    #     for f in pt_files:
    #         data = torch.load(f, map_location="cpu", weights_only=True)
    #         xs.append(data["lfp"])
    #         # ys.append(data["label"].view(()))
    #         ys.append(data[self.label_key].view(()))

    #     self.x = torch.stack(xs, dim=0)
    #     self.y = torch.stack(ys, dim=0).long()

    #     print("Loaded movie dataset")
    #     print(f"  Files: {len(pt_files)}")
    #     print(f"  Stage: {self.stage}")
    #     print(f"  Pool size: {self.pool_size}")
    #     print(f"  X shape: {self.x.shape}")
    #     print(f"  y shape: {self.y.shape}")
    #     print(f"  label counts: {torch.bincount(self.y)}")


    def __init__(self, pt_files, stage="emotion", pool_size=100, label_key="label", baseline_correction=False):
        self.pt_files = pt_files
        self.stage = stage
        self.pool_size = pool_size
        self.label_key = label_key
        self.baseline_correction = baseline_correction

        xs, ys = [], []

        for f in pt_files:
            data = torch.load(f, map_location="cpu", weights_only=True)
            trial = data["lfp"]
            x = self._temporal_pool(self._select_stage(trial))

            if self.baseline_correction:
                waiting = self._temporal_pool(trial[0:2500])
                x = x - waiting.mean(dim=0, keepdim=True)

            xs.append(x)
            ys.append(data[self.label_key].view(()))

        self.x = torch.stack(xs, dim=0)
        self.y = torch.stack(ys, dim=0).long()

        print("Loaded movie dataset")
        print(f"  Files: {len(pt_files)}")
        print(f"  Stage: {stage}")
        print(f"  Pool size: {pool_size}")
        print(f"  X shape: {self.x.shape}")
        print(f"  y shape: {self.y.shape}")
        print(f"  label counts: {torch.bincount(self.y)}")

        self.stage = "full"
        self.pool_size = None


    def __len__(self):
        return len(self.y)

    def _select_stage(self, x):
        if self.stage == "waiting":
            return x[0:2500]
        if self.stage == "context":
            return x[2500:4000]
        if self.stage == "emotion":
            return x[4000:7000]
        if self.stage == "context_emotion":
            return x[2500:7000]
        if self.stage == "full":
            return x[0:7000]

        raise ValueError(f"Unknown stage: {self.stage}")

    def _temporal_pool(self, x):
        if self.pool_size is None or self.pool_size <= 1:
            return x

        usable = (x.shape[0] // self.pool_size) * self.pool_size
        x = x[:usable]

        # if x.ndim == 2:
        #     return x.reshape(-1, self.pool_size, x.shape[1]).mean(dim=1)

        # if x.ndim == 3:
        #     return x.reshape(
        #         -1,
        #         self.pool_size,
        #         x.shape[1],
        #         x.shape[2],
        #     ).mean(dim=1)

        if x.ndim == 2:
            x = x.float()
            x = x.reshape(-1, self.pool_size, x.shape[1])
            # return torch.sqrt((x ** 2).mean(dim=1) + 1e-8)

            power = (x ** 2).mean(dim=1)
            return torch.log1p(power)

        if x.ndim == 3:
            x = x.float()
            x = x.reshape(-1, self.pool_size, x.shape[1], x.shape[2])

            power = (x ** 2).mean(dim=1)
            return torch.log1p(power)

        raise ValueError(f"Unsupported x shape for pooling: {x.shape}")

    def __getitem__(self, idx):
        x = self.x[idx]
        x = self._select_stage(x)
        x = self._temporal_pool(x)

        if x.ndim == 2:
            # raw: [T, C] -> [1, T, C]
            x = rearrange(x, "t c -> 1 t c")
        elif x.ndim == 3:
            # harmonic: [T, C, F] -> [F, T, C]
            x = rearrange(x, "t c f -> f t c")
        else:
            raise ValueError(f"Unsupported x shape: {x.shape}")

        y = self.y[idx]
        return x.float(), y

    def compute_normalization_stats(self):
        if self.x.ndim == 3:
            reduce_dims = (0, 1)
        elif self.x.ndim == 4:
            reduce_dims = (0, 1)
        else:
            raise ValueError(f"Unsupported x shape: {self.x.shape}")

        return {
            "x_mean": self.x.float().mean(dim=reduce_dims, keepdim=True),
            "x_std": self.x.float().std(dim=reduce_dims, keepdim=True).clamp(min=1e-6),
        }

    def apply_normalization(self, stats):
        self.x = (self.x.float() - stats["x_mean"]) / stats["x_std"]