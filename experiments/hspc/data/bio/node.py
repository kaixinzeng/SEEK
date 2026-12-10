from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

try:
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import ModelCheckpoint
except Exception:
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint

try:
    import anndata as ad
except Exception:
    ad = None

try:
    from geomloss import SamplesLoss
except Exception:
    SamplesLoss = None


def _to_numpy(x: Any, dtype=np.float32) -> np.ndarray:
    try:
        from scipy import sparse
        if sparse.issparse(x):
            x = x.toarray()
    except Exception:
        pass
    return np.asarray(x, dtype=dtype)


class MLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden: Sequence[int] = (128, 128),
        activation: str = "tanh",
    ):
        super().__init__()
        acts = {
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "tanh": nn.Tanh,
            "silu": nn.SiLU,
            "leakyrelu": lambda: nn.LeakyReLU(0.2),
        }
        act = acts[activation.lower()]
        layers: List[nn.Module] = []
        last = int(in_dim)
        for h in hidden:
            layers += [nn.Linear(last, int(h)), act()]
            last = int(h)
        layers.append(nn.Linear(last, int(out_dim)))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TimeSlicedAnnDataset(torch.utils.data.IterableDataset):
    def __init__(
        self,
        adata: "ad.AnnData",
        time_key: str,
        use_key: str = "X_pca",
        weight_key: str = "W",
        indices: Optional[np.ndarray] = None,
        batch_size: int = 2000,
        infinite: bool = True,
        seed: int = 0,
    ):
        super().__init__()
        if ad is None:
            raise ImportError("anndata is required")
        self.adata = adata
        self.time_key = time_key
        self.use_key = use_key
        self.weight_key = weight_key
        self.batch_size = int(batch_size)
        self.infinite = bool(infinite)
        self.seed = int(seed)
        self.indices = np.arange(adata.n_obs) if indices is None else np.asarray(indices)

        times = np.asarray(adata.obs[time_key].values)[self.indices]
        self.times = np.sort(np.unique(times))
        self.group_indices = [self.indices[times == tv] for tv in self.times]
        if weight_key not in adata.obs.columns:
            adata.obs[weight_key] = 1.0

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + (int(info.id) if info else 0))
        while True:
            X_list, W_list = [], []
            for idx_pool in self.group_indices:
                idx = rng.choice(idx_pool, size=self.batch_size, replace=True)
                X_list.append(self._get_X(idx))
                W_list.append(self._get_W(idx))
            t = torch.as_tensor(self.times, dtype=torch.float32)
            X = torch.stack(X_list, dim=1)                      # [B, T, d]
            W = torch.stack(W_list, dim=1).unsqueeze(-1)        # [B, T, 1]
            yield t, X, W
            if not self.infinite:
                break

    def _get_X(self, idx: np.ndarray) -> torch.Tensor:
        if self.use_key == "X":
            x = self.adata.X[idx]
        elif self.use_key in self.adata.obsm:
            x = self.adata.obsm[self.use_key][idx]
        else:
            raise KeyError(f"use_key={self.use_key} not found in adata.X/adata.obsm")
        return torch.as_tensor(_to_numpy(x, dtype=np.float32))

    def _get_W(self, idx: np.ndarray) -> torch.Tensor:
        w = np.asarray(self.adata.obs[self.weight_key].values[idx], dtype=np.float32)
        return torch.as_tensor(w)


class TimeSlicedDataModule(pl.LightningDataModule):
    def __init__(
        self,
        adata: "ad.AnnData",
        time_key: str,
        use_key: str = "X_pca",
        weight_key: str = "W",
        train_key: str = "train",
        val_key: str = "val",
        batch_size: int = 2000,
        num_workers: int = 4,
        seed: int = 0,
        split_ratio: float = 0.8,
    ):
        super().__init__()
        self.adata = adata
        self.time_key = time_key
        self.use_key = use_key
        self.weight_key = weight_key
        self.train_key = train_key
        self.val_key = val_key
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.seed = int(seed)
        self.split_ratio = float(split_ratio)

        if weight_key not in adata.obs.columns:
            adata.obs[weight_key] = 1.0
        if train_key not in adata.obs.columns or val_key not in adata.obs.columns:
            self._make_stratified_split()
        else:
            tr = np.asarray(adata.obs[train_key].values).astype(bool)
            va = np.asarray(adata.obs[val_key].values).astype(bool)
            if tr.sum() == 0 or va.sum() == 0:
                self._make_stratified_split()

    def _make_stratified_split(self) -> None:
        times = np.asarray(self.adata.obs[self.time_key].values)
        rng = np.random.default_rng(self.seed)
        train = np.zeros(self.adata.n_obs, dtype=bool)
        val = np.zeros(self.adata.n_obs, dtype=bool)
        for tv in np.sort(np.unique(times)):
            idx = np.where(times == tv)[0]
            rng.shuffle(idx)
            if idx.size == 1:
                train[idx] = True
                continue
            n_train = max(1, min(idx.size - 1, int(np.floor(self.split_ratio * idx.size))))
            train[idx[:n_train]] = True
            val[idx[n_train:]] = True
        if val.sum() == 0 and self.adata.n_obs >= 2:
            all_idx = np.arange(self.adata.n_obs)
            rng.shuffle(all_idx)
            train[all_idx[0]] = False
            val[all_idx[0]] = True
        self.adata.obs[self.train_key] = train
        self.adata.obs[self.val_key] = val

    def _loader(self, idx: np.ndarray, seed: int):
        ds = TimeSlicedAnnDataset(
            self.adata,
            time_key=self.time_key,
            use_key=self.use_key,
            weight_key=self.weight_key,
            indices=idx,
            batch_size=self.batch_size,
            infinite=True,
            seed=seed,
        )
        pin_memory = torch.cuda.is_available()
        kwargs = dict(batch_size=None, num_workers=self.num_workers, pin_memory=pin_memory)
        if self.num_workers > 0:
            kwargs.update(dict(persistent_workers=True, prefetch_factor=2))
        return torch.utils.data.DataLoader(ds, **kwargs)

    def train_dataloader(self):
        idx = np.where(np.asarray(self.adata.obs[self.train_key].values).astype(bool))[0]
        return self._loader(idx, self.seed)

    def val_dataloader(self):
        idx = np.where(np.asarray(self.adata.obs[self.val_key].values).astype(bool))[0]
        return self._loader(idx, self.seed + 12345)


@dataclass
class BatchTensors:
    t: torch.Tensor    # [T]
    X: torch.Tensor    # [T, B, d]
    W: torch.Tensor    # [T, B, 1]


def process_time_sliced_batch(batch) -> BatchTensors:
    if not isinstance(batch, (tuple, list)) or len(batch) < 3:
        raise ValueError("Batch must be (t, X, W)")
    t, X, W = batch[:3]
    X = torch.transpose(X, 0, 1).contiguous()   # [T, B, d]
    W = torch.transpose(W, 0, 1).contiguous()   # [T, B, 1]
    W = W / (W.sum(dim=1, keepdim=True) + 1e-12)
    return BatchTensors(t=t, X=X, W=W)


def _candidate_scdiffeq_src_roots(user_path: Optional[str] = None) -> List[str]:
    candidates: List[str] = []
    if user_path:
        candidates.append(str(user_path))
    if os.environ.get("SCDIFFEQ_SRC"):
        candidates.append(os.environ["SCDIFFEQ_SRC"])
    here = Path(__file__).resolve().parent
    candidates += [
        str(here / "scdiffeq_unzip" / "scDiffEq-main" / "src"),
        str(here / "scDiffEq-main" / "src"),
        "/mnt/data/scdiffeq_unzip/scDiffEq-main/src",
        "/mnt/data/scDiffEq-main/src",
    ]
    out, seen = [], set()
    for c in candidates:
        if c not in seen:
            out.append(c)
            seen.add(c)
    return out


def _resolve_scdiffeq_src_root(user_path: Optional[str] = None) -> str:
    for cand in _candidate_scdiffeq_src_roots(user_path):
        if os.path.isdir(cand):
            return cand
    raise FileNotFoundError("Could not locate scDiffEq source directory")


def _import_scdiffeq_modules(user_path: Optional[str] = None) -> Dict[str, Any]:
    src_root = _resolve_scdiffeq_src_root(user_path)
    if src_root not in sys.path:
        sys.path.insert(0, src_root)
    try:
        from scdiffeq.tools import GridVelocity, VelocityEmbedding, velocity_graph
        from scdiffeq.tools.utils._transition_matrix import transition_matrix
    except Exception as e:
        raise ImportError(f"Failed to import scDiffEq modules: {type(e).__name__}: {e}") from e

    velocity_stream = None
    velocity_stream_error = None
    try:
        from scdiffeq.plotting import velocity_stream
    except Exception as e:
        velocity_stream_error = e

    return {
        "src_root": src_root,
        "velocity_graph": velocity_graph,
        "VelocityEmbedding": VelocityEmbedding,
        "GridVelocity": GridVelocity,
        "transition_matrix": transition_matrix,
        "velocity_stream": velocity_stream,
        "velocity_stream_error": velocity_stream_error,
        "manual_imports": [
            "from scdiffeq.tools import velocity_graph, VelocityEmbedding, GridVelocity",
            "from scdiffeq.plotting import velocity_stream",
            "from scdiffeq.tools.utils._transition_matrix import transition_matrix",
        ],
    }


class SimpleNeuralODEOT(pl.LightningModule):
    """Minimal Neural ODE trained by Sinkhorn optimal transport between time slices."""

    def __init__(
        self,
        adata: "ad.AnnData",
        time_key: str,
        use_key: str = "X_pca",
        weight_key: str = "W",
        hidden: Sequence[int] = (128, 128),
        activation: str = "tanh",
        ode_solver: str = "rk4",
        ode_steps: int = 1,
        ot_blur: float = 0.05,
        ot_scaling: float = 0.7,
        ot_p: int = 2,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
    ):
        super().__init__()
        if SamplesLoss is None:
            raise ImportError("geomloss is required")
        if adata is None:
            raise ValueError("adata must be provided")
        self.adata = adata
        self.time_key = time_key
        self.use_key = use_key
        self.weight_key = weight_key
        self.data_dim = int(adata.X.shape[1] if use_key == "X" else adata.obsm[use_key].shape[1])
        self.ode_solver = ode_solver.lower()
        self.ode_steps = max(1, int(ode_steps))
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)

        self.vector_field = MLP(self.data_dim, self.data_dim, hidden=hidden, activation=activation)
        self.ot_loss = SamplesLoss(
            loss="sinkhorn",
            backend="tensorized",
            p=int(ot_p),
            blur=float(ot_blur),
            scaling=float(ot_scaling),
            debias=True,
        )
        self.save_hyperparameters(ignore=["adata"])

    def drift_x(self, x: torch.Tensor) -> torch.Tensor:
        return self.vector_field(x)

    def flow_drift_x(self, x: torch.Tensor) -> torch.Tensor:
        return self.drift_x(x)

    def _euler_step(self, x: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        return x + dt * self.drift_x(x)

    def _rk4_step(self, x: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        half = 0.5 * dt
        k1 = self.drift_x(x)
        k2 = self.drift_x(x + half * k1)
        k3 = self.drift_x(x + half * k2)
        k4 = self.drift_x(x + dt * k3)
        return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def ode_step(self, x: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        dt_sub = dt / float(self.ode_steps)
        for _ in range(self.ode_steps):
            if self.ode_solver == "euler":
                x = self._euler_step(x, dt_sub)
            elif self.ode_solver == "rk4":
                x = self._rk4_step(x, dt_sub)
            else:
                raise ValueError("ode_solver must be 'euler' or 'rk4'")
        return x

    def rollout_from_first_time(self, x0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        xs = [x0]
        x = x0
        for k in range(1, int(t.numel())):
            dt = (t[k] - t[k - 1]).to(device=x.device, dtype=x.dtype)
            x = self.ode_step(x, dt)
            xs.append(x)
        return torch.stack(xs, dim=0)  # [T, B, d]

    def step(self, batch, batch_idx: int, stage: str) -> torch.Tensor:
        bt = process_time_sliced_batch(batch)
        t = bt.t.to(self.device)
        X = bt.X.to(self.device)
        W = bt.W.to(self.device)

        X_pred = self.rollout_from_first_time(X[0], t)
        loss_per_time = self.ot_loss(
            W.squeeze(-1).contiguous(),
            X_pred.contiguous(),
            W.squeeze(-1).contiguous(),
            X.contiguous(),
        )
        loss = loss_per_time.mean()
        self.log(f"{stage}/loss", loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=int(X.shape[1]))
        return loss

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        return self.step(batch, batch_idx, stage="train")

    def validation_step(self, batch, batch_idx: int) -> torch.Tensor:
        return self.step(batch, batch_idx, stage="val")

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)

    def _get_array_from_adata(self, key: Optional[str] = None) -> np.ndarray:
        key = self.use_key if key is None else key
        if key == "X":
            arr = self.adata.X
        else:
            if key not in self.adata.obsm:
                raise KeyError(f"key={key} not found in adata.obsm")
            arr = self.adata.obsm[key]
        arr = _to_numpy(arr, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected a 2D array for key={key}, got {arr.shape}")
        return arr

    def export_X_flow(self, X: Union[np.ndarray, torch.Tensor], batch_size: int = 8192) -> np.ndarray:
        X_np = X.detach().cpu().numpy() if isinstance(X, torch.Tensor) else np.asarray(X, dtype=np.float32)
        if X_np.ndim != 2 or int(X_np.shape[1]) != self.data_dim:
            raise ValueError(f"X must have shape [N,{self.data_dim}]")
        device = next(self.parameters()).device
        was_training = self.training
        self.eval()
        outs = []
        with torch.no_grad():
            for start in range(0, X_np.shape[0], max(1, int(batch_size))):
                xb = torch.as_tensor(X_np[start:start + batch_size], device=device, dtype=torch.float32)
                outs.append(self.flow_drift_x(xb).detach().cpu())
        if was_training:
            self.train()
        return torch.cat(outs, dim=0).numpy()

    def _basis_from_embedding_key(self, embedding_key: str) -> str:
        if not embedding_key.startswith("X_"):
            raise ValueError(f"embedding_key must look like 'X_umap', got {embedding_key}")
        return embedding_key[2:]

    def get_scdiffeq_import_report(self, scdiffeq_src_root: Optional[str] = None) -> Dict[str, Any]:
        mods = _import_scdiffeq_modules(user_path=scdiffeq_src_root)
        report = {
            "src_root": mods["src_root"],
            "manual_imports": mods["manual_imports"],
            "plotting_available": mods["velocity_stream"] is not None,
            "plotting_error": None if mods["velocity_stream_error"] is None else str(mods["velocity_stream_error"]),
        }
        self.adata.uns["scdiffeq_import_report"] = report
        return report

    def plot_flow_speed_on_umap(
        self,
        data_key: Optional[str] = None,
        umap_key: str = "X_umap",
        cmap: str = "viridis",
        point_size: float = 8.0,
        batch_size: int = 2048,
        return_details: bool = False,
        output_dir: Optional[str] = None,
    ) -> Union[np.ndarray, Dict[str, Any]]:
        import matplotlib.pyplot as plt

        if umap_key not in self.adata.obsm:
            raise ValueError(f"adata.obsm['{umap_key}'] not found")
        if output_dir is not None:
            os.makedirs(output_dir, exist_ok=True)

        X_state = self._get_array_from_adata(self.use_key if data_key is None else data_key)
        speeds = np.linalg.norm(self.export_X_flow(X_state, batch_size=batch_size), axis=1)
        umap2d = np.asarray(self.adata.obsm[umap_key])[:, :2]

        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        sc = ax.scatter(umap2d[:, 0], umap2d[:, 1], c=speeds, s=point_size, cmap=cmap, edgecolors="none")
        cb = plt.colorbar(sc, ax=ax)
        cb.set_label("flow speed")
        ax.set_title("Flow speed on UMAP")
        ax.set_xlabel("UMAP1")
        ax.set_ylabel("UMAP2")
        plt.tight_layout()
        if output_dir is not None:
            fig.savefig(os.path.join(output_dir, "flow_speed_on_umap.png"), dpi=300, bbox_inches="tight")
        if return_details:
            return {"speed": speeds, "figure": fig, "axes": ax, "colorbar": cb}
        return speeds

    def build_streamlines(
        self,
        data_key: Optional[str] = None,
        embedding_key: str = "X_UMAP",
        n_neighbors: int = 15,
        vector_batch_size: int = 256,
        n_pcs: Optional[int] = None,
        random_state: int = 0,
        neighbor_method: str = "umap",
        neighbor_metric: str = "euclidean",
        split_negative: bool = True,
        velocity_key: str = "velocity",
        drift_key: str = "X_drift",
        retain_scale: bool = False,
        self_transitions: bool = True,
        use_negative_cosines: bool = True,
        transition_scale: float = 10.0,
        force_dense: bool = False,
        disable_dense: bool = True,
        grid_density: float = 1.0,
        smooth: float = 0.5,
        smooth_neighbors: Optional[int] = None,
        min_mass: float = 1.0,
        autoscale: bool = True,
        stream_adjust: bool = True,
        cutoff_percentile: float = 0.05,
        grid_key: Optional[str] = None,
        e_grid_key: str = "E_grid",
        v_grid_key: str = "V_grid",
        scdiffeq_src_root: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Build a streamplot-compatible velocity grid using this model's vector field.

        The learned velocity is exported by self.export_X_flow(X_state). The resulting
        embedding-grid velocity is stored in both the original keys used by this file
        and the spaTrack-style keys:

            adata.uns[e_grid_key] = E_grid
            adata.uns[v_grid_key] = V_grid
        """
        mods = _import_scdiffeq_modules(user_path=scdiffeq_src_root)
        used_data_key = self.use_key if data_key is None else data_key
        basis = self._basis_from_embedding_key(embedding_key)
        X_state = self._get_array_from_adata(used_data_key)
        if int(X_state.shape[1]) != self.data_dim:
            raise ValueError(f"data_key dim={X_state.shape[1]} but model expects {self.data_dim}")
        if embedding_key not in self.adata.obsm:
            raise KeyError(f"embedding_key={embedding_key} not found in adata.obsm")

        # Cell-level velocity comes from the trained Neural ODE, not from spaTrack.
        self.adata.obsm[drift_key] = self.export_X_flow(X_state, batch_size=int(vector_batch_size))

        neighbor_kwargs = {
            "n_neighbors": int(n_neighbors),
            "n_pcs": n_pcs,
            "use_rep": None if used_data_key == "X" else used_data_key,
            "random_state": random_state,
            "method": neighbor_method,
            "metric": neighbor_metric,
            "force": True,
        }
        mods["velocity_graph"](
            adata=self.adata,
            state_key=used_data_key,
            velocity_key=drift_key,
            n_pcs=n_pcs,
            velocity_key_added=velocity_key,
            split_negative=split_negative,
            silent=True,
            neighbor_kwargs=neighbor_kwargs,
        )

        velocity_embedding = mods["VelocityEmbedding"](
            velocity_key=velocity_key,
            self_transitions=self_transitions,
            use_negative_cosines=use_negative_cosines,
            T_scale=transition_scale,
        )
        X_emb, V_emb = velocity_embedding(adata=self.adata, basis=basis, retain_scale=retain_scale)

        T = mods["transition_matrix"](
            adata=self.adata,
            velocity_key=velocity_key,
            self_transitions=self_transitions,
            use_negative_cosines=use_negative_cosines,
            scale=transition_scale,
            force_dense=force_dense,
            disable_dense=disable_dense,
            return_cls=False,
        )

        grid_velocity = mods["GridVelocity"](
            density=grid_density,
            smooth=smooth,
            n_neighbors=smooth_neighbors,
            min_mass=min_mass,
            autoscale=autoscale,
            stream_adjust=stream_adjust,
            cutoff_percentile=cutoff_percentile,
        )
        X_grid, V_grid = grid_velocity(X_emb=X_emb, V_emb=V_emb)

        out_grid_key = f"{embedding_key}_stream_grid" if grid_key is None else grid_key
        self.adata.uns[out_grid_key] = {
            "X_grid": X_grid,
            "V_grid": V_grid,
            "basis": basis,
            "data_key": used_data_key,
            "embedding_key": embedding_key,
            "drift_key": drift_key,
            "velocity_key": velocity_key,
            "n_neighbors": int(n_neighbors),
            "vector_batch_size": int(vector_batch_size),
            "manual_imports": mods["manual_imports"],
            "src_root": mods["src_root"],
        }

        # spaTrack-style storage convention.
        self.adata.uns[e_grid_key] = X_grid
        self.adata.uns[v_grid_key] = V_grid
        self.adata.obsm[f"{embedding_key}_velocity"] = np.asarray(V_emb)
        self.adata.uns["model_velocity_spt_style"] = {
            "source": "SimpleNeuralODEOT.export_X_flow",
            "embedding_key": embedding_key,
            "data_key": used_data_key,
            "drift_key": drift_key,
            "velocity_key": velocity_key,
            "grid_key": out_grid_key,
            "e_grid_key": e_grid_key,
            "v_grid_key": v_grid_key,
            "n_neighbors": int(n_neighbors),
            "vector_batch_size": int(vector_batch_size),
        }
        self.adata.uns["scdiffeq_import_report"] = {
            "src_root": mods["src_root"],
            "manual_imports": mods["manual_imports"],
            "plotting_available": mods["velocity_stream"] is not None,
            "plotting_error": None if mods["velocity_stream_error"] is None else str(mods["velocity_stream_error"]),
        }
        return {
            "X_state": X_state,
            "X_emb": X_emb,
            "V_emb": V_emb,
            "X_grid": X_grid,
            "V_grid": V_grid,
            "E_grid": X_grid,
            "T": T,
            "grid_key": out_grid_key,
            "e_grid_key": e_grid_key,
            "v_grid_key": v_grid_key,
            "import_report": self.adata.uns["scdiffeq_import_report"],
        }

    def plot_streamlines(
        self,
        embedding_key: str = "X_UMAP",
        grid_key: Optional[str] = None,
        e_grid_key: str = "E_grid",
        v_grid_key: str = "V_grid",
        ptime_key: Optional[str] = "ptime",
        color: Optional[str] = "cluster",
        figsize: Tuple[float, float] = (10.0, 4.0),
        ptime_cmap: str = "Reds",
        point_size: float = 120.0,
        point_alpha: float = 0.4,
        legend_loc: Optional[str] = None,
        palette: Optional[Union[str, Sequence[str]]] = None,
        stream_color: str = "black",
        linewidth: float = 1.5,
        stream_density: float = 1.8,
        density: Optional[float] = None,
        arrowsize: float = 1.2,
        title: str = "streamplot",
        frameon: bool = False,
        save: Optional[str] = None,
        show: bool = True,
        return_details: bool = True,
        # Backward-compatible aliases from the earlier custom plotter.
        point_color: str = "dodgerblue",
        point_color_key: Optional[str] = None,
        point_cmap: Optional[str] = None,
        colorbar_label: Optional[str] = None,
        color_percentile_clip: Optional[Tuple[float, float]] = None,
        add_margin: float = 0.1,
        scdiffeq_src_root: Optional[str] = None,
        use_original_plotting: bool = False,
    ) -> Any:
        """Plot streamlines with the spaTrack-like layout, using original function name."""
        import matplotlib.pyplot as plt

        if point_color_key is not None and (ptime_key is None or ptime_key not in self.adata.obs.columns):
            ptime_key = point_color_key
        if point_cmap is not None:
            ptime_cmap = point_cmap

        if embedding_key not in self.adata.obsm:
            raise KeyError(f"embedding_key={embedding_key} not found in adata.obsm")

        if e_grid_key in self.adata.uns and v_grid_key in self.adata.uns:
            E_grid = np.asarray(self.adata.uns[e_grid_key])
            V_grid = np.asarray(self.adata.uns[v_grid_key])
        else:
            used_grid_key = f"{embedding_key}_stream_grid" if grid_key is None else grid_key
            if used_grid_key not in self.adata.uns:
                raise KeyError(
                    f"No velocity grid found. Expected adata.uns['{e_grid_key}']/adata.uns['{v_grid_key}'] "
                    f"or adata.uns['{used_grid_key}']. Run build_streamlines() first."
                )
            grid = self.adata.uns[used_grid_key]
            E_grid = np.asarray(grid["X_grid"])
            V_grid = np.asarray(grid["V_grid"])

        Y = np.asarray(self.adata.obsm[embedding_key])[:, :2]
        stream_density_use = stream_density if density is None else density

        def _basis_candidates() -> List[str]:
            cands: List[str] = [embedding_key]
            if embedding_key.startswith("X_"):
                b = embedding_key[2:]
                cands.extend([b, b.lower()])
            out, seen = [], set()
            for c in cands:
                if c not in seen:
                    out.append(c)
                    seen.add(c)
            return out

        def _manual_embedding(ax, color_key: Optional[str], *, cmap: str, title_text: str, is_ptime: bool):
            if color_key is None or color_key not in self.adata.obs.columns:
                ax.scatter(Y[:, 0], Y[:, 1], s=point_size, c=point_color, alpha=point_alpha, edgecolors="none")
            else:
                vals = self.adata.obs[color_key].values
                try:
                    vals_float = np.asarray(vals, dtype=float)
                    vmin = vmax = None
                    if is_ptime and color_percentile_clip is not None:
                        lo, hi = color_percentile_clip
                        vmin, vmax = np.nanpercentile(vals_float, [float(lo), float(hi)])
                    sca = ax.scatter(
                        Y[:, 0], Y[:, 1],
                        s=point_size,
                        c=vals_float,
                        cmap=cmap,
                        vmin=vmin,
                        vmax=vmax,
                        alpha=point_alpha,
                        edgecolors="none",
                    )
                    cb = plt.colorbar(sca, ax=ax, fraction=0.046, pad=0.04)
                    cb.set_label(colorbar_label if (is_ptime and colorbar_label is not None) else str(color_key))
                except Exception:
                    cats = np.asarray(vals).astype(str)
                    uniq = np.unique(cats)
                    cm = plt.get_cmap("tab20")
                    for i, u in enumerate(uniq):
                        m = cats == u
                        ax.scatter(
                            Y[m, 0], Y[m, 1],
                            s=point_size,
                            color=cm(i % 20),
                            alpha=point_alpha,
                            edgecolors="none",
                            label=u,
                        )
                    if legend_loc is not None:
                        ax.legend(loc=legend_loc, fontsize=8, frameon=False)
            ax.set_title(title_text)
            ax.set_xlabel(f"{embedding_key}1")
            ax.set_ylabel(f"{embedding_key}2")
            if not frameon:
                ax.set_axis_off()
            return ax

        def _scanpy_embedding(ax, color_key: Optional[str], *, title_text: str, is_ptime: bool):
            # Use scanpy when available to mimic spaTrack notebooks; otherwise fall back.
            if color_percentile_clip is not None and is_ptime:
                return _manual_embedding(ax, color_key, cmap=ptime_cmap, title_text=title_text, is_ptime=True)
            try:
                import scanpy as sc
            except Exception:
                return _manual_embedding(ax, color_key, cmap=ptime_cmap if is_ptime else "tab20", title_text=title_text, is_ptime=is_ptime)

            kwargs = dict(show=False, ax=ax, title=title_text, frameon=frameon, size=point_size, alpha=point_alpha)
            if color_key is not None:
                kwargs["color"] = color_key
            if is_ptime:
                kwargs["color_map"] = ptime_cmap
            else:
                kwargs["legend_loc"] = legend_loc
                if palette is not None:
                    kwargs["palette"] = palette

            for basis in _basis_candidates():
                try:
                    return sc.pl.embedding(self.adata, basis=basis, **kwargs)
                except Exception:
                    pass
            return _manual_embedding(ax, color_key, cmap=ptime_cmap if is_ptime else "tab20", title_text=title_text, is_ptime=is_ptime)

        has_ptime_panel = ptime_key is not None and ptime_key in self.adata.obs.columns
        if has_ptime_panel:
            fig, axs = plt.subplots(ncols=2, nrows=1, figsize=figsize)
            _scanpy_embedding(axs[0], ptime_key, title_text=str(ptime_key), is_ptime=True)
            ax_stream = axs[1]
            _scanpy_embedding(ax_stream, color, title_text=title, is_ptime=False)
            axes = axs
        else:
            fig, ax_stream = plt.subplots(figsize=(figsize[0] / 2.0, figsize[1]))
            _scanpy_embedding(ax_stream, color, title_text=title, is_ptime=False)
            axes = ax_stream

        ax_stream.streamplot(
            E_grid[0], E_grid[1], V_grid[0], V_grid[1],
            color=stream_color,
            linewidth=linewidth,
            density=stream_density_use,
            arrowsize=arrowsize,
        )
        if not frameon:
            ax_stream.set_axis_off()

        plt.tight_layout()
        if save is not None:
            fig.savefig(save, dpi=300, bbox_inches="tight")
        plt.show() if show else plt.close(fig)

        if return_details:
            return {"figure": fig, "axes": axes, "E_grid": E_grid, "V_grid": V_grid}
        return axes

    def build_and_plot_streamlines(
        self,
        data_key: Optional[str] = None,
        embedding_key: str = "X_UMAP",
        ptime_key: Optional[str] = "ptime",
        color: Optional[str] = "cluster",
        n_neighbors: int = 15,
        vector_batch_size: int = 256,
        n_pcs: Optional[int] = None,
        random_state: int = 0,
        neighbor_method: str = "umap",
        neighbor_metric: str = "euclidean",
        split_negative: bool = True,
        velocity_key: str = "velocity",
        drift_key: str = "X_drift",
        retain_scale: bool = False,
        self_transitions: bool = True,
        use_negative_cosines: bool = True,
        transition_scale: float = 10.0,
        force_dense: bool = False,
        disable_dense: bool = True,
        grid_density: float = 1.0,
        smooth: float = 0.5,
        smooth_neighbors: Optional[int] = None,
        min_mass: float = 1.0,
        autoscale: bool = True,
        stream_adjust: bool = True,
        cutoff_percentile: float = 0.05,
        grid_key: Optional[str] = None,
        e_grid_key: str = "E_grid",
        v_grid_key: str = "V_grid",
        figsize: Tuple[float, float] = (10.0, 4.0),
        ptime_cmap: str = "Reds",
        point_size: float = 120.0,
        point_alpha: float = 0.4,
        legend_loc: Optional[str] = None,
        palette: Optional[Union[str, Sequence[str]]] = None,
        stream_color: str = "black",
        linewidth: float = 1.5,
        stream_density: float = 1.8,
        density: Optional[float] = None,
        arrowsize: float = 1.2,
        title: str = "streamplot",
        frameon: bool = False,
        save: Optional[str] = None,
        show: bool = True,
        scdiffeq_src_root: Optional[str] = None,
        # Backward-compatible aliases.
        point_color: str = "dodgerblue",
        point_color_key: Optional[str] = None,
        point_cmap: Optional[str] = None,
        colorbar_label: Optional[str] = None,
        color_percentile_clip: Optional[Tuple[float, float]] = None,
        add_margin: float = 0.1,
        use_original_plotting: bool = False,
    ) -> Dict[str, Any]:
        out = self.build_streamlines(
            data_key=data_key,
            embedding_key=embedding_key,
            n_neighbors=n_neighbors,
            vector_batch_size=vector_batch_size,
            n_pcs=n_pcs,
            random_state=random_state,
            neighbor_method=neighbor_method,
            neighbor_metric=neighbor_metric,
            split_negative=split_negative,
            velocity_key=velocity_key,
            drift_key=drift_key,
            retain_scale=retain_scale,
            self_transitions=self_transitions,
            use_negative_cosines=use_negative_cosines,
            transition_scale=transition_scale,
            force_dense=force_dense,
            disable_dense=disable_dense,
            grid_density=grid_density,
            smooth=smooth,
            smooth_neighbors=smooth_neighbors,
            min_mass=min_mass,
            autoscale=autoscale,
            stream_adjust=stream_adjust,
            cutoff_percentile=cutoff_percentile,
            grid_key=grid_key,
            e_grid_key=e_grid_key,
            v_grid_key=v_grid_key,
            scdiffeq_src_root=scdiffeq_src_root,
        )
        plot_out = self.plot_streamlines(
            embedding_key=embedding_key,
            grid_key=out["grid_key"],
            e_grid_key=e_grid_key,
            v_grid_key=v_grid_key,
            ptime_key=ptime_key,
            color=color,
            figsize=figsize,
            ptime_cmap=ptime_cmap,
            point_size=point_size,
            point_alpha=point_alpha,
            legend_loc=legend_loc,
            palette=palette,
            stream_color=stream_color,
            linewidth=linewidth,
            stream_density=stream_density,
            density=density,
            arrowsize=arrowsize,
            title=title,
            frameon=frameon,
            save=save,
            show=show,
            point_color=point_color,
            point_color_key=point_color_key,
            point_cmap=point_cmap,
            colorbar_label=colorbar_label,
            color_percentile_clip=color_percentile_clip,
            add_margin=add_margin,
            scdiffeq_src_root=scdiffeq_src_root,
            use_original_plotting=use_original_plotting,
            return_details=True,
        )
        out.update({"plot": plot_out})
        return out



def _resolve_vector_field_file(path: Union[str, os.PathLike]) -> Path:
    """Resolve a Koopman/symbolic vector-field file.

    Accepts either an exact filename or a stem such as ``koopman_out`` and then
    tries ``.json`` and ``.txt``.  This keeps notebook calls short while still
    making the actual file resolution explicit.
    """
    p = Path(path)
    candidates = [p]
    if p.suffix == "":
        candidates += [p.with_suffix(".json"), p.with_suffix(".txt")]
    else:
        candidates += [p.with_suffix(".json"), p.with_suffix(".txt")]
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Could not find vector-field file. Tried: {tried}")


class SymbolicVectorField(nn.Module):
    """Vector field loaded from a JSON/TXT symbolic export.

    Expected preferred format:
        {
          "terms": ["1", "x1", "x2", ...],
          "coefficients": [[...], ...]
        }

    The coefficient matrix is interpreted as [n_terms, n_outputs], so
    f(x) = Phi(x) @ coefficients.  If an [n_outputs, n_terms] matrix is found,
    it is transposed automatically.
    """

    def __init__(self, vector_field_path: Union[str, os.PathLike], data_dim: Optional[int] = None):
        super().__init__()
        import json
        import re

        resolved = _resolve_vector_field_file(vector_field_path)
        self.vector_field_path = str(resolved)
        with open(resolved, "r", encoding="utf-8") as f:
            payload = json.load(f)

        self.payload_keys = sorted(payload.keys())
        self.equations = list(payload.get("equations", []))
        self.dt = payload.get("dt", None)

        if "terms" not in payload or "coefficients" not in payload:
            raise ValueError(
                "This loader expects the exported JSON/TXT to contain both "
                "'terms' and 'coefficients'. The current file keys are: "
                f"{self.payload_keys}"
            )

        terms = [str(t).strip() for t in payload["terms"]]
        coeff = np.asarray(payload["coefficients"], dtype=np.float32)
        if coeff.ndim != 2:
            raise ValueError(f"coefficients must be 2D, got shape {coeff.shape}")

        n_terms = len(terms)
        if coeff.shape[0] == n_terms:
            coeff_terms_by_output = coeff
        elif coeff.shape[1] == n_terms:
            coeff_terms_by_output = coeff.T
        else:
            raise ValueError(
                "Cannot align terms and coefficients: "
                f"len(terms)={n_terms}, coefficients.shape={coeff.shape}"
            )

        out_dim = int(coeff_terms_by_output.shape[1])
        if data_dim is not None and out_dim != int(data_dim):
            raise ValueError(
                f"Vector-field output dim={out_dim}, but adata/use_key dim={int(data_dim)}. "
                "Check that the Koopman export and X_pca dimension match."
            )
        self.data_dim = out_dim if data_dim is None else int(data_dim)
        self.terms = terms
        self.term_specs = [self._compile_term(t) for t in self.terms]
        self.register_buffer("coefficients", torch.as_tensor(coeff_terms_by_output, dtype=torch.float32))

    @staticmethod
    def _compile_term(term: str):
        import re
        s = str(term).strip().replace(" ", "")

        if s in {"1", "1.0", "+1"}:
            return ("const", 1.0)

        m = re.fullmatch(r"x(\d+)", s)
        if m:
            return ("var", int(m.group(1)) - 1)

        m = re.fullmatch(r"x(\d+)(?:\^|\*\*)(\d+)", s)
        if m:
            return ("pow", int(m.group(1)) - 1, int(m.group(2)))

        m = re.fullmatch(r"x(\d+)\*x(\d+)", s)
        if m:
            return ("mul", int(m.group(1)) - 1, int(m.group(2)) - 1)

        m = re.fullmatch(
            r"(sin|cos|tanh|exp|abs|logabs|sqrtabs|square|cube)\((.*)\)",
            s,
        )
        if m:
            return ("func_expr", m.group(1), m.group(2))

        raise ValueError(
            f"Unsupported term format: {term!r}. "
            "Supported examples include composite expressions such as abs(x1+1), sin(x1+x2)."
        )

    def _eval_expr(self, expr: str, x2: torch.Tensor) -> torch.Tensor:
        expr = str(expr).replace(" ", "")
        local = {f"x{i+1}": x2[:, i] for i in range(self.data_dim)}
        try:
            return eval(expr, {"__builtins__": {}}, local)
        except Exception as e:
            raise ValueError(f"Cannot evaluate symbolic expression {expr}: {e}")

    def _eval_spec(self, x2: torch.Tensor, spec) -> torch.Tensor:
        kind = spec[0]
        if kind == "const":
            return torch.ones(x2.shape[0], device=x2.device, dtype=x2.dtype) * float(spec[1])
        if kind == "var":
            j = int(spec[1])
            return x2[:, j]
        if kind == "pow":
            j, p = int(spec[1]), int(spec[2])
            return x2[:, j].pow(p)
        if kind == "mul":
            j, k = int(spec[1]), int(spec[2])
            return x2[:, j] * x2[:, k]
        if kind == "func_expr":
            name = spec[1]
            v = self._eval_expr(spec[2], x2)
            if name == "sin":
                return torch.sin(v)
            if name == "cos":
                return torch.cos(v)
            if name == "tanh":
                return torch.tanh(v)
            if name == "exp":
                return torch.exp(torch.clamp(v, min=-50.0, max=50.0))
            if name == "abs":
                return torch.abs(v)
            if name == "logabs":
                return torch.log(torch.abs(v) + 1e-12)
            if name == "sqrtabs":
                return torch.sqrt(torch.abs(v) + 1e-12)
            if name == "square":
                return v.square()
            if name == "cube":
                return v.pow(3)
        raise RuntimeError(f"Unknown compiled term spec: {spec}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_shape = x.shape
        if x.shape[-1] != self.data_dim:
            raise ValueError(f"Expected x last dim={self.data_dim}, got {x.shape[-1]}")
        x2 = x.reshape(-1, x.shape[-1])
        phi = torch.stack([self._eval_spec(x2, spec) for spec in self.term_specs], dim=-1)
        coeff = self.coefficients.to(device=x2.device, dtype=x2.dtype)
        y2 = phi @ coeff
        return y2.reshape(*original_shape[:-1], self.data_dim)


class SymbolicVectorFieldODE(SimpleNeuralODEOT):
    """Drop-in plotting model whose velocity is a loaded symbolic vector field.

    The public plotting methods are inherited unchanged from SimpleNeuralODEOT:
        build_streamlines(...)
        plot_streamlines(...)
        build_and_plot_streamlines(...)

    Therefore your existing call to build_and_plot_streamlines does not need to
    change. Only model construction changes by adding vector_field_path.
    """

    def __init__(
        self,
        adata: "ad.AnnData",
        vector_field_path: Union[str, os.PathLike],
        time_key: str,
        use_key: str = "X_pca",
        weight_key: str = "W",
        ode_solver: str = "rk4",
        ode_steps: int = 1,
    ):
        # Do not call SimpleNeuralODEOT.__init__: it would create an unused MLP
        # and a Sinkhorn loss. For plotting, only drift_x/export_X_flow are used.
        pl.LightningModule.__init__(self)
        if adata is None:
            raise ValueError("adata must be provided")
        self.adata = adata
        self.time_key = time_key
        self.use_key = use_key
        self.weight_key = weight_key
        self.data_dim = int(adata.X.shape[1] if use_key == "X" else adata.obsm[use_key].shape[1])
        self.ode_solver = str(ode_solver).lower()
        self.ode_steps = max(1, int(ode_steps))
        self.lr = 0.0
        self.weight_decay = 0.0
        self.vector_field = SymbolicVectorField(vector_field_path, data_dim=self.data_dim)
        self.vector_field_path = self.vector_field.vector_field_path
        # Do not call Lightning save_hyperparameters here.
        # In IPython/Jupyter, some Lightning versions recursively inspect
        # notebook frames and can fail with KeyError such as `ipython_dir`.
        # This symbolic model is used for plotting/exporting a fixed vector field,
        # not for checkpointed training, so plain metadata is sufficient.
        self.symbolic_hparams = {
            "vector_field_path": self.vector_field_path,
            "time_key": self.time_key,
            "use_key": self.use_key,
            "weight_key": self.weight_key,
            "ode_solver": self.ode_solver,
            "ode_steps": self.ode_steps,
            "data_dim": self.data_dim,
        }

    def export_X_flow(self, X: Union[np.ndarray, torch.Tensor], batch_size: int = 8192) -> np.ndarray:
        X_np = X.detach().cpu().numpy() if isinstance(X, torch.Tensor) else np.asarray(X, dtype=np.float32)
        if X_np.ndim != 2 or int(X_np.shape[1]) != self.data_dim:
            raise ValueError(f"X must have shape [N,{self.data_dim}]")
        device = self.vector_field.coefficients.device
        was_training = self.training
        self.eval()
        outs = []
        with torch.no_grad():
            for start in range(0, X_np.shape[0], max(1, int(batch_size))):
                xb = torch.as_tensor(X_np[start:start + batch_size], device=device, dtype=torch.float32)
                outs.append(self.flow_drift_x(xb).detach().cpu())
        if was_training:
            self.train()
        return torch.cat(outs, dim=0).numpy()

    def configure_optimizers(self):
        raise RuntimeError("SymbolicVectorFieldODE is a fixed vector-field model for plotting, not a trainable NODE.")


SymbolicPipeline = SymbolicVectorFieldODE


PipelineNew = SimpleNeuralODEOT


def build_datamodule(
    adata: "ad.AnnData",
    time_key: str,
    use_key: str,
    weight_key: str,
    batch_size: int,
    num_workers: int,
    train_key: str = "train",
    val_key: str = "val",
    seed: int = 0,
    split_ratio: float = 0.8,
):
    return TimeSlicedDataModule(
        adata=adata,
        time_key=time_key,
        use_key=use_key,
        weight_key=weight_key,
        train_key=train_key,
        val_key=val_key,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
        split_ratio=split_ratio,
    )


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--h5ad", type=str, default="hspc_30.h5ad")
    p.add_argument("--time_key", type=str, default="time")
    p.add_argument("--use_key", type=str, default="X_pca")
    p.add_argument("--weight_key", type=str, default="W")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--hidden", type=str, default="128,128")
    p.add_argument("--activation", type=str, default="tanh")
    p.add_argument("--ode_solver", type=str, default="rk4", choices=["euler", "rk4"])
    p.add_argument("--ode_steps", type=int, default=4)
    p.add_argument("--ot_blur", type=float, default=0.001)
    p.add_argument("--ot_scaling", type=float, default=0.7)
    p.add_argument("--ot_p", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--max_epochs", type=int, default=1000)
    p.add_argument("--limit_train_batches", type=int, default=100)
    p.add_argument("--limit_val_batches", type=int, default=20)
    p.add_argument("--accelerator", type=str, default="gpu", choices=["gpu", "cpu", "auto"])
    p.add_argument("--devices", type=int, default=1)
    p.add_argument("--precision", type=str, default="32-true", choices=["32-true", "16-mixed", "bf16-mixed", "64-true"])
    p.add_argument("--matmul_precision", type=str, default="high", choices=["highest", "high", "medium"])
    p.add_argument("--save_dir", type=str, default="ckpts_neural_ode")
    args = p.parse_args()

    torch.set_float32_matmul_precision(args.matmul_precision)
    if args.accelerator == "gpu" and not torch.cuda.is_available():
        raise RuntimeError(
            "accelerator='gpu' was requested, but CUDA is not available. "
            "Check your PyTorch CUDA installation or run with --accelerator cpu."
        )
    if torch.cuda.is_available() and args.accelerator in {"gpu", "auto"}:
        print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")

    if ad is None:
        raise ImportError("anndata is required")
    adata = ad.read_h5ad(args.h5ad)
    hidden = tuple(int(s.strip()) for s in args.hidden.split(",") if s.strip())

    dm = build_datamodule(
        adata=adata,
        time_key=args.time_key,
        use_key=args.use_key,
        weight_key=args.weight_key,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    model = SimpleNeuralODEOT(
        adata=adata,
        time_key=args.time_key,
        use_key=args.use_key,
        weight_key=args.weight_key,
        hidden=hidden,
        activation=args.activation,
        ode_solver=args.ode_solver,
        ode_steps=args.ode_steps,
        ot_blur=args.ot_blur,
        ot_scaling=args.ot_scaling,
        ot_p=args.ot_p,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_cb = ModelCheckpoint(
        dirpath=args.save_dir,
        filename="node2",
        monitor="val/loss",
        mode="min",
        save_top_k=1,
        save_last=False,
        auto_insert_metric_name=False,
    )
    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator=args.accelerator,
        devices=args.devices,
        precision=args.precision,
        benchmark=(torch.cuda.is_available() and args.accelerator in {"gpu", "auto"}),
        num_sanity_val_steps=0,
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=args.limit_val_batches,
        gradient_clip_val=1.0,
        gradient_clip_algorithm="norm",
        callbacks=[ckpt_cb],
        log_every_n_steps=10,
    )
    trainer.fit(model, datamodule=dm)


if __name__ == "__main__":
    main()
