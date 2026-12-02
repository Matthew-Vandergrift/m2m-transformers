"""M2M models for the letters dataset: M2M-TFM (LettersSimpleAttentionFlow) and
M2M-static maps (LettersSimpleAttentionMap)."""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pytorch_lightning as pl
import matplotlib.pyplot as plt
import ot as pot
import wandb

from torchdyn.core import NeuralODE
from util.distribution_distances import compute_distribution_distances
from src.models.components.mlp import torch_wrapper, torch_wrapper_x_pred
from geomloss import SamplesLoss

from pathlib import Path

script_directory = Path(__file__).absolute().parent
sccfm_directory = script_directory.parent.parent

from src.models.components.transformer import (
    SimpleAttentionMap,
    ConditionalAttentionFlow
)

# silence np.corrcoef warnings from r2_pwf_corr, which is not used for letters
import warnings
warnings.filterwarnings("ignore", message="Degrees of freedom <= 0 for slice")
warnings.filterwarnings("ignore", message="divide by zero encountered in divide")
warnings.filterwarnings("ignore", message="invalid value encountered in multiply")


class LettersSimpleAttentionFlow(pl.LightningModule):
    def __init__(
        self,
        train_eval_batches,
        coupling_setting,
        lr=1e-4,
        dim=2,
        num_hidden=512,
        num_layers=3,
        num_heads=1,
        num_ffn_layers=3,
        num_ffn_hidden=512,
        dropout=0.0,
        activation=nn.GELU,
        time_varying=False,
        time_embedding_dim=128,
        base="source",
        x_pred=False,
        eval_in_2d=True,
        integrate_time_steps=500,
        name="letters_m2m_tfm",
    ) -> None:
        super().__init__()
        
        self.automatic_optimization = True
        
        self.save_hyperparameters(ignore="train_eval_batches")

        self.model = ConditionalAttentionFlow(
            D=2,
            num_hidden=num_hidden,
            num_layers=num_layers,
            num_heads=num_heads,
            num_ffn_layers=num_ffn_layers,
            num_conditions=None,
            activation=nn.GELU,
            dropout=dropout,
        ).cuda()
        
        self.lr = lr
        self.dim = dim 
        self.num_hidden = num_hidden
        self.integrate_time_steps = integrate_time_steps
        self.time_varying = time_varying
        
        self.coupling_setting = coupling_setting
        if self.coupling_setting == 'mini-batch-ot':
            self.ot_sample = True
        else:
            self.ot_sample = False
            
        assert base in [
            "source",
            "gaussian",
        ], "Invalid base. Must be either 'source' or 'gaussian'"
        self.base = base
        self.x_pred = x_pred
        self.eval_in_2d = eval_in_2d
        self.name = name
        
        if train_eval_batches is not None:
            self.train_eval_batches = train_eval_batches
            self.use_pre_train_eval_batches = True
        else:
            self.num_train_evals = 10
            self.train_evals_count = 0
            self.train_eval_batches = []
            self.use_pre_train_eval_batches = False
        
        self.predict_count = 0

    def configure_optimizers(self):
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        return optimizer

    def forward(self, t, x):
        if self.time_varying:
            return self.model(t.squeeze(-1), x)
        else:
            return self.model(None, x) 

    def sample_logit_normal(self, batch_size, mu=-0.4, sigma=1):
        z = torch.randn(batch_size, device=self.device) * sigma + mu    
        return torch.sigmoid(z)

    def _maybe_project_eval_space(self, samples):
        return samples

    def _to_plot_space(self, samples):
        if samples.shape[-1] > 2:
            return samples[..., :2]
        return samples

    def compute_loss(self, source_samples, target_samples):
        # Use logit-normal time sampling for x-pred; keep uniform sampling otherwise.
        if self.x_pred:
            t = self.sample_logit_normal(
                source_samples.shape[0],
                mu=0.0,
                sigma=1.0,
            )[:, None, None].expand(-1, source_samples.shape[1], 1)
        else:
            t = torch.rand(source_samples.shape[0], device=self.device)
            t = t[:, None, None].expand(-1, source_samples.shape[1], 1)

        if self.base == "source":
            x = (1.0 - t) * source_samples + t * target_samples
            u = target_samples - source_samples
            model_out = self.forward(t, x)

            if self.x_pred:
                v = (model_out - x) / (1.0 - t + 1e-8)
            else:
                v = model_out

            loss = v.norm(dim=-1) ** 2 - 2.0 * (v * u).sum(dim=-1)
        elif self.base == "gaussian":
            z = torch.randn_like(target_samples)
            x = (1.0 - t) * z + t * target_samples
            u = target_samples - z
            b = self.forward(t, x)
            loss = ((b - u) ** 2).sum(dim=-1)
        else:
            raise ValueError(f"unknown base: {self.base}")

        loss = loss.mean()
        return loss
    
    def sample_ot(self, x0, x1):
        # Resample x0, x1 according to transport matrix
        batch_size = x0.shape[0]
        a, b = pot.unif(x0.size()[0]), pot.unif(x1.size()[0])
        M = torch.cdist(x0, x1) ** 2
        pi = pot.emd(a, b, M.detach().cpu().numpy())
        p = pi.flatten()
        p = p / p.sum()
        choices = np.random.choice(pi.shape[0] * pi.shape[1], p=p, size=batch_size)
        i, j = np.divmod(choices, pi.shape[1])
        x0 = x0[i]
        x1 = x1[j]
        return x0, x1

    def training_step(self, batch, batch_idx):
        _, x0, x1 = batch

        if self.ot_sample:
            for i in range(x0.shape[0]):
                x0[i], x1[i] = self.sample_ot(x0[i], x1[i])

        assert (
            len(x0.shape) == 3
        ), "This was a temporary fix for the dataloader -- TODO: Make the code more gener."
        loss = self.compute_loss(
            x0.float(),
            x1.float(),
        )
        self.log("train/loss", loss, on_step=False, on_epoch=True)
        if self.use_pre_train_eval_batches is False:
            if (
                (self.current_epoch % (self.trainer.check_val_every_n_epoch - 1)) == 0
                and self.train_evals_count < self.num_train_evals
            ):
                self.train_eval_batches.append(batch)
                self.train_evals_count += 1
        return loss
    
    def training_epoch_end(self, outputs):
        if self.current_epoch == self.trainer.max_epochs - 1:
            trajs, preds, trues = [], [], []
            for batch in self.train_eval_batches:
                traj, pred, true = self.eval_batch(batch)
                trajs.append(traj[0])
                preds.append(pred[0])
                trues.append(true[0])

            eval_metrics = []
            for i in range(len(trues)):
                pred_samples, target_samples = preds[i], trues[i]
                names, dd = compute_distribution_distances(
                    pred_samples.squeeze(0).unsqueeze(1).to(target_samples),
                    target_samples.squeeze(0).unsqueeze(1),
                )
                eval_metrics.append({**dict(zip(names, dd))})
            eval_metrics = {
                k: np.mean([m[k] for m in eval_metrics]) for k in eval_metrics[0]
            }
            for key, value in eval_metrics.items():
                self.log(f"train/{key}", value, on_step=False, on_epoch=True)
            self.plot(
                trajs,
                self.train_eval_batches,
                num_row=6,
                num_step=3,
                tag="simple_attention_flow_train_samples_6_plots",
            )
            self.plot(
                trajs,
                self.train_eval_batches,
                num_row=2,
                num_step=3,
                tag="simple_attention_flow_train_samples_2_plots",
            )
            
            if self.use_pre_train_eval_batches is False:
                self.train_eval_batches = []
                self.train_evals_count = 0
                
        ckpt_name = (
            "last.ckpt"
            if self.current_epoch == self.trainer.max_epochs - 1
            else "ckpt.ckpt"
        )
        ckpt_path = os.path.join(self.trainer.log_dir, "checkpoints", ckpt_name)
        self.trainer.save_checkpoint(ckpt_path)

    def predict_step(self, batch, batch_idx):
        # returns predictions for testing_pipeline plots
        if self.predict_count < 53:
            idx, x0, _ = batch
            trajs, pred, true = self.eval_batch(batch)
            x0 = self._maybe_project_eval_space(x0)
            self.predict_count += 1
            return idx, trajs, x0, pred, true
        else:
            pass

    def validation_step(self, batch, batch_idx):
        trajs, pred, true = self.eval_batch(batch)
        eval_metrics_ood = self.compute_eval_metrics(pred, true, aggregate=False)
        eval_metrics_mean_ood = {
            k: np.mean([m[k] for m in eval_metrics_ood]) for k in eval_metrics_ood[0]
        }
        for key, value in eval_metrics_mean_ood.items():
            self.log(f"val/{key}", value, on_step=False, on_epoch=True)
        self.plot(trajs, batch, num_row=6, num_step=3, tag="simple_attention_flow_val_samples_6_plots")
        self.plot(trajs, batch, num_row=2, num_step=3, tag="simple_attention_flow_val_samples_2_plots")

    def test_step(self, batch, batch_idx):
        trajs, pred, true = self.eval_batch(batch)
        eval_metrics_ood = self.compute_eval_metrics(pred, true, aggregate=False)
        eval_metrics_mean_ood = {
            k: np.mean([m[k] for m in eval_metrics_ood]) for k in eval_metrics_ood[0]
        }
        for key, value in eval_metrics_mean_ood.items():
            self.log(f"test/{key}", value, on_step=False, on_epoch=True)
        self.plot(trajs, batch, num_row=6, num_step=3, tag="simple_attention_flow_test_samples_6_plots")
        self.plot(trajs, batch, num_row=2, num_step=3, tag="simple_attention_flow_test_samples_2_plots")

    def compute_eval_metrics(self, pred_samples, target_samples, aggregate=True):
        metrics = []
        for i in range(target_samples.shape[0]):
            names, dd = compute_distribution_distances(
                pred_samples[i].unsqueeze(1).to(target_samples),
                target_samples[i].unsqueeze(1),
            )
            metrics.append({**dict(zip(names, dd))})
        if aggregate:
            metrics = {k: np.mean([m[k] for m in metrics]) for k in metrics[0]}
        return metrics

    def eval_batch(self, batch):
        _, x0, x1 = batch

        if self.x_pred:
            wrapped_model = torch_wrapper_x_pred(self.model)
        else:
            wrapped_model = torch_wrapper(self.model)

        node = NeuralODE(
            wrapped_model,
            solver='euler',
            sensitivity="adjoint",
            atol=1e-4,
            rtol=1e-4,
        )

        time_span = torch.linspace(0, 1, self.integrate_time_steps)

        with torch.no_grad():
            if len(x0.shape) > 3:
                x0 = x0.squeeze()
                x1 = x1.squeeze()

            trajs, pred = [], []
            for i in range(x0.shape[0]):
                x0_i = x0[i]
                
                if self.base == "gaussian":
                    x0_i = torch.randn_like(x0_i)
                    
                traj = node.trajectory(x0_i.unsqueeze(0), t_span=time_span)
                trajs.append(traj[:, 0, :, :])
                pred.append(traj[-1, 0, :, :])

            trajs = torch.stack(trajs, dim=0)
            pred = torch.stack(pred, dim=0)
            true = x1

            trajs = self._maybe_project_eval_space(trajs)
            pred = self._maybe_project_eval_space(pred)
            true = self._maybe_project_eval_space(true)
        return trajs, pred, true

    def plot(
        self, trajs, samples, num_row=6, num_step=5, tag="simple_attention_flow_samples",
    ):  
        if not isinstance(trajs, list):
            trajs = self._to_plot_space(trajs).cpu().detach().numpy()
            _, source, target = samples
            source = self._to_plot_space(source)
            target = self._to_plot_space(target)
        else:
            trajs_tmp = []
            for traj in trajs:
                trajs_tmp.append(self._to_plot_space(traj).cpu().detach().numpy())
            trajs = trajs_tmp

        if self.base == "source":
            num_col = 1 + num_step
        elif self.base == "gaussian":
            num_col = 1 + num_step
        else:
            raise ValueError(f"unknown base: {self.base}")

        fig, axs = plt.subplots(
            num_row,
            num_col,
            figsize=(num_col, num_row),
            gridspec_kw={"wspace": 0.0, "hspace": 0.0},
        )
        axs = axs.reshape(num_row, num_col)

        for i in range(num_row):
            ax = axs[i, 0]

            n = 700
            rng = np.random.default_rng(42)

            if not isinstance(trajs, list):
                idcs = rng.choice(
                    np.arange(source[i].shape[0]),
                    size=min(n, source[i].shape[0]),
                    replace=False,
                )
                source_samples = source[i].cpu().numpy()
                target_samples = target[i].cpu().numpy()
                source_samples = source_samples[idcs]
                target_samples = target_samples[idcs]
            else:
                source_samples = self._to_plot_space(samples[i][1]).cpu().numpy()
                target_samples = self._to_plot_space(samples[i][2]).cpu().numpy()
                idcs = rng.choice(np.arange(source_samples.shape[1]), size=min(n, source_samples.shape[1]), replace=False)
                source_samples = source_samples[0, idcs]
                target_samples = target_samples[0, idcs]

            ax.scatter(*source_samples.T, s=1, c="#3283FB",rasterized=True)
            ax.set_facecolor((206 / 256, 206 / 256, 229 / 256))

            ax = axs[i, -1]
            ax.scatter(*target_samples.T, s=1, c="#3283FB", rasterized=True)
            ax.set_facecolor((206 / 256, 206 / 256, 229 / 256))

            traj = trajs[i]

            t_step = int(traj.shape[0] / (num_step - 1))
            start_j = 1
            ts = np.arange(t_step, t_step * num_step, t_step)
            for j in range(start_j, num_step):
                t = ts[j - 1] - 1
                offset = 0
                ax = axs[i, j + offset]
                ax.scatter(*traj[t, idcs].T, s=1, c="#3283FB", rasterized=True)
                ax.set_facecolor((206 / 256, 206 / 256, 229 / 256))
                if i == 0:
                    time = t / (t_step * (num_step - 1))
                    ax.set_title(f"t={time:.2f}")

        axs[0, 0].set_title("source")
        axs[0, -1].set_title("target")

        for ax in axs.ravel():
            ax.set_xlim(-4, 4)
            ax.set_ylim(-4, 4)
            ax.set_xticks([])
            ax.set_yticks([])

        fig.tight_layout()
        fname = f"{sccfm_directory}/figs/{tag}.pdf"
        fig.savefig(
            fname, bbox_inches="tight", pad_inches=0.0, transparent=True, dpi=300
        )
        wandb.log({f"imgs/{tag}": wandb.Image(fig)})
        plt.close(fig)


class LettersSimpleAttentionMap(pl.LightningModule):
    def __init__(
        self,
        train_eval_batches,
        coupling_setting,
        lr=1e-4,
        dim=2,
        num_hidden=512,
        num_layers=3,
        num_heads=3,
        loss="energy",
        blur=0.05,
        path_aug=False,
        dropout=0.0,
        base="source",
        eval_in_2d=True,
        name="letters_m2m_static",
    ) -> None:
        super().__init__()
        
        self.automatic_optimization = True
        
        self.save_hyperparameters(ignore="train_eval_batches")

        self.model = SimpleAttentionMap(
            D=2,
            hidden_dim=num_hidden,
            num_flow_layers=num_layers,
            num_heads=num_heads,
            activation=nn.GELU,
            dropout=dropout,
        ).cuda()
        
        self.lr = lr
        self.dim = dim
        self.num_hidden = num_hidden
        
        self.coupling_setting = coupling_setting
        if self.coupling_setting == 'mini-batch-ot':
            self.ot_sample = True
        else:
            self.ot_sample = False

        # loss for distribution matching
        if self.hparams.loss == "energy":
            self.distribution_loss = SamplesLoss(loss="energy", backend="tensorized")
        elif self.hparams.loss == "mmd":
            self.distribution_loss = SamplesLoss(loss="gaussian", blur=0.5, backend="tensorized")
        elif self.hparams.loss == "wass-1":
            self.distribution_loss = SamplesLoss(loss="sinkhorn", p=1, blur=self.hparams.blur, backend="tensorized")
        elif self.hparams.loss == "wass-2":
            self.distribution_loss = SamplesLoss(loss="sinkhorn", p=2, blur=self.hparams.blur, backend="tensorized")
        elif self.hparams.loss == "mse": 
            self.distribution_loss = torch.nn.MSELoss()
        else:
            raise ValueError(f"Unknown loss type: {self.hparams.loss}")

        assert base in [
            "source",
            "gaussian",
        ], "Invalid base. Must be either 'source' or 'gaussian'"
        self.base = base
        self.eval_in_2d = eval_in_2d
        self.name = name
        
        if train_eval_batches is not None:
            self.train_eval_batches = train_eval_batches
            self.use_pre_train_eval_batches = True
        else:
            self.num_train_evals = 10
            self.train_evals_count = 0
            self.train_eval_batches = []
            self.use_pre_train_eval_batches = False
        
        self.predict_count = 0

    def _maybe_project_eval_space(self, samples):
        return samples

    def _to_plot_space(self, samples):
        if samples.shape[-1] > 2:
            return samples[..., :2]
        return samples

    def configure_optimizers(self):
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        return optimizer

    def forward(self, t, x):
        return self.model(None, x)

    def compute_loss(self, source_samples, target_samples):
        if self.hparams.path_aug:
            t = torch.rand(source_samples.shape[0], device=self.device)
            t = t[:, None, None].expand(-1, source_samples.shape[1], 1)
        
        if self.base == "source":
            if self.hparams.path_aug:
                z = (1.0 - t) * source_samples + t * target_samples
            else:
                z = source_samples
            b = self.forward(None, z)
            loss = self.distribution_loss(b, target_samples)
        elif self.base == "gaussian":
            e = torch.randn_like(target_samples)
            if self.hparams.path_aug:
                z = (1.0 - t) * e + t * target_samples
            else:
                z = e
            b = self.forward(None, z)
            loss = self.distribution_loss(b, target_samples)
        else:
            raise ValueError(f"unknown base: {self.base}")

        loss = loss.mean()
        return loss
    
    def sample_ot(self, x0, x1):
        # Resample x0, x1 according to transport matrix
        batch_size = x0.shape[0]
        a, b = pot.unif(x0.size()[0]), pot.unif(x1.size()[0])
        M = torch.cdist(x0, x1) ** 2
        pi = pot.emd(a, b, M.detach().cpu().numpy())
        p = pi.flatten()
        p = p / p.sum()
        choices = np.random.choice(pi.shape[0] * pi.shape[1], p=p, size=batch_size)
        i, j = np.divmod(choices, pi.shape[1])
        x0 = x0[i]
        x1 = x1[j]
        return x0, x1

    def training_step(self, batch, batch_idx):
        _, x0, x1 = batch
        
        if self.ot_sample:
            for i in range(x0.shape[0]):
                x0[i], x1[i] = self.sample_ot(x0[i], x1[i])
        
        assert (
            len(x0.shape) == 3
        ), "This was a temporary fix for the dataloader -- TODO: Make the code more gener."
        
        loss = self.compute_loss(
            x0.float(), 
            x1.float(),
        )
        
        self.log("train/dist_loss", loss, on_step=False, on_epoch=True)
        if self.use_pre_train_eval_batches is False:
            if (
                (self.current_epoch % (self.trainer.check_val_every_n_epoch - 1)) == 0
                and self.train_evals_count < self.num_train_evals
            ):
                self.train_eval_batches.append(batch)
                self.train_evals_count += 1
        return loss
    
    def training_epoch_end(self, outputs):
        if self.current_epoch == self.trainer.max_epochs - 1:
            trajs, preds, trues = [], [], []
            for batch in self.train_eval_batches:
                traj, pred, true = self.eval_batch(batch)
                trajs.append(traj[0])
                preds.append(pred[0])
                trues.append(true[0])

            eval_metrics = []
            for i in range(len(trues)):
                pred_samples, target_samples = preds[i], trues[i]
                names, dd = compute_distribution_distances(
                    pred_samples.squeeze(0).unsqueeze(1).to(target_samples),
                    target_samples.squeeze(0).unsqueeze(1),
                )
                eval_metrics.append({**dict(zip(names, dd))})
            eval_metrics = {
                k: np.mean([m[k] for m in eval_metrics]) for k in eval_metrics[0]
            }
            for key, value in eval_metrics.items():
                self.log(f"train/{key}", value, on_step=False, on_epoch=True)
            self.plot(
                trajs,
                self.train_eval_batches,
                num_row=6,
                num_step=2,
                tag="simple_attention_map_train_samples_6_plots",
            )
            self.plot(
                trajs,
                self.train_eval_batches,
                num_row=2,
                num_step=2,
                tag="simple_attention_map_train_samples_2_plots",
            )
            
            if self.use_pre_train_eval_batches is False:
                self.train_eval_batches = []
                self.train_evals_count = 0
                
        ckpt_name = (
            "last.ckpt"
            if self.current_epoch == self.trainer.max_epochs - 1
            else "ckpt.ckpt"
        )
        ckpt_path = os.path.join(self.trainer.log_dir, "checkpoints", ckpt_name)
        self.trainer.save_checkpoint(ckpt_path)

    def predict_step(self, batch, batch_idx):
        # returns predictions for testing_pipeline plots
        if self.predict_count < 53:
            idx, x0, _ = batch
            trajs, pred, true = self.eval_batch(batch)
            x0 = self._maybe_project_eval_space(x0)
            self.predict_count += 1
            return idx, trajs, x0, pred, true
        else:
            pass

    def validation_step(self, batch, batch_idx):
        trajs, pred, true = self.eval_batch(batch)
        eval_metrics_ood = self.compute_eval_metrics(pred, true, aggregate=False)
        eval_metrics_mean_ood = {
            k: np.mean([m[k] for m in eval_metrics_ood]) for k in eval_metrics_ood[0]
        }
        for key, value in eval_metrics_mean_ood.items():
            self.log(f"val/{key}", value, on_step=False, on_epoch=True)
        self.plot(trajs, batch, num_row=6, num_step=2, tag="simple_attention_map_val_samples_6_plots")
        self.plot(trajs, batch, num_row=2, num_step=2, tag="simple_attention_map_val_samples_2_plots")

    def test_step(self, batch, batch_idx):
        trajs, pred, true = self.eval_batch(batch)
        eval_metrics_ood = self.compute_eval_metrics(pred, true, aggregate=False)
        eval_metrics_mean_ood = {
            k: np.mean([m[k] for m in eval_metrics_ood]) for k in eval_metrics_ood[0]
        }
        for key, value in eval_metrics_mean_ood.items():
            self.log(f"test/{key}", value, on_step=False, on_epoch=True)
        self.plot(trajs, batch, num_row=6, num_step=2, tag="simple_attention_map_test_samples_6_plots")
        self.plot(trajs, batch, num_row=2, num_step=2, tag="simple_attention_map_test_samples_2_plots")

    def compute_eval_metrics(self, pred_samples, target_samples, aggregate=True):
        metrics = []
        for i in range(target_samples.shape[0]):
            names, dd = compute_distribution_distances(
                pred_samples[i].unsqueeze(1).to(target_samples),
                target_samples[i].unsqueeze(1),
            )
            metrics.append({**dict(zip(names, dd))})
        if aggregate:
            metrics = {k: np.mean([m[k] for m in metrics]) for k in metrics[0]}
        return metrics

    def eval_batch(self, batch):
        _, x0, x1 = batch

        with torch.no_grad():
            if len(x0.shape) > 3:
                x0 = x0.squeeze()
                x1 = x1.squeeze()

            trajs, pred = [], []
            for i in range(x0.shape[0]):
                x0_i = x0[i]
                
                if self.base == "gaussian":
                    x0_i = torch.randn_like(x0_i)
                    
                x_hat = self.model(None, y=x0_i.unsqueeze(0))
                pred.append(x_hat[0])
                trajs.append(x_hat)  # one-step map, so trajs = pred

            pred = torch.stack(pred, dim=0)
            trajs = torch.stack(trajs, dim=0)
            true = x1

            trajs = self._maybe_project_eval_space(trajs)
            pred = self._maybe_project_eval_space(pred)
            true = self._maybe_project_eval_space(true)

        return trajs, pred, true 

    def plot(
        self, trajs, samples, num_row=6, num_step=2, tag="simple_attention_map_samples",
    ):  
        if not isinstance(trajs, list):
            trajs = self._to_plot_space(trajs).cpu().detach().numpy()
            _, source, target = samples
            source = self._to_plot_space(source)
            target = self._to_plot_space(target)
        else:
            trajs_tmp = []
            for traj in trajs:
                trajs_tmp.append(self._to_plot_space(traj).cpu().detach().numpy())
            trajs = trajs_tmp

        if self.base == "source":
            num_col = 1 + num_step
        elif self.base == "gaussian":
            num_col = 1 + num_step
        else:
            raise ValueError(f"unknown base: {self.base}")

        fig, axs = plt.subplots(
            num_row,
            num_col,
            figsize=(num_col, num_row),
            gridspec_kw={"wspace": 0.0, "hspace": 0.0},
        )
        axs = axs.reshape(num_row, num_col)

        for i in range(num_row):
            ax = axs[i, 0]

            n = 700
            rng = np.random.default_rng(42)

            if not isinstance(trajs, list):
                idcs = rng.choice(
                    np.arange(source[i].shape[0]),
                    size=min(n, source[i].shape[0]),
                    replace=False,
                )
                source_samples = source[i].cpu().numpy()
                target_samples = target[i].cpu().numpy()
                source_samples = source_samples[idcs]
                target_samples = target_samples[idcs]
            else:
                source_samples = self._to_plot_space(samples[i][1]).cpu().numpy()
                target_samples = self._to_plot_space(samples[i][2]).cpu().numpy()
                idcs = rng.choice(np.arange(source_samples.shape[1]), size=min(n, source_samples.shape[1]), replace=False)
                source_samples = source_samples[0, idcs]
                target_samples = target_samples[0, idcs]

            ax.scatter(*source_samples.T, s=1, c="#3283FB",rasterized=True)
            ax.set_facecolor((206 / 256, 206 / 256, 229 / 256))

            ax = axs[i, -1]
            ax.scatter(*target_samples.T, s=1, c="#3283FB", rasterized=True)
            ax.set_facecolor((206 / 256, 206 / 256, 229 / 256))

            traj = trajs[i]

            t_step = int(traj.shape[0] / (num_step - 1))
            start_j = 1
            ts = np.arange(t_step, t_step * num_step, t_step)
            for j in range(start_j, num_step):
                t = ts[j - 1] - 1
                offset = 0
                ax = axs[i, j + offset]
                ax.scatter(*traj[t, idcs].T, s=1, c="#3283FB", rasterized=True)
                ax.set_facecolor((206 / 256, 206 / 256, 229 / 256))
                if i == 0:
                    time = 1.0
                    ax.set_title(f"t={time:.2f}")

        axs[0, 0].set_title("source")
        axs[0, -1].set_title("target")

        for ax in axs.ravel():
            ax.set_xlim(-4, 4)
            ax.set_ylim(-4, 4)
            ax.set_xticks([])
            ax.set_yticks([])

        fig.tight_layout()
        fname = f"{sccfm_directory}/figs/{tag}.pdf"
        fig.savefig(
            fname, bbox_inches="tight", pad_inches=0.0, transparent=True, dpi=300
        )
        wandb.log({f"imgs/{tag}": wandb.Image(fig)})
        plt.close(fig)
