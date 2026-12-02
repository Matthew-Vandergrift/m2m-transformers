"""Models for the organoid drug-screen dataset ("trellis" is our shorthand for it).
M2M-TFM (TrellisDynamicMeasureFlow) and M2M-static maps (TrellisStaticMeasureMap)."""

import numpy as np
import pandas as pd
import ot as pot
import torch
import torch.optim as optim
import torch.nn as nn
import pytorch_lightning as pl
import pickle
from collections import defaultdict
from omegaconf import OmegaConf

from torchdyn.core import NeuralODE
from torch_ema import ExponentialMovingAverage
from util.distribution_distances import compute_distribution_distances
from src.models.components.mlp import (
    torch_wrapper_flow_cond_attention,
    torch_wrapper_x_pred,
)
from src.models.components.transformer import (
    ConditionalAttentionFlow,
    ConditionalAttentionMap,
)
from geomloss import SamplesLoss

from pathlib import Path

script_directory = Path(__file__).absolute().parent
sccfm_directory = script_directory.parent.parent

TREAT_NAMES = {
    "S": "SN-38",
    "F": "5-FU",
    "O": "Oxaliplatin",
    "L": "LGK-974",
    "V": "VX-970",
    "VS": "SN-38 + VX-970",
    "C": "Cetux",
    "CS": "SN-38 + Cetux",
    "CF": "5-FU + Cetux",
    "SF": "SN-38 + 5-FU",
    "CSF": "SN-38 + 5-FU + Cetux",
}

class TrellisDynamicMeasureFlow(pl.LightningModule):
    def __init__(
        self,
        train_eval_batches,
        lr=1e-4,
        dim=44,
        num_hidden=512,
        num_layers=5,
        num_heads=8,
        num_ffn_layers=4,
        num_ffn_hidden=512,
        dropout=0.1,
        weight_decay=1e-4,
        eps_interp=1e-3,
        bottleneck_dim=None,
        base="source",
        time_varying=False,
        use_spatial_feat=True,
        ot_sample=False,
        pred_target="v-pred",  # "v-pred" or "x-pred"
        integrate_time_steps=500,
        num_train_replica=839, # default for pdo21
        num_test_replica=88, # default for pdo21
        num_val_replica=0, # default for pdo21
        pca_for_plot=None,
        pca=None,
        pca_space_eval=True,
        run_validation=True, 
        split=None,
        treatments=None,
        paired_samples=None,
        ivp_batch_size=None,
        batch_size=None,
        name="trellis_m2m_tfm",
        seed=0,
    ) -> None:
        super().__init__()

        self.automatic_optimization = True

        # plain list so it can be saved as a hyperparameter
        if treatments is not None:
            treatments = OmegaConf.to_container(treatments, resolve=True)

        num_treat_conditions = len(treatments) if len(treatments) > 1 else None

        self.save_hyperparameters(ignore=["pca", "train_eval_batches", "pca_for_plot"])

        self.model = ConditionalAttentionFlow(
            D=dim,
            num_hidden=num_hidden,
            num_layers=num_layers,
            num_heads=num_heads,
            num_ffn_layers=num_ffn_layers,
            num_conditions=num_treat_conditions,
            activation=nn.SELU,
            dropout=dropout,
        ).cuda()
        
        self.lr = lr
        self.dim = dim
        self.num_hidden = num_hidden
        self.integrate_time_steps = integrate_time_steps
        self.num_train_replica = num_train_replica
        self.num_treat_conditions = num_treat_conditions
        self.pca = pca
        self.pca_space_eval = pca_space_eval
        self.ot_sample = ot_sample
        self.pred_target = pred_target
        self.eps_interp = eps_interp

        self.run_validation = run_validation
        
        self.save_predictions = False
        if self.save_predictions:
            self.data_save_source_target_pred = defaultdict(lambda: 
                {'source': [], 'target': [], 'pred': [], 'treatment': [], 'culture': [], 'embed': []},
                )
        
        assert base in [
            "source",
            "gaussian",
        ], "Invalid base. Must be either 'source' or 'gaussian'"
        self.base = base
        self.name = name
        
        self.rng = np.random.default_rng(seed)
        
        if train_eval_batches is not None:
            self.train_eval_batches = train_eval_batches
            self.use_pre_train_eval_batches = True
        else:
            self.num_train_evals = 100
            self.train_evals_count = 0
            self.train_eval_batches = []
            self.use_pre_train_eval_batches = False
            
        self.pca_for_plot = pca_for_plot
        self.treatments = treatments
        n_plot_idcs = num_test_replica
        interval_plot_idcs = int(n_plot_idcs / 5)
        self.idcs_for_plot = [i for i in range(1, n_plot_idcs, interval_plot_idcs)]
        
        self.train_metrics = []
        self.val_metrics = []
        self.test_metrics = []
        
    def setup(self, stage=None):
        """Initialize EMA here so it exists before on_load_checkpoint is called."""
        self.ema = ExponentialMovingAverage(self.model.parameters(), decay=0.999)

    def configure_optimizers(self):
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        return optimizer
    
    def on_save_checkpoint(self, checkpoint):
        """Save EMA weights in the checkpoint."""
        if hasattr(self, 'ema'):
            checkpoint['ema_state_dict'] = self.ema.state_dict()
            
    def on_load_checkpoint(self, checkpoint):
        """Restore EMA weights from the checkpoint."""
        if 'ema_state_dict' in checkpoint and hasattr(self, 'ema'):
            self.ema.load_state_dict(checkpoint['ema_state_dict'])
    
    def sample_logit_normal(self, batch_size, mu=-0.4, sigma=1):
        z = torch.randn(batch_size, device=self.device) * sigma + mu    
        return torch.sigmoid(z)

    def forward(self, t, x, cond=None):
        if cond is not None:
            return self.model(t.squeeze(-1), x, cond=cond)
        else:
            return self.model(t.squeeze(-1), x)

    def compute_loss(self, source_samples, target_samples, treat_cond):

        # one t per measure
        if self.pred_target == "v-pred":
            t = torch.rand(source_samples.shape[0], device=self.device)
            t = t[:, None, None].expand(-1, source_samples.shape[1], 1)

        elif self.pred_target == "x-pred":
            # logit-normal t
            t = self.sample_logit_normal(
                source_samples.shape[0],
                mu=0.0,
                sigma=1.0,
            )[:, None, None].expand(-1, source_samples.shape[1], 1)

        else:
            raise ValueError(f"Unknown pred_target: {self.pred_target}")

        if self.base == "source":
            x = (1.0 - t) * source_samples + t * target_samples
            if self.num_treat_conditions is not None:
                b = self.forward(t, x, cond=treat_cond)
            else:
                b = self.forward(t, x)
            
            if self.pred_target == "v-pred":
                u = target_samples - source_samples
                v = b
                loss = v.norm(dim=-1) ** 2 - 2.0 * (v * u).sum(dim=-1)  # ||v - u||^2 minus the constant ||u||^2
                loss = loss
            elif self.pred_target == "x-pred":
                u = target_samples - source_samples
                v = (b - x) / (1 - t + 1e-8)  # x1 prediction -> velocity
                scale_loss = (1.0 - t.squeeze(-1)) ** 2
                loss = v.norm(dim=-1) ** 2 - 2.0 * (v * u).sum(dim=-1)
                loss = scale_loss * loss
            else:
                raise ValueError(f"Unknown pred_target: {self.pred_target}")
            
            
        elif self.base == "gaussian":
            z = torch.randn_like(target_samples)
            x = (1.0 - t) * z + t * target_samples
            u = target_samples - z
            if self.num_treat_conditions is not None:
                b = self.forward(t, x, cond=treat_cond,)
            else:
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
        # keep some training batches for train-set evaluation
        if self.use_pre_train_eval_batches is False: 
            if (
                self.current_epoch % (self.trainer.check_val_every_n_epoch - 1)
            ) == 0 and self.train_evals_count < self.num_train_evals:
                self.train_eval_batches.append(batch)
                self.train_evals_count += 1
                        
        _, _, x0, x1, _, _, treat_cond, _ = batch

        if self.ot_sample:
            for i in range(x0.shape[0]):
                x0[i], x1[i] = self.sample_ot(x0[i], x1[i])

        loss = self.compute_loss(
            x0.float(),
            x1.float(),
            treat_cond.float(),
        )

        self.log("train/loss", loss, on_step=False, on_epoch=True)
        return loss
    
    def on_train_batch_end(self, outputs, batch, batch_idx):
        """Update EMA weights after every batch."""
        if hasattr(self, 'ema'):
            self.ema.update()
        
    def training_epoch_end(self, outputs):
        if self.current_epoch == self.trainer.max_epochs - 1:
            for batch in self.train_eval_batches:
                self.eval_batch(batch, prefix="train")
                
            eval_metrics_mean = {
                k: np.mean([m[k] for m in self.train_metrics]) for k in self.train_metrics[0]
            }
            for key, value in eval_metrics_mean.items():
                self.log(f"train/{key}", value, on_step=False, on_epoch=True)
            
            if self.use_pre_train_eval_batches is False:
                self.train_eval_batches = []
                self.train_evals_count = 0
            
            self.train_metrics = []
        
    def predict_step(self, batch, batch_idx):
        # only used at test time when evaluating models on train data
        if self.train_evals_count < self.num_train_evals:
            self.eval_batch(batch, prefix="train")
            self.train_evals_count += 1
        elif self.train_evals_count == self.num_train_evals:
            list_eval_metrics = []
            for culture_key in list(self.train_metrics.keys()):
                if not self.train_metrics[culture_key]:
                    continue
                eval_metrics_mean_ood = {
                    k: np.mean([m[k] for m in self.train_metrics[culture_key]])
                    for k in self.train_metrics[culture_key][0]
                }
                list_eval_metrics.append(eval_metrics_mean_ood)

            avg_eval_metrics = dict(pd.DataFrame(list_eval_metrics).mean())
            self.train_evals_count += 1
            print(avg_eval_metrics)  # predict hooks can't log
        else:
            pass

    def validation_step(self, batch, batch_idx):
        if self.run_validation:
            self.eval_batch(batch, prefix="val")
        else:
            return None

    def validation_epoch_end(self, outputs):
        if self.run_validation:
            
            eval_metrics_mean = {
                k: np.mean([m[k] for m in self.val_metrics]) for k in self.val_metrics[0]
            }
            for key, value in eval_metrics_mean.items():
                self.log(f"val/{key}", value, on_step=False, on_epoch=True, batch_size=1)
            
            self.val_metrics = []
            
        else:
            return None

    def test_step(self, batch, batch_idx):
        self.eval_batch(batch, prefix="test")

    def test_epoch_end(self, outputs):
        eval_metrics_mean = {
            k: np.mean([m[k] for m in self.test_metrics]) for k in self.test_metrics[0]
        }
        for key, value in eval_metrics_mean.items():
            self.log(f"test/{key}", value, on_step=False, on_epoch=True, batch_size=1)
        
        self.test_metrics = []

    def eval_batch(self, batch, prefix):
        idx, culture, x0, x1, x1_full, _, treat_cond, patient = batch

        self.model.eval()
        
        if self.pred_target == "x-pred":
            node_model = torch_wrapper_x_pred(self.model)
        elif self.pred_target == "v-pred":
            node_model = torch_wrapper_flow_cond_attention(self.model)
        else:
            raise ValueError(f"Unknown pred_target: {self.pred_target}")
        
        node = NeuralODE(
            node_model,
            solver='euler', 
        )

        time_span = torch.linspace(0, 1, self.integrate_time_steps + 1, device='cuda')
        
        with torch.no_grad(), self.ema.average_parameters():
            if len(x0.shape) > 3:
                x0 = x0.squeeze(0)
                x1 = x1.squeeze(0)
                x1_full = x1_full.squeeze(0)
                treat_cond = treat_cond.squeeze(0)
            
            for i in range(
                x0.shape[0]
            ):  # loop over replicas in the batch
                x0_i = x0[i].float()
                
                if self.base == "gaussian":
                    x0_i = torch.randn_like(x0_i)
                    
                treat_cond_i = treat_cond[i].float()

                if self.num_treat_conditions is not None:
                    node_model.set_condition(treat_cond_i.unsqueeze(0).cuda())
                    traj = node.trajectory(x0_i.unsqueeze(0).cuda(), t_span=time_span)
                else:
                    traj = node.trajectory(x0_i.unsqueeze(0).cuda(), t_span=time_span)

                pred = traj[-1, 0, :]
                traj = traj[:, 0, :]
                    
                true = x1.float() 

                names, dd = compute_distribution_distances(
                    pred.unsqueeze(1).to(true),
                    true[0].unsqueeze(1),
                )                
                
                if prefix == "train":
                    self.train_metrics.append({**dict(zip(names, dd))})
                elif prefix == "val":
                    self.val_metrics.append({**dict(zip(names, dd))})
                elif prefix == "test":
                    self.test_metrics.append({**dict(zip(names, dd))})
                else:
                    raise ValueError(f"unknown prefix: {prefix}")

                if self.save_predictions:
                    treat_id = torch.argmax(treat_cond).item()
                    treat_name = TREAT_NAMES[self.treatments[treat_id]]
                    if culture[0] == 'PDOF':
                        self.data_save_source_target_pred[patient[0]]['source'].append(x0)
                        self.data_save_source_target_pred[patient[0]]['target'].append(x1)
                        self.data_save_source_target_pred[patient[0]]['pred'].append(pred)
                        self.data_save_source_target_pred[patient[0]]['culture'].append(culture)
                        self.data_save_source_target_pred[patient[0]]['treatment'].append(treat_name)

    def save_population_embeddings(self):
        if self.save_predictions:
            with open('measure_flow_predictions_patients.pkl', 'wb') as f:
                pickle.dump(self.data_save_source_target_pred, f)
                
            print("\n Predictions saved.")


class TrellisStaticMeasureMap(pl.LightningModule):
    def __init__(
        self,
        train_eval_batches,
        lr=1e-4,
        dim=44,
        num_hidden=512,
        num_layers=5,
        num_heads=8,
        num_ffn_layers=2,
        num_ffn_hidden=512,
        dropout=0.1,
        loss="energy",  # 'energy', 'wass-1', 'wass-2' or 'mse'
        base="source",
        time_varying=False,
        ot_sample=False,
        integrate_time_steps=500,
        num_train_replica=839, # default for pdo21
        num_test_replica=88, # default for pdo21
        num_val_replica=0, # default for pdo21
        pca_for_plot=None,
        pca=None,
        pca_space_eval=True,
        run_validation=True, 
        split=None,
        treatments=None,
        paired_samples=None,
        ivp_batch_size=None,
        batch_size=None,
        name="trellis_m2m_static",
        seed=0,
    ) -> None:
        super().__init__()

        self.automatic_optimization = True

        # plain list so it can be saved as a hyperparameter
        if treatments is not None:
            treatments = OmegaConf.to_container(treatments, resolve=True)

        num_treat_conditions = len(treatments) if len(treatments) > 1 else None

        self.save_hyperparameters(ignore=["pca", "train_eval_batches", "pca_for_plot"])

        self.model = ConditionalAttentionMap(
            D=dim,
            num_hidden=num_hidden,
            num_layers=num_layers,
            num_heads=num_heads,
            num_ffn_layers=num_ffn_layers,
            num_conditions=num_treat_conditions,
            dropout=dropout,
            activation=nn.SELU
        ).cuda()

        # loss for distribution matching
        if self.hparams.loss == "energy":
            self.distribution_loss = SamplesLoss(loss="energy", backend="tensorized")
        elif self.hparams.loss == "wass-1":
            self.distribution_loss = SamplesLoss(loss="sinkhorn", p=1, blur=0.05, backend="tensorized")
        elif self.hparams.loss == "wass-2":
            self.distribution_loss = SamplesLoss(loss="sinkhorn", p=2, blur=0.05, backend="tensorized")
        elif self.hparams.loss == "mse": 
            self.distribution_loss = torch.nn.MSELoss()
        else:
            raise ValueError(f"Unknown loss type: {self.hparams.loss}")
        
        self.lr = lr
        self.dim = dim
        self.num_hidden = num_hidden
        self.integrate_time_steps = integrate_time_steps
        self.num_train_replica = num_train_replica
        self.num_treat_conditions = num_treat_conditions
        self.pca = pca
        self.pca_space_eval = pca_space_eval
        self.ot_sample = ot_sample

        self.run_validation = run_validation
        
        self.save_predictions = False
        if self.save_predictions:
            self.data_save_source_target_pred = defaultdict(lambda: 
                {'source': [], 'target': [], 'pred': [], 'treatment': [], 'culture': [], 'embed': []},
                )
        
        assert base in [
            "source",
            "gaussian",
        ], "Invalid base. Must be either 'source' or 'gaussian'"
        self.base = base
        self.name = name
        
        self.rng = np.random.default_rng(seed)
        
        if train_eval_batches is not None:
            self.train_eval_batches = train_eval_batches
            self.use_pre_train_eval_batches = True
        else:
            self.num_train_evals = 100
            self.train_evals_count = 0
            self.train_eval_batches = []
            self.use_pre_train_eval_batches = False
            
        self.pca_for_plot = pca_for_plot
        self.treatments = treatments
        n_plot_idcs = num_test_replica
        interval_plot_idcs = int(n_plot_idcs / 5)
        self.idcs_for_plot = [i for i in range(1, n_plot_idcs, interval_plot_idcs)]
        
        self.train_metrics = []
        self.val_metrics = []
        self.test_metrics = []
        
    def setup(self, stage=None):
        """Initialize EMA here so it exists before on_load_checkpoint is called."""
        self.ema = ExponentialMovingAverage(self.model.parameters(), decay=0.999)

    def configure_optimizers(self):
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        return optimizer
    
    def on_save_checkpoint(self, checkpoint):
        """Save EMA weights in the checkpoint."""
        if hasattr(self, 'ema'):
            checkpoint['ema_state_dict'] = self.ema.state_dict()
            
    def on_load_checkpoint(self, checkpoint):
        """Restore EMA weights from the checkpoint."""
        if 'ema_state_dict' in checkpoint and hasattr(self, 'ema'):
            self.ema.load_state_dict(checkpoint['ema_state_dict'])

    def forward(self, x, cond=None):
        if cond is not None:
            return self.model(x, cond=cond)
        else:
            return self.model(x)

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
    
    def compute_loss(self, source_samples, target_samples, treat_cond):
        if self.base == "source":
            if self.num_treat_conditions is not None:
                b = self.forward(source_samples, cond=treat_cond)
            else:
                b = self.forward(source_samples)
            loss = self.distribution_loss(b, target_samples)
        elif self.base == "gaussian":
            z = torch.randn_like(target_samples)
            if self.num_treat_conditions is not None:
                b = self.forward(z, cond=treat_cond)
            else:
                b = self.forward(z)

            loss = self.distribution_loss(b, target_samples)
        else:
            raise ValueError(f"unknown base: {self.base}")

        loss = loss.mean()
        return loss

    def training_step(self, batch, batch_idx):
        # keep some training batches for train-set evaluation
        if self.use_pre_train_eval_batches is False: 
            if (
                self.current_epoch % (self.trainer.check_val_every_n_epoch - 1)
            ) == 0 and self.train_evals_count < self.num_train_evals:
                self.train_eval_batches.append(batch)
                self.train_evals_count += 1
                        
        _, _, x0, x1, _, _, treat_cond, _ = batch
        
        if self.hparams.ot_sample:
            for i in range(x0.shape[0]):
                x0[i], x1[i] = self.sample_ot(x0[i], x1[i])
        
        loss = self.compute_loss(
            x0.float(),
            x1.float(),
            treat_cond.float(),
        )

        self.log("train/dist_loss", loss, on_step=False, on_epoch=True)
        return loss
    
    def on_train_batch_end(self, outputs, batch, batch_idx):
        """Update EMA weights after every batch."""
        if hasattr(self, 'ema'):
            self.ema.update()
        
    def training_epoch_end(self, outputs):            
        if self.current_epoch == self.trainer.max_epochs - 1:
            for batch in self.train_eval_batches:
                self.eval_batch(batch, prefix="train")

            eval_metrics_mean = {
                k: np.mean([m[k] for m in self.train_metrics]) for k in self.train_metrics[0]
            }
            for key, value in eval_metrics_mean.items():
                self.log(f"train/{key}", value, on_step=False, on_epoch=True)
            
            if self.use_pre_train_eval_batches is False:
                self.train_eval_batches = []
                self.train_evals_count = 0
                
            self.train_metrics = []

    def predict_step(self, batch, batch_idx):
        # only used at test time when evaluating models on train data
        if self.train_evals_count < self.num_train_evals:
            self.eval_batch(batch, prefix="train")
            self.train_evals_count += 1
        elif self.train_evals_count == self.num_train_evals:
            list_eval_metrics = []
            for culture_key in list(self.train_metrics.keys()):
                if not self.train_metrics[culture_key]:
                    continue
                eval_metrics_mean_ood = {
                    k: np.mean([m[k] for m in self.train_metrics[culture_key]])
                    for k in self.train_metrics[culture_key][0]
                }
                list_eval_metrics.append(eval_metrics_mean_ood)

            avg_eval_metrics = dict(pd.DataFrame(list_eval_metrics).mean())
            self.train_evals_count += 1
            print(avg_eval_metrics)  # predict hooks can't log
        else:
            pass

    def validation_step(self, batch, batch_idx):
        if self.run_validation:
            self.eval_batch(batch, prefix="val")
        else:
            return None

    def validation_epoch_end(self, outputs):
        if self.run_validation:
            
            eval_metrics_mean = {
                k: np.mean([m[k] for m in self.val_metrics]) for k in self.val_metrics[0]
            }
            for key, value in eval_metrics_mean.items():
                self.log(f"val/{key}", value, on_step=False, on_epoch=True, batch_size=1)
            
            self.val_metrics = []

        else:
            return None

    def test_step(self, batch, batch_idx):
        self.eval_batch(batch, prefix="test")

    def test_epoch_end(self, outputs):
        eval_metrics_mean = {
            k: np.mean([m[k] for m in self.test_metrics]) for k in self.test_metrics[0]
        }
        for key, value in eval_metrics_mean.items():
            self.log(f"test/{key}", value, on_step=False, on_epoch=True, batch_size=1)
        
        self.test_metrics = []

    def eval_batch(self, batch, prefix):
        idx, culture, x0, x1, x1_full, _, treat_cond, patient = batch

        self.model.eval()
        
        with torch.no_grad(), self.ema.average_parameters():
            if len(x0.shape) > 3:
                x0 = x0.squeeze(0)
                x1 = x1.squeeze(0)
                x1_full = x1_full.squeeze(0)
                treat_cond = treat_cond.squeeze(0)
            
            for i in range(
                x0.shape[0]
            ):  # loop over replicas in the batch
                x0_i = x0[i].float()
                
                if self.base == "gaussian":
                    x0_i = torch.randn_like(x0_i)
                    
                treat_cond_i = treat_cond[i].float()

                if self.num_treat_conditions is not None:
                    pred = self.model(x0_i.unsqueeze(0).cuda(), treat_cond_i.unsqueeze(0).cuda())
                else:
                    pred = self.model(x0_i.unsqueeze(0).cuda())
                    
                true = x1.float() 

                names, dd = compute_distribution_distances(
                    pred.transpose(0, 1).to(true),
                    true.transpose(0, 1),
                )
                
                if prefix == "train":
                    self.train_metrics.append({**dict(zip(names, dd))})
                elif prefix == "val":
                    self.val_metrics.append({**dict(zip(names, dd))})
                elif prefix == "test":
                    self.test_metrics.append({**dict(zip(names, dd))})
                else:
                    raise ValueError(f"unknown prefix: {prefix}")

                if self.save_predictions:
                    treat_id = torch.argmax(treat_cond).item()
                    treat_name = TREAT_NAMES[self.treatments[treat_id]]
                    if culture[0] == 'PDOF':
                        self.data_save_source_target_pred[patient[0]]['source'].append(x0)
                        self.data_save_source_target_pred[patient[0]]['target'].append(x1)
                        self.data_save_source_target_pred[patient[0]]['pred'].append(pred)
                        self.data_save_source_target_pred[patient[0]]['culture'].append(culture)
                        self.data_save_source_target_pred[patient[0]]['treatment'].append(treat_name)

    def save_population_embeddings(self):
        if self.save_predictions:
            with open('measure_map_predictions_patients.pkl', 'wb') as f:
                pickle.dump(self.data_save_source_target_pred, f)
                
            print("\n Predictions saved.")
        