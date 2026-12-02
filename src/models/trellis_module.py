"""Models for the organoid drug-screen dataset ("trellis" is our shorthand for it).
FM and MFM baselines."""

import numpy as np
import pandas as pd
import ot as pot
import torch
import torch.optim as optim
import pytorch_lightning as pl
import pickle
from tqdm import tqdm
from collections import defaultdict
from omegaconf import OmegaConf

from torchdyn.core import NeuralODE
from torch_ema import ExponentialMovingAverage
from util.distribution_distances import compute_distribution_distances
from src.models.components.mlp import (
    Flow,
    torch_wrapper_flow_cond,
    torch_wrapper_gnn_flow_cond,
)
from src.models.components.transformer import GlobalTransformer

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
                

class TrellisFM(pl.LightningModule):
    def __init__(
        self,
        train_eval_batches,
        lr=1e-4,
        dim=44,
        num_hidden=512,
        num_layers=7,
        base="source",
        ot_sample=False,
        integrate_time_steps=500,
        num_train_replica=861,
        num_test_replica=33,
        num_val_replica=33,
        pca_for_plot=None,
        pca=None,
        pca_space_eval=True,
        run_validation=True, 
        split=None,
        treatments=None,
        paired_samples=None,
        ivp_batch_size=None,
        batch_size=None,
        name="trellis_fm",
        seed=0,
    ) -> None:
        super().__init__()

        self.automatic_optimization = True

        # plain list so it can be saved as a hyperparameter
        if treatments is not None:
            treatments = OmegaConf.to_container(treatments, resolve=True)

        num_treat_conditions = len(treatments) if len(treatments) > 1 else None

        self.save_hyperparameters(ignore=["pca", "train_eval_batches", "pca_for_plot"])

        self.model = Flow(
            D=dim,
            num_conditions=num_treat_conditions,
            num_hidden=num_hidden,
            num_layers=num_layers,
            skip_connections=True,
        ).cuda()
        
        self.lr = lr
        self.dim = dim
        self.num_hidden = num_hidden
        self.integrate_time_steps = integrate_time_steps
        self.num_train_replica = num_train_replica
        self.pca = pca
        self.pca_space_eval = pca_space_eval
        self.num_treat_conditions = num_treat_conditions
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

    def forward(self, t, x):
        return self.model(t.squeeze(-1), x)

    def compute_loss(self, source_samples, target_samples, treat_cond):
        t = torch.rand_like(source_samples[..., 0, None])

        if self.base == "source":
            x = (1.0 - t) * source_samples + t * target_samples
            u = target_samples - source_samples
            if self.num_treat_conditions is not None:
                b = self.forward(t, torch.cat((x, treat_cond), dim=-1))
            else:
                b = self.forward(t, x)
            loss = b.norm(dim=-1) ** 2 - 2.0 * (b * u).sum(dim=-1)
        elif self.base == "gaussian":
            z = torch.randn_like(target_samples)
            x = (1.0 - t) * z + t * target_samples
            u = target_samples - z
            if self.num_treat_conditions is not None:
                b = self.forward(t, torch.cat((x, treat_cond), dim=-1))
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
            x0.view(-1, x0.shape[-1]).float(),
            x1.view(-1, x1.shape[-1]).float(),
            treat_cond.view(-1, treat_cond.shape[-1]).float(),
        )

        self.log("train/loss", loss, on_step=False, on_epoch=True)
        return loss
    
    def on_train_batch_end(self, outputs, batch, batch_idx):
        """Update EMA weights after every batch."""
        if hasattr(self, 'ema'):
            self.ema.update()
        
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
        idx, culture, x0, x1, _, _, treat_cond, patient = batch
        
        node = NeuralODE(
            torch_wrapper_flow_cond(self.model),
            solver="euler",
        )

        time_span = torch.linspace(0, 1, self.integrate_time_steps + 1, device='cuda')
        
        with torch.no_grad(), self.ema.average_parameters():
            if len(x0.shape) > 3:
                x0 = x0.squeeze(0)
                x1 = x1.squeeze(0)
                treat_cond = treat_cond.squeeze(0)
            
            for i in range(
                x0.shape[0]
            ):  # loop over replicas in the batch
                x0_i = x0[i].float()
                
                if self.base == "gaussian":
                    x0_i = torch.randn_like(x0_i)
                    
                treat_cond_i = treat_cond[i].float()

                if self.num_treat_conditions is not None:
                    traj = node.trajectory(torch.cat((x0_i.cuda(), treat_cond_i.cuda()), dim=-1), t_span=time_span)
                else:
                    traj = node.trajectory(x0_i.cuda(), t_span=time_span)
                
                pred = traj[-1, :, :self.model.D]
                traj = traj[:, :, :self.model.D]
                                    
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


class TrellisMFM(pl.LightningModule):
    def __init__(
        self,
        train_eval_batches,
        flow_lr=1e-4,
        dist_emb_lr=1e-4,
        dim=44,
        num_hidden_decoder=512,
        num_layers_decoder=7,
        num_hidden_transformer=64,
        num_layers_transformer=4,
        num_heads=4,
        num_treat_conditions=None,
        num_cell_conditions=None,
        base="source",
        ot_sample=False,
        num_train_replica=861,
        num_test_replica=33,
        num_val_replica=33,
        pca_for_plot=None,
        integrate_time_steps=500,
        pca=None,
        pca_space_eval=True,
        run_validation=True, 
        split=None,
        treatments=None,
        paired_samples=None,
        ivp_batch_size=None,
        batch_size=None,
        save_embeddings=False,
        data_for_embed_save=None,
        name="trellis_mfm",
        seed=0,
    ) -> None:
        super().__init__()

        self.automatic_optimization = False

        # plain list so it can be saved as a hyperparameter
        if treatments is not None:
            treatments = OmegaConf.to_container(treatments, resolve=True)

        num_treat_conditions = len(treatments) if len(treatments) > 1 else None

        self.save_hyperparameters(ignore=["pca", "train_eval_batches", "pca_for_plot"])

        self.model = GlobalTransformer(
            D=dim,
            num_hidden_decoder=num_hidden_decoder,
            num_layers_decoder=num_layers_decoder,
            num_hidden_transformer=num_hidden_transformer,
            num_layers_transformer=num_layers_transformer,
            num_heads=num_heads,
            num_treat_conditions=num_treat_conditions,
            skip_connections=True,
        ).cuda()

        self.flow_lr = flow_lr
        self.dist_emb_lr = dist_emb_lr
        self.dim = dim
        self.num_hidden = num_hidden_decoder
        self.num_train_replica = num_train_replica
        self.integrate_time_steps = integrate_time_steps
        self.pca = pca
        self.pca_space_eval = pca_space_eval
        self.num_treat_conditions = num_treat_conditions
        self.ot_sample = ot_sample
        
        self.run_validation = run_validation
        
        self.split = split
        self.save_embeddings = save_embeddings
        if self.save_embeddings:
            self.data_for_embed_save = data_for_embed_save
            self.data_save_source_target_pred = {
                'patient': [], 
                'source': [], 
                'target': [], 
                'pred': [], 
                'treatment': [], 
                'culture': [], 
                'cell_cond': [], 
                'embed': [],
            }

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
        
        self.embeddings = {}
        
        self.pca_for_plot = pca_for_plot
        self.treatments = treatments
        
        n_plot_idcs = num_test_replica 
        interval_plot_idcs = int(n_plot_idcs / 5)
        self.idcs_for_plot = [i for i in range(1, n_plot_idcs, interval_plot_idcs)]
        
        self.saved_top_k = [] 
        self.max_k = 5
        
        self.train_metrics = []
        self.val_metrics = []
        self.test_metrics = []
        
    def setup(self, stage=None):
        """Initialize EMA here so it exists before on_load_checkpoint is called."""
        self.ema = ExponentialMovingAverage(
            list(self.model.decoder.parameters()) +
            list(self.model.input_projection.parameters()) +
            list(self.model.transformer_encoder.parameters()) +
            list(self.model.output_projection.parameters()),
            decay=0.999
        )

    def configure_optimizers(self):
        flow_optimizer = torch.optim.Adam(self.model.decoder.parameters(), lr=self.flow_lr)
        dist_emb_optimizer = torch.optim.Adam(
            list(self.model.input_projection.parameters()) +
            list(self.model.transformer_encoder.parameters()) +
            list(self.model.output_projection.parameters()),
            lr=self.dist_emb_lr,
        )
        return flow_optimizer, dist_emb_optimizer

    def on_save_checkpoint(self, checkpoint):
        """Save EMA weights in the checkpoint."""
        if hasattr(self, 'ema'):
            checkpoint['ema_state_dict'] = self.ema.state_dict()
            
    def on_load_checkpoint(self, checkpoint):
        """Restore EMA weights from the checkpoint."""
        if 'ema_state_dict' in checkpoint and hasattr(self, 'ema'):
            self.ema.load_state_dict(checkpoint['ema_state_dict'])
    
    def compute_loss(self, embedding, source_samples, target_samples, treat_cond):
        t = torch.rand_like(source_samples[..., 0, None])

        if self.base == "source":
            y = (1.0 - t) * source_samples + t * target_samples
            u = target_samples - source_samples

            b = self.model.flow(
                embedding, t.squeeze(-1), torch.cat((y, treat_cond), dim=-1)
            )
            loss = b.norm(dim=-1) ** 2 - 2.0 * (b * u).sum(dim=-1)
        elif self.base == "gaussian":
            z = torch.randn_like(target_samples)
            y = (1.0 - t) * z + t * target_samples
            u = target_samples - z
            b = self.model.flow(
                embedding, t.squeeze(-1), torch.cat((y, treat_cond), dim=-1)
            )
            loss = ((b - u) ** 2).sum(dim=-1)
        else:
            raise ValueError(f"unknown base: {self.base}")

        loss = loss.mean()
        return loss

    def get_embeddings(self, idx, source_samples):
        if idx.shape[0] > 1: # using batched replicas
            embedding_batch = []
            for i in range(idx.shape[0]):
                if idx[i].item() in self.embeddings:
                    embedding_batch.append(self.embeddings[idx[i].item()].expand(source_samples.shape[1], -1))
                else:
                    embedding = self.model.embed_source(source_samples[i]).detach()
                    self.embeddings[idx[i].item()] = embedding
                    embedding_batch.append(
                        embedding.expand(source_samples.shape[1], -1)
                    )
            return torch.stack(embedding_batch)
        else:
            idx = idx.item()
            if idx in self.embeddings:
                return self.embeddings[idx]
            else:
                embedding = self.model.embed_source(source_samples).detach()
                self.embeddings[idx] = embedding
                return embedding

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

    def flow_step(self, batch, opt_flow):
        idx, _, x0, x1, _, cell_cond, treat_cond, _ = batch
        
        if self.ot_sample:
            for i in range(x0.shape[0]):
                x0[i], x1[i] = self.sample_ot(x0[i], x1[i])

        embedding = self.get_embeddings(
            idx, x0.float().squeeze(), 
        )
        
        loss = self.compute_loss(
            embedding.reshape(-1, embedding.shape[-1]),
            x0.reshape(-1, x0.shape[-1]),
            x1.reshape(-1, x1.shape[-1]),
            treat_cond.reshape(-1, treat_cond.shape[-1]),
        )
        
        opt_flow.zero_grad()
        self.manual_backward(loss)
        opt_flow.step()
        return loss
    
    def dist_emb_step(self, batch, dist_emb_step):
        idx, _, x0, x1, _, cell_cond, treat_cond, _ = batch
        
        if self.ot_sample:
            for i in range(x0.shape[0]):
                x0[i], x1[i] = self.sample_ot(x0[i], x1[i])
        
        embedding = self.model.embed_source(x0.float().squeeze(0))
        
        if len(embedding.shape) > 1:  # when using replica batching
            embedding = embedding.unsqueeze(1).expand(-1, x0.shape[1], -1)
            for i in range(len(idx)):
                self.embeddings[idx[i].item()] = embedding[i].detach()
        else:
            self.embeddings[idx.item()] = embedding.detach()
        
        loss = self.compute_loss(
            embedding.reshape(-1, embedding.shape[-1]),
            x0.reshape(-1, x0.shape[-1]),
            x1.reshape(-1, x1.shape[-1]),
            treat_cond.reshape(-1, treat_cond.shape[-1]),
        )
        
        dist_emb_step.zero_grad()
        self.manual_backward(loss)
        dist_emb_step.step()
        return loss
    
    def training_step(self, batch, batch_idx):
        opt_flow, opt_dist_emb = self.optimizers()
        
        if (batch_idx + 1) % 2 == 0:
            loss = self.dist_emb_step(batch, opt_dist_emb)
        else:
            loss = self.flow_step(batch, opt_flow)

        self.log("train/loss", loss, on_step=False, on_epoch=True)
       
        if self.use_pre_train_eval_batches is False: 
            if (
                self.current_epoch % (self.trainer.check_val_every_n_epoch - 1)
            ) == 0 and self.train_evals_count < self.num_train_evals:
                self.train_eval_batches.append(batch)
                self.train_evals_count += 1
        
        return loss
    
    def on_train_batch_end(self, outputs, batch, batch_idx):
        """Update EMA weights after every batch."""
        if hasattr(self, 'ema'):
            self.ema.update()

    def predict_step(self, batch, batch_idx):
        # only used at test time when evaluating models on train data
        if self.train_evals_count <= self.num_train_evals:
            self.eval_batch(batch, prefix="train")
            self.train_evals_count += 1
        else:
            pass

    def predict_epoch_end(self, outputs):
        # only used at test time when evaluating models on train data
        list_val_metrics = []
        for culture_key in list(self.train_metrics.keys()):
            if not self.train_metrics[culture_key]:
                continue
            eval_metrics_mean_ood = {
                k: np.mean([m[k] for m in self.train_metrics[culture_key]])
                for k in self.train_metrics[culture_key][0]
            }
            for key, value in eval_metrics_mean_ood.items():
                self.log(
                    f"train/{key}-{culture_key}", value, on_step=False, on_epoch=True
                )
            list_val_metrics.append(eval_metrics_mean_ood)

        avg_val_metrics = dict(pd.DataFrame(list_val_metrics).mean())
        for key, value in avg_val_metrics.items():
            self.log(f"train/{key}-avg", value, on_step=False, on_epoch=True)

        self.train_metrics = {"PDO": [], "PDOF": [], "F": []}
   
    def validation_step(self, batch, batch_idx):
        if self.run_validation:
            self.eval_batch(batch, prefix='val')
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
        idx, culture, x0, x1, _, cell_cond, treat_cond, patient = batch
        
        node = NeuralODE(
            torch_wrapper_gnn_flow_cond(self.model),
            solver="euler",
        )

        time_span = torch.linspace(0, 1, self.integrate_time_steps + 1, device='cuda')
        
        with torch.no_grad(), self.ema.average_parameters():
            if len(x0.shape) > 3:
                x0 = x0.squeeze(0)
                x1 = x1.squeeze(0)
                treat_cond = treat_cond.squeeze(0)
                cell_cond = cell_cond.squeeze(0)


            for i in range(
                x0.shape[0]
            ):  # loop over replicas in the batch
                x0_i = x0[i].float()
                treat_cond_i = treat_cond[i].float()
                
                self.model.update_embedding_for_inference(
                    x0_i.cuda(), 
                )
                
                if self.base == "gaussian":
                    x0_i = torch.randn_like(x0_i)
                    
                if self.num_treat_conditions is not None:
                    traj = node.trajectory(torch.cat((x0_i.cuda(), treat_cond_i.cuda()), dim=-1), t_span=time_span)
                else:
                    traj = node.trajectory(x0_i.cuda(), t_span=time_span)

                pred = traj[-1, :, :self.model.D]
                traj = traj[:, :, :self.model.D]
                    
                true = x1.float() 

                if self.save_embeddings:
                    self.get_population_predictions(batch, pred)
                else:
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
    
    def get_population_predictions(self, batch, pred):
        idx, culture, x0, x1, _, cell_cond, treat_cond, patient = batch
        
        treat_id = torch.argmax(treat_cond).item()
        treat_name = TREAT_NAMES[self.treatments[treat_id]]
        
        self.data_save_source_target_pred['patient'].append(patient)
        self.data_save_source_target_pred['source'].append(x0)
        self.data_save_source_target_pred['target'].append(x1)
        self.data_save_source_target_pred['pred'].append(pred)
        self.data_save_source_target_pred['culture'].append(culture)
        self.data_save_source_target_pred['treatment'].append(treat_name)
        self.data_save_source_target_pred['cell_cond'].append(cell_cond)
        
        self.model.update_embedding_for_inference(torch.tensor(x0).float().to(device='cuda'), cond=cell_cond.float().float().to(device='cuda'))
        embeddings = self.model.embedding.detach()
        
        self.data_save_source_target_pred['embed'].append(embeddings)
        
        print("\nPatient: ", patient, "Culture: ", culture, "Treatment: ", treat_name, "cell-type: ", cell_cond.shape, "\nSource: ", x0.shape, "Target: ", x1.shape, "Prediction: ", pred.shape, "embedding: ", embeddings.shape)
    
    def save_population_predictions(self):
        if self.save_embeddings:    
            with open(f'mfm_predictions_and_embeds_patients_{self.split}.pkl', 'wb') as f:
                pickle.dump(self.data_save_source_target_pred, f)
                
            print("\n Predictions and Population embeddings saved.")
           
    def save_population_embeddings(self):
        if self.save_embeddings:
            print("Saving population embeddings... \n")
            for k, v in tqdm(self.data_for_embed_save.items()):    
                for x, c in zip(v['source'], v['cell_cond']):
                    self.model.update_embedding_for_inference(torch.tensor(x).float().to(device='cuda'), cond=torch.tensor(c).float().to(device='cuda'))
                    embeddings = self.model.embedding.detach()
                    self.data_for_embed_save[k]['embed'].append(embeddings)
                    print(k, x.shape, c.shape, embeddings.shape)
            
            with open(f'mfm_embeddings_patients_{self.split}.pkl', 'wb') as f:
                pickle.dump(self.data_for_embed_save, f)
            
            with open(f'mfm_predictions_patients_{self.split}.pkl', 'wb') as f:
                pickle.dump(self.data_save_source_target_pred, f)
                
            print("\n Population embeddings saved.")
    
