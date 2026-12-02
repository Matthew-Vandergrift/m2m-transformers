"""Evaluate trained trellis checkpoints on the test split.

Finds the best checkpoint of every run under --runs-dir, writes per-run prediction pickles and
appends the metrics to global_results_{method}_v4.csv in --out-dir.

    python run_eval_trellis.py --method m2m-tfm --runs-dir logs/trellis/trellis_m2m_tfm --out-dir logs/trellis_eval
"""
import torch
import numpy as np
import pickle
import sys
import os
import yaml
import glob
import re

import argparse
import pandas as pd
from tqdm import tqdm
from datetime import datetime
from pytorch_lightning import seed_everything
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torchdyn.core import NeuralODE
from pytorch_lightning.utilities.model_summary import ModelSummary

sys.path.append(".")  # run from the repo root

from src.models.components.mlp import torch_wrapper_flow_cond, torch_wrapper_gnn_flow_cond, torch_wrapper_flow_cond_attention
from util.distribution_distances import compute_distribution_distances

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
INTEGRATE_STEPS = 100


class FlowMatchingInferenceWrapper(torch.nn.Module):
    def __init__(self, model, integrate_time_steps=100):
        super().__init__()
        self.model = model
        self.integrate_time_steps = integrate_time_steps
        
    def forward(self, batch):
        idx, culture, x0, x1, _, _, treat_cond, patient = batch
    
        node = NeuralODE(torch_wrapper_flow_cond(self.model), solver="euler")
        device = next(self.model.parameters()).device
        
        time_span = torch.linspace(0, 1, self.integrate_time_steps + 1).to(device)
        
        x0, x1, treat_cond = x0.squeeze(0), x1.squeeze(0), treat_cond.squeeze(0)
            
        with torch.no_grad():
            for i in range(x0.shape[0]):
                x0_i = x0[i].float().to(device)
                treat_cond_i = treat_cond[i].float().to(device)
                
                if getattr(self.model, "base", "gaussian") == "gaussian":
                    x0_i = torch.randn_like(x0_i)
                    
                if getattr(self.model, "num_treat_conditions", None) is not None:
                    traj = node.trajectory(torch.cat((x0_i, treat_cond_i), dim=-1), t_span=time_span)
                else:
                    traj = node.trajectory(x0_i, t_span=time_span)
                
                D = getattr(self.model, "D", 44)
                pred = traj[-1, :, :D]
                true = x1[i].float().to(device)
                
            return pred.unsqueeze(1), true.unsqueeze(1)

class MFMInferenceWrapper(torch.nn.Module):
    def __init__(self, model, integrate_time_steps=100):
        super().__init__()
        self.model = model
        self.integrate_time_steps = integrate_time_steps
        
    def forward(self, batch):
        idx, culture, x0, x1, _, _, treat_cond, patient = batch
        node = NeuralODE(torch_wrapper_gnn_flow_cond(self.model), solver="euler")
        device = next(self.model.parameters()).device
        time_span = torch.linspace(0, 1, self.integrate_time_steps + 1).to(device)
        
        x0, x1, treat_cond = x0.squeeze(0), x1.squeeze(0), treat_cond.squeeze(0)
        
        with torch.no_grad():
            for i in range(x0.shape[0]):
                x0_i = x0[i].float().to(device)
                treat_cond_i = treat_cond[i].float().to(device)
                self.model.update_embedding_for_inference(x0_i)
                
                if getattr(self.model, "base", "gaussian") == "gaussian":
                    x0_i = torch.randn_like(x0_i)
                    
                if getattr(self.model, "num_treat_conditions", None) is not None:
                    traj = node.trajectory(torch.cat((x0_i, treat_cond_i), dim=-1), t_span=time_span)
                else:
                    traj = node.trajectory(x0_i, t_span=time_span)
                    
                D = getattr(self.model, "D", 44)
                pred = traj[-1, :, :D]
                true = x1[i].float().to(device)
                
            return pred.unsqueeze(1), true.unsqueeze(1)

class DynamicM2MInferenceWrapper(torch.nn.Module):
    def __init__(self, model, integrate_time_steps=100):
        super().__init__()
        self.model = model
        self.integrate_time_steps = integrate_time_steps
        
    def forward(self, batch):
        idx, culture, x0, x1, _, _, treat_cond, patient = batch
        node_model = torch_wrapper_flow_cond_attention(self.model)
        node = NeuralODE(node_model, solver="euler")
        device = next(self.model.parameters()).device
        time_span = torch.linspace(0, 1, self.integrate_time_steps + 1).to(device)
        
        x0, x1, treat_cond = x0.squeeze(0), x1.squeeze(0), treat_cond.squeeze(0)
            
        with torch.no_grad():
            for i in range(x0.shape[0]):
                x0_i = x0[i].float().to(device)
                treat_cond_i = treat_cond[i].float().to(device)
                
                if getattr(self.model, "base", "gaussian") == "gaussian":
                    x0_i = torch.randn_like(x0_i)
                    
                if getattr(self.model, "num_treat_conditions", None) is not None:
                    node_model.set_condition(treat_cond_i.unsqueeze(0))
                    traj = node.trajectory(x0_i.unsqueeze(0), t_span=time_span)
                else:
                    traj = node.trajectory(x0_i.unsqueeze(0), t_span=time_span)
                    
                pred = traj[-1, 0, :]
                D = getattr(self.model, "D", 44)
                pred = pred[:, :D]
                true = x1[i].float().to(device)
                
            return pred.unsqueeze(1), true.unsqueeze(1)

class StaticM2MInferenceWrapper(torch.nn.Module):
    def __init__(self, model, integrate_time_steps=None):
        super().__init__()
        self.model = model
        self.integrate_time_steps = integrate_time_steps
        
    def forward(self, batch):
        idx, culture, x0, x1, _, _, treat_cond, patient = batch
        device = next(self.model.parameters()).device
        
        x0, x1, treat_cond = x0.squeeze(0), x1.squeeze(0), treat_cond.squeeze(0)
        
        with torch.no_grad():
            for i in range(x0.shape[0]):
                x0_i = x0[i].float().to(device)
                treat_cond_i = treat_cond[i].float().to(device)
                
                if getattr(self.model, "base", "gaussian") == "gaussian":
                    x0_i = torch.randn_like(x0_i)
                x0_in = x0_i.unsqueeze(0)
                cond_in = treat_cond_i.unsqueeze(0)
                
                if getattr(self.model, "num_treat_conditions", None) is not None:
                    pred = self.model(x0_in, cond_in)
                else:
                    pred = self.model(x0_in)
                    
                pred = pred.squeeze(0)
                D = getattr(self.model, "D", 44)
                pred = pred[:, :D]
                true = x1[i].float().to(device)
                
            return pred.unsqueeze(1), true.unsqueeze(1)

def get_split_from_run_dir(run_dir):
    overrides_path = os.path.join(run_dir, ".hydra", "overrides.yaml")
    
    if os.path.exists(overrides_path):
        with open(overrides_path, 'r') as f:
            overrides = yaml.safe_load(f)
            
        if isinstance(overrides, list):
            for item in overrides:
                if "split" in item: return item.split("=")[-1]
                
    config_path = os.path.join(run_dir, ".hydra", "config.yaml")
    
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            content = f.read()
            
            for candidate in ["pdo21", "pdo27", "pdo75"]:
                if candidate in content: 
                    return candidate
                
    return None

def run_inference_on_checkpoint(ckpt_path, split_name, wrapper_cls, method_name, device="cuda", output_dir=None, data_dir=None):
    run_dir = os.path.dirname(os.path.dirname(ckpt_path))
    
    # fall back to config_tree.log if .hydra/config.yaml is missing
    config_path = os.path.join(run_dir, ".hydra", "config.yaml")
    if not os.path.exists(config_path):
        config_path = os.path.join(run_dir, "config_tree.log")
        
    full_config = OmegaConf.load(config_path)
    
    # only the 8-head m2m-tfm runs are evaluated
    if method_name.lower() == 'm2m-tfm':
        if full_config.model.get('num_heads', None) != 8: 
            return None
    
    seed = full_config.get('seed', full_config.model.get('seed', 0))
    seed_everything(seed)
    
    datamodule = instantiate(
        full_config.datamodule,
        batch_size=1,
        **({"data_dir": data_dir} if data_dir is not None else {}),
    )
    if hasattr(datamodule, "setup"): 
        datamodule.setup(stage="test")
        
    dataloader = datamodule.test_dataloader()

    model = instantiate(
        full_config.model,
        getattr(getattr(datamodule, "train_dataset", None), "train_eval_replicas", None), 
        split=getattr(datamodule, "split", None),
        num_train_replica=getattr(datamodule, "num_train_replica", None),
        num_test_replica=getattr(datamodule, "num_test_replica", None),
        num_val_replica=getattr(datamodule, "num_val_replica", None),
        pca_for_plot=getattr(datamodule, "pca_for_plot", None),
        treatments=getattr(getattr(datamodule, "train_dataset", None), "treatment", None),
        paired_samples=getattr(datamodule, "paired_samples", None),
        ivp_batch_size=full_config.datamodule.get("ivp_batch_size", None),
        batch_size=full_config.datamodule.get("batch_size", None),
    )

    model.setup(stage="test")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    
    # evaluate with the EMA weights
    if 'ema_state_dict' in checkpoint and hasattr(model, 'ema'):
        print(">>> Restoring EMA state from checkpoint...")
        model.ema.load_state_dict(checkpoint['ema_state_dict'])
        
        if method_name.lower() == 'mfm':
            print(">>> Transferring EMA shadow weights to MFM sub-modules...")
            # same parameter list as TrellisMFM.setup()
            mfm_ema_params = (
                list(model.model.decoder.parameters()) +
                list(model.model.input_projection.parameters()) +
                list(model.model.transformer_encoder.parameters()) +
                list(model.model.output_projection.parameters())
            )
            model.ema.copy_to(mfm_ema_params)
        else:
            print(">>> Transferring EMA shadow weights to inner model.model parameters...")
            model.ema.copy_to(model.model.parameters())
    else:
        print(">>> WARNING: No EMA state found in checkpoint. Using raw weights.")

    model.eval()
    model.to(device)
    
    summary = ModelSummary(model, max_depth=-1)
    print("\n================ MODEL SUMMARY ================\n")
    print(summary)
    print("\n===============================================\n")
    print("Split:", split_name)

    inner_model = model.model
    if hasattr(model, "D"): inner_model.D = model.D
    if hasattr(model, "base"): inner_model.base = model.base
    if hasattr(model, "num_treat_conditions"): inner_model.num_treat_conditions = model.num_treat_conditions
    inner_model.pca = None
    inner_model.pca_space_eval = False

    inference_engine = wrapper_cls(inner_model, integrate_time_steps=INTEGRATE_STEPS)
    split_metrics = []
    saved_data = {"x0": [], "pred": [], "true": [], "culture": [], "patient": [], "treat_cond": [], "split": split_name, "method": method_name}
    run_id = ckpt_path.split(os.sep)[-3] 

    for batch in dataloader:
        _, culture, x0, _, _, _, treat_cond, patient = batch
        
        pred, true = inference_engine(batch)    
                   
        names, values = compute_distribution_distances(pred, true)
        split_metrics.append(dict(zip(names, values)))
        
        print("\n==================================\n")
        print("patient:", patient, "wass-1:", split_metrics[-1]["1-Wasserstein"], "avg wass-1:", np.mean([m["1-Wasserstein"] for m in split_metrics]))
        if output_dir is not None:
            saved_data["x0"].append(x0.cpu()); saved_data["pred"].append(pred.cpu()); saved_data["true"].append(true.cpu()); saved_data["treat_cond"].append(treat_cond.cpu())
            saved_data["culture"].append(culture[0] if isinstance(culture, (list, tuple)) else culture)
            saved_data["patient"].append(patient[0] if isinstance(patient, (list, tuple)) else patient)

    if output_dir is not None:
        save_dir = os.path.join(output_dir, method_name)
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"{split_name}_{run_id}.pkl")
        with open(save_path, "wb") as f: pickle.dump(saved_data, f)

    df = pd.DataFrame(split_metrics)
    results = df.mean().to_dict()
    results.update({"Split": split_name, "Run_ID": run_id, "Method": method_name})
    return results

def run_systems_sweep(root_config, device="cuda", output_dir=None, data_dir=None):
    all_results = []
    for method_name, root_dir in root_config.items():
        if not os.path.exists(root_dir): continue
        
        # True: last.ckpt, False: best checkpoint by the metric in its filename
        use_last_ckpt = False 

        all_ckpt_files = glob.glob(os.path.join(root_dir, "**", "*.ckpt"), recursive=True)
        
        run_to_ckpts = {}
        for ckpt in all_ckpt_files:
            run_dir = os.path.dirname(os.path.dirname(ckpt))
            if run_dir not in run_to_ckpts:
                run_to_ckpts[run_dir] = []
            run_to_ckpts[run_dir].append(ckpt)

        ckpt_files = []
        for run_dir, ckpts in run_to_ckpts.items():
            if use_last_ckpt:
                last_ckpt = [f for f in ckpts if "last.ckpt" in os.path.basename(f)]
                if last_ckpt:
                    ckpt_files.append(last_ckpt[0])
                else:
                    print(f"Warning: 'last.ckpt' not found for run {run_dir}")
            else:
                valid_ckpts = [f for f in ckpts if "last.ckpt" not in os.path.basename(f)]
                
                if not valid_ckpts:
                    continue
                    
                if len(valid_ckpts) == 1:
                    ckpt_files.append(valid_ckpts[0])
                else:
                    def extract_metric(filepath):
                        matches = re.findall(r"([0-9]+\.[0-9]+)", os.path.basename(filepath))
                        return float(matches[-1]) if matches else float('inf') 
                    
                    # lower is better
                    best_ckpt = sorted(valid_ckpts, key=extract_metric)[0]
                    ckpt_files.append(best_ckpt)
        
        if method_name.lower() == 'mfm': wrapper = MFMInferenceWrapper
        elif method_name.lower() == 'fm': wrapper = FlowMatchingInferenceWrapper 
        elif method_name.lower() == 'm2m-tfm': wrapper = DynamicM2MInferenceWrapper
        elif method_name.lower() in ['m2m-wass1', 'm2m-ed', 'm2m-mse']: wrapper = StaticM2MInferenceWrapper

        for ckpt_path in tqdm(ckpt_files, desc=f"Evaluating {method_name}"):
            run_dir = os.path.dirname(os.path.dirname(ckpt_path)) 
            split_name = get_split_from_run_dir(run_dir)
            
            if split_name is None: 
                continue
            
            res = run_inference_on_checkpoint(ckpt_path, split_name, wrapper, method_name, device, output_dir=output_dir, data_dir=data_dir)
            
            if res is not None: 
                all_results.append(res)
            
    return pd.DataFrame(all_results)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Trellis inference for a specific model.")
    parser.add_argument(
        "--method", 
        type=str, 
        required=True, 
        choices=['m2m-tfm', 'm2m-wass1', 'm2m-ed', 'm2m-mse', 'fm', 'mfm'],
        help="The model method to run inference for."
    )
    parser.add_argument("--runs-dir", required=True, help="training runs of this method, searched recursively for checkpoints")
    parser.add_argument("--out-dir", default="logs/trellis_eval", help="where the results CSV and prediction pickles are written")
    parser.add_argument("--data-dir", default=None, help="organoid data directory; by default the one in each run's config")
    args = parser.parse_args()
    method = args.method

    BASE_PREDS_DIR = args.out_dir

    # one results file per method so methods can run in parallel
    GLOBAL_RESULTS_PATH = os.path.join(BASE_PREDS_DIR, f"global_results_{method}_v4.csv")
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    path = args.runs_dir
    print(f"\n>>> PROCESSING {method.upper()}")

    run_save_dir = os.path.join(BASE_PREDS_DIR, f"{method}_trellis_{timestamp}")
    os.makedirs(run_save_dir, exist_ok=True)

    df_new = run_systems_sweep({method: path}, device=DEVICE, output_dir=run_save_dir, data_dir=args.data_dir)
    
    if not df_new.empty:
        df_new["Timestamp"] = timestamp
        df_new["Preds_Dir"] = f"{method}_trellis_{timestamp}"
        
        if os.path.exists(GLOBAL_RESULTS_PATH):
            df_old = pd.read_csv(GLOBAL_RESULTS_PATH)
            df_final = pd.concat([df_old, df_new], ignore_index=True)
        else:
            df_final = df_new
            
        df_final.to_csv(GLOBAL_RESULTS_PATH, index=False)
        print(f"\nDone. {method.upper()} tracker updated at {GLOBAL_RESULTS_PATH}")
    else:
        print(f"\nNo results generated for {method.upper()}.")