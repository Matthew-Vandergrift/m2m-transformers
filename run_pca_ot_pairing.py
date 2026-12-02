"""OT-pair source and target cells of the filtered trellis training data.

The OT plan is computed in a PCA space (PCA_COMPONENTS dims) fit on the training cells, and the
matched cells are stored in the original 44-d marker space. Reads
trellis_44d_ed_filtered_data_{split}_thresh_{THRESHOLD}.pkl (from trellis_filter_data_ed.ipynb) and
writes the trellis_44d_filtered_OT_w_5PCs_paired_data_... file used when paired_samples=True.

    python run_pca_ot_pairing.py --data-dir data --splits pdo21 pdo27 pdo75
"""
import argparse
import pickle
import numpy as np
import torch
import ot as pot
import gc
import os
from tqdm import tqdm
from sklearn.decomposition import PCA

BASE_DIR = "data"
SPLITS = ["pdo21", "pdo27", "pdo75"]
THRESHOLD = 0.1  # must match the threshold of the filtered files
PCA_COMPONENTS = 5

def fit_pca_on_samples(samples, n_components=2, seed=0, max_cells_per_sample=2000):
    """Fit a PCA on (at most max_cells_per_sample) cells of every sample."""
    print(f"Fitting PCA (n={n_components}) on training data...")
    rng = np.random.default_rng(seed)
    all_data = []

    for sample in tqdm(samples, desc="Collecting data for PCA"):
        if len(sample) == 8:
            _, _, _, x0, x1, _, _, _ = sample
        else:
            _, x0, x1, _, _, _ = sample

        if isinstance(x0, torch.Tensor): x0 = x0.cpu().numpy()
        if isinstance(x1, torch.Tensor): x1 = x1.cpu().numpy()

        # subsample cells to keep memory down
        if x0.shape[0] > max_cells_per_sample:
            idx0 = rng.choice(x0.shape[0], max_cells_per_sample, replace=False)
            x0 = x0[idx0]
        if x1.shape[0] > max_cells_per_sample:
            idx1 = rng.choice(x1.shape[0], max_cells_per_sample, replace=False)
            x1 = x1[idx1]

        all_data.append(x0)
        all_data.append(x1)

    X_train = np.concatenate(all_data, axis=0)
    
    pca = PCA(n_components=n_components)
    pca.fit(X_train)
    
    print(f"PCA Fit Complete. Explained Variance Ratio: {pca.explained_variance_ratio_}")
    return pca

def compute_ot_coupling_pca(x0, x1, pca_model, seed=0):
    """Exact OT between x0 and x1 in PCA space; returns len(x0) pairs of the original (ambient) cells."""
    rng = np.random.default_rng(seed)
    
    if isinstance(x0, np.ndarray): x0 = torch.tensor(x0).float()
    if isinstance(x1, np.ndarray): x1 = torch.tensor(x1).float()
    x0, x1 = x0.cpu(), x1.cpu()

    z0 = pca_model.transform(x0.numpy())
    z1 = pca_model.transform(x1.numpy())
    
    z0_t = torch.tensor(z0).float()
    z1_t = torch.tensor(z1).float()

    n = z0.shape[0]
    m = z1.shape[0]

    # squared Euclidean cost in PCA space
    M = torch.cdist(z0_t, z1_t) ** 2
    M_np = M.detach().numpy()

    a = pot.unif(n)
    b = pot.unif(m)
    pi = pot.emd(a, b, M_np)

    p = pi.flatten()
    p = p / p.sum() 
    
    # sample len(x0) pairs from the plan
    choices = rng.choice(n * m, p=p, size=n, replace=True)
    i_idx, j_idx = np.divmod(choices, m)
    
    x0_paired = x0[i_idx]
    x1_paired = x1[j_idx]
    
    return x0_paired, x1_paired

def main(base_dir=BASE_DIR, splits=SPLITS):
    print(f"Starting PCA-based OT Pairing Script for splits: {splits}")
    print(f"Base Directory: {base_dir}")

    for split_name in splits:
        print("\n" + "="*40)
        print(f"Processing Split: {split_name}")
        print("="*40)

        load_filename = f"trellis_44d_ed_filtered_data_{split_name}_thresh_{THRESHOLD}.pkl"
        save_filename = f"trellis_44d_filtered_OT_w_5PCs_paired_data_{split_name}_thresh_{THRESHOLD}.pkl"
        
        load_path = os.path.join(base_dir, load_filename)
        save_path = os.path.join(base_dir, save_filename)

        if not os.path.exists(load_path):
            print(f"WARNING: File not found: {load_path}. Skipping...")
            continue

        print(f"Loading data from {load_path}...")
        with open(load_path, "rb") as f:
            data_dict = pickle.load(f)

        samples_to_pair = data_dict["train_samples"]
        print(f"Found {len(samples_to_pair)} training samples to pair.")

        pca_matching_model = fit_pca_on_samples(samples_to_pair, n_components=PCA_COMPONENTS)

        filtered_ot_paired_train_samples = []

        for i in tqdm(range(len(samples_to_pair)), desc=f"Pairing {split_name}"):
            sample = samples_to_pair[i]
            
            if len(sample) == 8: 
                culture, _, _, x0, x1, cell_cond, treat_cond, patient = sample
            else: 
                culture, x0, x1, cell_cond, treat_cond, patient = sample
                
            try:
                x0_paired, x1_paired = compute_ot_coupling_pca(x0, x1, pca_matching_model)
                
                x0_pca = pca_matching_model.transform(x0_paired.numpy())
                x1_pca = pca_matching_model.transform(x1_paired.numpy())
                
                new_sample = (culture, x0_paired, x1_paired, cell_cond, treat_cond, patient)
                    
                filtered_ot_paired_train_samples.append(new_sample)
                
                del x0, x1, x0_paired, x1_paired, x0_pca, x1_pca
                if i % 20 == 0: 
                    gc.collect()
                    
            except Exception as e:
                print(f"Skipping sample {i} in {split_name} due to error: {e}")

        data_dict["train_samples"] = filtered_ot_paired_train_samples
        data_dict["ot_paired"] = True
        data_dict["ot_mode"] = f"pca_{PCA_COMPONENTS}d"
        data_dict["pca_model"] = pca_matching_model
        
        print(f"Saving OT paired data to {save_path}...")
        with open(save_path, "wb") as f:
            pickle.dump(data_dict, f)
        
        print(f"Finished processing {split_name}.")
        
        del data_dict, samples_to_pair, filtered_ot_paired_train_samples, pca_matching_model
        gc.collect()

    print("\nAll requested splits processed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OT-pair the filtered trellis training data.")
    parser.add_argument("--data-dir", default=BASE_DIR, help="directory with the filtered files; the paired files are written here")
    parser.add_argument("--splits", nargs="+", default=SPLITS, choices=SPLITS, help="held-out patient splits to process")
    args = parser.parse_args()
    main(base_dir=args.data_dir, splits=args.splits)