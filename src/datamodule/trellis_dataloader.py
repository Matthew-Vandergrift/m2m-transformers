"""Datamodule for the organoid drug-screen dataset ("trellis" is our shorthand for it)."""

import os
import time
import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset
import pickle
import yaml as yml
import numpy as np
import torch
from sklearn.decomposition import PCA
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

class trellis_dataset(Dataset):
    def __init__(
        self,
        split,
        data,
        num_components=None,
        ivp_batch_size=None,
        plot_pca=False,
        use_small_exp_num=False,
        control=set(["DMSO", "AH", "H2O"]),
        treatment=["O", "S", "VS", "L", "V", "F", "C", "SF", "CS", "CF", "CSF"],
        culture=["PDO", "PDOF", "F"],
        cell_type=["PDOs", "Fibs"],
        prefix="train",
        split_name='pdo21',
        pca=None,
        seed=0,
    ):

        self.rng = np.random.default_rng(seed)
        
        self.data = data
        self.ivp_batch_size = ivp_batch_size
        self.plot_pca = plot_pca
        
        self.control = control  # identify x0
        self.treatment = treatment 
        self.culture = culture
        self.cell_type = cell_type
        
        self.num_components = num_components
        self.use_small_exp_num = use_small_exp_num
        self.prefix = prefix
        self.split_name = split_name

        self.split = self.__filter_control__(split)
        self.exp_idx = self.__lst_exp__(self.split)

        self.pca = pca
        self.pca_for_plot = PCA(n_components=2)  # for 2D plots

        print("Constructing {} data ...".format(prefix))
        
        start = time.time()
        self.construct_data()
        end = time.time()
        print("done. Time (s):", print(end - start))

        # replicas used to evaluate on the training set
        if prefix == "train":
            self.eval_mode = False
            if not self.use_small_exp_num:
                self.idcs_train_eval = np.random.default_rng(42).choice(
                    np.arange(len(self.samples)), 
                    size=100 if len(self.samples) >= 100 else len(self.samples), 
                    replace=False
                )
            else:
                self.idcs_train_eval = [i for i in range(len(self.samples))]
            
            self.train_populations_means = []
            self.train_eval_replicas = []
            for i in self.idcs_train_eval:
                if self.pca is not None:
                    culture, x0, x1, _, x1_full, cell_cond, treat_cond, patient = self.samples[i]
                    replica = [
                        torch.tensor(i),
                        (culture,),
                        torch.tensor(x0[None, ...]),
                        torch.tensor(x1[None, ...]),
                        torch.tensor(x1_full[None, ...]),
                        torch.tensor(cell_cond[None, ...]),
                        torch.tensor(treat_cond[None, ...]),
                        (patient,),
                    ]
                    self.train_eval_replicas.append(self.get_eval_cells(replica, eval=True))
                else: 
                    culture, x0, x1, cell_cond, treat_cond, patient = self.samples[i]
                    replica = [
                        torch.tensor(i),
                        (culture,),
                        torch.tensor(x0[None, ...]),
                        torch.tensor(x1[None, ...]),
                        None,
                        torch.tensor(cell_cond[None, ...]),
                        torch.tensor(treat_cond[None, ...]),
                        (patient,),
                    ]
                    self.train_eval_replicas.append(self.get_eval_cells(replica, eval=True))        
            
                    
        elif prefix == "val" or prefix == "test":
            self.eval_mode = True
            
        else:
            raise ValueError("prefix not recognized")

        print("... Data loaded!")

    def construct_data(self):
        self.samples_tmp, self.culture, self.x0, self.x1, self.cell_cond, self.treat_cond, self.patients = self.select_experiments()
        
        if self.prefix == "train":
            if self.num_components is None:
                self.samples = self.samples_tmp
            else:
                print("Fitting PCA for low-dim representation ...")
                x0_train = np.concatenate(self.x0, axis=0)
                x1_train = np.concatenate(self.x1, axis=0)
                x_train = np.concatenate([x0_train, x1_train], axis=0)
                print(x_train.shape)

                self.pca = PCA(n_components=self.num_components)
                self.pca.fit(x_train)

                print("... PCA fit done!")

                self.samples = self.pca_embed_samples(self.samples_tmp)

            if self.use_small_exp_num:
                idcs = self.rng.choice(
                    np.arange(len(self.samples)), size=6, replace=False
                )
                new_samples = []
                for i in idcs:
                    new_samples.append(self.samples[i])
                self.samples = new_samples
                
            # fit PCA for 2D plotting
            if self.plot_pca:
                print("Fitting PCA for 2D plotting ...")
                xs = []
                for sample in self.samples:
                    _, x0, x1, _, _, _ = sample
                    xs.append(np.concatenate([x0, x1], axis=0))
                xs = np.concatenate(xs, axis=0)
                print(xs.shape)
                self.pca_for_plot.fit(xs)
                print("... 2D plotting PCA fit done!")

        elif self.prefix == "val":
            if self.num_components is None:
                self.samples = self.samples_tmp
            else:
                self.samples = self.pca_embed_samples(self.samples_tmp)

            if self.use_small_exp_num:
                idcs = [1, 12, 23]
                new_samples = []
                for i in idcs:
                    new_samples.append(self.samples[i])
                self.samples = new_samples

        elif self.prefix == "test":
            if self.num_components is None:
                self.samples = self.samples_tmp
            else:
                self.samples = self.pca_embed_samples(self.samples_tmp)

            if self.use_small_exp_num:
                idcs = [1, 12, 23]
                new_samples = []
                for i in idcs:
                    new_samples.append(self.samples[i])
                self.samples = new_samples

        else:
            raise ValueError("prefix not recognized")

    def select_experiments(self):
        samples_tmp, cultures, sources, targets, cell_conds, treat_conds, patients = [], [], [], [], [], [], []
        
        for i in range(len(self.split)):
            
            if self.split_name == "replicas-1" or self.split_name == "replicas-2":
                exp = self.split[i]
                pdo_num = -1 # no pdo number meta data in these splits
            
            else:
                exp_patient = self.split[i]
                
                pdo_num = exp_patient.keys()
                assert len(pdo_num) == 1, "More than one pdo number!"
            
                pdo_num = list(pdo_num)[0]
                exp = exp_patient[pdo_num]
            
            x0_treatment = list(set(exp.keys()).intersection(self.control))[0]
            treatkeys = [key for key in exp.keys() if key not in self.control]

            for t in treatkeys:
                concentration = list(exp[t].keys())
                max_conc = str(max(map(int, concentration)))

                if len(self.treatment) < 11:  # 11 treatments in total
                    if t not in self.treatment:
                        continue
                
                cultures_keys = list(exp[t][max_conc].keys())
                for culture in cultures_keys:

                    x0_pdos_idx, x1_pdos_idx, x0_fibs_idx, x1_fibs_idx = [], [], [], []
                    if culture in ["PDOF", "PDO"]:
                        x0_pdos_idx = exp[x0_treatment]["0"][culture][self.cell_type[0]].copy().tolist()
                        x1_pdos_idx = exp[t][max_conc][culture][self.cell_type[0]].copy().tolist()

                    if culture in ["PDOF", "F"]:
                        x0_fibs_idx = exp[x0_treatment]["0"][culture][self.cell_type[1]].copy().tolist()
                        x1_fibs_idx = exp[t][max_conc][culture][self.cell_type[1]].copy().tolist()
                        
                    x0_idx = x0_pdos_idx + x0_fibs_idx
                    x1_idx = x1_pdos_idx + x1_fibs_idx

                    x0 = np.array(self.data[x0_idx])
                    x1 = np.array(self.data[x1_idx])
                    
                    # one-hot cell type of the x0 cells
                    x0_cell_pdos_idx = range(0, len(x0_pdos_idx))
                    x0_cell_fibs_idx = range(len(x0_pdos_idx), len(x0_idx))
                    cond_cell = np.zeros((x0.shape[0], len(self.cell_type)))
                    cond_cell[x0_cell_pdos_idx, 0] = 1
                    cond_cell[x0_cell_fibs_idx, 1] = 1

                    # one-hot treatment
                    if len(self.treatment) == 1:
                        cond_treat = torch.ones((x0.shape[0], 1)).detach().numpy()
                    else:
                        treat_idx = self.treatment.index(t)
                        cond_treat = torch.nn.functional.one_hot(
                            torch.tensor(treat_idx).long(), num_classes=len(self.treatment)
                        )
                        cond_treat = cond_treat.expand(x0.shape[0], -1).detach().numpy()

                    samples_tmp.append(
                        (
                            culture,
                            x0,
                            x1,
                            cond_cell,
                            cond_treat,
                            str(pdo_num),
                        )
                    )

                    patients.append(str(pdo_num))
                    cultures.append(culture)
                    targets.append(x1)
                    cell_conds.append(cond_cell)
                    treat_conds.append(cond_treat)
                    
            try:
                sources.append(x0)
            except NameError:
                pass  # x0 doesn't exist, skip

        self.num_samples = len(samples_tmp)
        print("{} {} data samples".format(self.num_samples, self.prefix))

        return samples_tmp, cultures, sources, targets, cell_conds, treat_conds, patients

    def pca_embed_samples(self, samples_tmp):
        samples = []
        for sample in samples_tmp:
            culture, x0, x1, cell_cond, treat_cond, patient = sample
            x0_pca = self.pca.transform(x0)
            x1_pca = self.pca.transform(x1)
            
            samples.append(
                (
                    culture,
                    x0_pca,
                    x1_pca,
                    x0,
                    x1,
                    cell_cond,
                    treat_cond,
                    patient,
                )
            )
            
        return samples

    def __filter_control__(self, split):
        split_lst = []
        for ls in split:
            if self.has_empty_element(ls):
                continue
            split_lst.append(ls)
        return split_lst

    def has_empty_element(self, nested_dict):
        for key, value in nested_dict.items():
            if isinstance(value, dict):
                if not value:
                    return (
                        True
                    )
                else:
                    if self.has_empty_element(value):
                        return True
        return False

    def __lst_exp__(self, idx):
        split_idx = {}
        count = 0
        for num, ls in enumerate(self.split):
            keyset = set(ls.keys())
            ctrl_key = list(keyset.intersection(self.control))
            if len(ctrl_key) == 0 or "0" not in ls[ctrl_key[0]]:
                continue
            for key, value in ls.items():
                for conc, ids in value.items():
                    count += 1
                    split_idx[count] = (num, key, conc)
        return split_idx

    def __len__(self):
        return len(self.samples)
    
    def get_eval_cells(self, batch, eval=False):
        # eval populations are capped at 5000 cells
        idx, culture, x0, x1, x1_full, cell_cond, treat_cond, patient = batch

        if len(x0.shape) < 3:
            x0 = x0[None, ...]
            x1 = x1[None, ...]
            x1_full = x1_full[None, ...] if self.pca is not None else x1_full
            cell_cond = cell_cond[None, ...]
            treat_cond = treat_cond[None, ...]
        
        if eval:
            if x0.shape[1] > 5000 or x1.shape[1] > 5000:
                return (
                    idx,
                    culture,
                    x0[:, :5000, :] if x0.shape[1] > 5000 else x0,
                    x1[:, :5000, :] if x1.shape[1] > 5000 else x1,
                    x1_full[:, :5000, :] if x1.shape[1] > 5000 and self.pca is not None else x1_full,
                    cell_cond[:, :5000, :] if x0.shape[1] > 5000 else cell_cond,
                    treat_cond[:, :5000, :] if x0.shape[1] > 5000 else treat_cond,
                    patient,
                )
            else:
                return idx, culture, x0, x1, x1_full, cell_cond, treat_cond, patient
    
    def unpack_batch(self, batch):
        if self.eval_mode:
            batch = self.get_eval_cells(batch, eval=self.eval_mode)
            
        idx, culture, x0, x1, x1_full, cell_cond, treat_cond, patient = batch
        
        # subsample cells for training
        if self.ivp_batch_size is not None:
            x0_ivp_idcs = self.rng.choice(
                np.arange(x0.shape[0]), size=self.ivp_batch_size, replace=False
            )
            x1_ivp_idcs = self.rng.choice(
                np.arange(x1.shape[0]), size=self.ivp_batch_size, replace=False
            )
            x0 = x0[x0_ivp_idcs, :]
            x1 = x1[x1_ivp_idcs, :]
            x1_full = x1_full[x1_ivp_idcs, :] if self.pca is not None else None
            cell_cond = cell_cond[x0_ivp_idcs, :]
            treat_cond = treat_cond[x0_ivp_idcs, :]
            return idx, culture, x0, x1, x1_full, cell_cond, treat_cond, patient
        else:
            x1_full = x1_full if self.pca is not None else None
            return idx, culture, x0, x1, x1_full, cell_cond, treat_cond, patient

    def __getitem__(self, idx):
        if self.pca is not None:
            culture, x0, x1, _, x1_full, cell_cond, treat_cond, patient = self.samples[idx]
            replica = [idx, culture, x0, x1, x1_full, cell_cond, treat_cond, patient]
            idx, culture, x0, x1, x1_full, cell_cond, treat_cond, patient = self.unpack_batch(replica)
            return (
                idx,
                culture,
                x0,
                x1,
                x1_full,
                cell_cond,
                treat_cond,
                patient,
            )
        else:
            culture, x0, x1, cell_cond, treat_cond, patient = self.samples[idx]
            replica = [idx, culture, x0, x1, None, cell_cond, treat_cond, patient]
            idx, culture, x0, x1, _, cell_cond, treat_cond, patient = self.unpack_batch(replica)
            return (
                idx,
                culture,
                x0,
                x1,
                torch.tensor(0),  # no x1_full without PCA
                cell_cond,
                treat_cond,
                patient,
            )


class filtered_trellis_dataset(Dataset):
    def __init__(
        self, 
        samples_list, 
        pca_model=None, 
        prefix="train", 
        ivp_batch_size=1024, 
        treatments=None,
        paired_samples=False,
        seed=42
    ):
        self.samples = samples_list
        self.pca = pca_model
        self.prefix = prefix
        self.ivp_batch_size = ivp_batch_size
        self.paired_samples = paired_samples
        self.rng = np.random.default_rng(seed)
        
        if treatments is None:
            self.treatment = ["O", "S", "VS", "L", "V", "F", "C", "SF", "CS", "CF", "CSF"]
        else:
            self.treatment = treatments

        self.eval_mode = (prefix != "train")
        
        self.train_eval_replicas = []
        
        if self.prefix == "train":
            # up to 100 replicas for train-set evaluation
            num_samples = len(self.samples)
            if num_samples >= 100:
                self.idcs_train_eval = self.rng.choice(
                    np.arange(num_samples), size=100, replace=False
                )
            else:
                self.idcs_train_eval = np.arange(num_samples)

            print(f"Constructing train_eval_replicas with {len(self.idcs_train_eval)} samples...")

            for i in self.idcs_train_eval:
                sample = self.samples[i]
                
                if self.pca is not None:
                    culture, x0_pca, x1_pca, x0, x1, cell_cond, treat_cond, patient = sample
                    # raw x1 is passed as x1_full when PCA is used
                    replica = [torch.tensor(i), (culture,), torch.tensor(x0[None, ...]), torch.tensor(x1[None, ...]), torch.tensor(x1[None, ...]), torch.tensor(cell_cond[None, ...]), torch.tensor(treat_cond[None, ...]), (patient,)]
                else: 
                    culture, x0, x1, cell_cond, treat_cond, patient = sample
                    replica = [torch.tensor(i), (culture,), torch.tensor(x0[None, ...]), torch.tensor(x1[None, ...]), None, torch.tensor(cell_cond[None, ...]), torch.tensor(treat_cond[None, ...]), (patient,)]
                
                self.train_eval_replicas.append(self.get_eval_cells(replica, eval=True))
        
        print(f"Initialized {prefix} dataset with {len(self.samples)} samples.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        if self.pca is not None:
            culture, x0_pca, x1_pca, x0, x1, cell_cond, treat_cond, patient = sample
            replica = [idx, culture, x0_pca, x1_pca, x1, cell_cond, treat_cond, patient]
        else:
            culture, x0, x1, cell_cond, treat_cond, patient = sample
            replica = [idx, culture, x0, x1, None, cell_cond, treat_cond, patient]

        idx, culture, x0_out, x1_out, x1_full_out, cell_cond, treat_cond, patient = self.unpack_batch(replica)

        if self.pca is None:
            x1_full_out = torch.tensor(0) 

        return (idx, culture, x0_out, x1_out, x1_full_out, cell_cond, treat_cond, patient)

    def unpack_batch(self, batch):
        if self.eval_mode:
            batch = self.get_eval_cells(batch, eval=True)
            
        idx, culture, x0, x1, x1_full, cell_cond, treat_cond, patient = batch
        
        if not isinstance(x0, torch.Tensor): x0 = torch.tensor(x0).float()
        if not isinstance(x1, torch.Tensor): x1 = torch.tensor(x1).float()
        if not isinstance(cell_cond, torch.Tensor): cell_cond = torch.tensor(cell_cond).float()
        if not isinstance(treat_cond, torch.Tensor): treat_cond = torch.tensor(treat_cond).float()
        if x1_full is not None and not isinstance(x1_full, torch.Tensor): x1_full = torch.tensor(x1_full).float()

        if not self.eval_mode and self.ivp_batch_size is not None:
            n_cells_0 = x0.shape[0]
            n_cells_1 = x1.shape[0]

            if self.paired_samples:
                # OT-paired data: same indices for x0 and x1
                replace = n_cells_0 < self.ivp_batch_size
                
                idcs = self.rng.choice(np.arange(n_cells_0), size=self.ivp_batch_size, replace=replace)
                
                x0 = x0[idcs, :]
                x1 = x1[idcs, :]
                
                if x1_full is not None: 
                    x1_full = x1_full[idcs, :]
                
                cell_cond = cell_cond[idcs, :]
                treat_cond = treat_cond[idcs, :]
            else:
                replace_0 = n_cells_0 < self.ivp_batch_size
                replace_1 = n_cells_1 < self.ivp_batch_size

                x0_idcs = self.rng.choice(np.arange(n_cells_0), size=self.ivp_batch_size, replace=replace_0)
                x1_idcs = self.rng.choice(np.arange(n_cells_1), size=self.ivp_batch_size, replace=replace_1)
                
                x0 = x0[x0_idcs, :]
                x1 = x1[x1_idcs, :]
                if x1_full is not None: x1_full = x1_full[x1_idcs, :]
                cell_cond = cell_cond[x0_idcs, :]
                treat_cond = treat_cond[x0_idcs, :]

        return idx, culture, x0, x1, x1_full, cell_cond, treat_cond, patient

    def get_eval_cells(self, batch, eval=False):
        idx, culture, x0, x1, x1_full, cell_cond, treat_cond, patient = batch
        
        if len(x0.shape) < 3:
            x0 = x0[None, ...]
            x1 = x1[None, ...]
            if x1_full is not None: x1_full = x1_full[None, ...]
            cell_cond = cell_cond[None, ...]
            treat_cond = treat_cond[None, ...]
        
        if eval:
            limit = 5000
            if x0.shape[1] > limit:
                x0 = x0[:, :limit, :]
                cell_cond = cell_cond[:, :limit, :]
                treat_cond = treat_cond[:, :limit, :]
            if x1.shape[1] > limit:
                x1 = x1[:, :limit, :]
                if x1_full is not None: x1_full = x1_full[:, :limit, :]
                
        return idx, culture, x0, x1, x1_full, cell_cond, treat_cond, patient


def custom_collate_fn(batch):
    """Custom collate function to handle variable length tensors and condition data."""
    idxs, cultures, x0s, x1s, x1_fulls, cell_conds, treat_conds, patients = zip(*batch)

    def resolve_shape(tensor):
        if tensor.ndim == 3 and tensor.shape[0] == 1:
            return tensor.shape[1], tensor.shape[2]
        elif tensor.ndim == 2:
            return tensor.shape
        else:
            raise ValueError(f"Unexpected tensor shape: {tensor.shape}")

    lengths_x0 = [resolve_shape(x0)[0] for x0 in x0s]
    lengths_x1 = [resolve_shape(x1)[0] for x1 in x1s]

    max_n = max(lengths_x0)
    max_m = max(lengths_x1)

    d0 = resolve_shape(x0s[0])[1]
    d1 = resolve_shape(x1s[0])[1]
    
    # x1_full is a real tensor only when PCA is used
    is_pca = (isinstance(x1_fulls[0], torch.Tensor) and x1_fulls[0].ndim > 0) or (isinstance(x1_fulls[0], np.ndarray) and x1_fulls[0].ndim > 0)
    
    if is_pca:
        d1_full = resolve_shape(x1_fulls[0])[1]
    else:
        d1_full = None

    x0_batch = torch.zeros((len(x0s), max_n, d0))
    x1_batch = torch.zeros((len(x1s), max_m, d1))
    
    if d1_full is not None:
        x1_full_batch = torch.zeros((len(x1_fulls), max_m, d1_full))
    else:
        x1_full_batch = torch.tensor(0)

    c_cell = resolve_shape(cell_conds[0])[1]
    cell_conds_batch = torch.zeros((len(cell_conds), max_n, c_cell))

    c_treat = resolve_shape(treat_conds[0])[1]
    treat_conds_batch = torch.zeros((len(treat_conds), max_n, c_treat))

    needs_padding_x0 = any(length != max_n for length in lengths_x0)
    needs_padding_x1 = any(length != max_m for length in lengths_x1)
    zero_pad_idx_x0 = torch.zeros(len(x0s), dtype=torch.long) if needs_padding_x0 else None
    zero_pad_idx_x1 = torch.zeros(len(x1s), dtype=torch.long) if needs_padding_x1 else None

    for i, (x0, x1, x1_full, cell_cond, treat_cond) in enumerate(zip(x0s, x1s, x1_fulls, cell_conds, treat_conds)):
        # [1, N, D] -> [N, D]
        if x0.ndim == 3 and x0.shape[0] == 1: x0 = x0.squeeze(0)
        if x1.ndim == 3 and x1.shape[0] == 1: x1 = x1.squeeze(0)
        if cell_cond.ndim == 3 and cell_cond.shape[0] == 1: cell_cond = cell_cond.squeeze(0)
        if treat_cond.ndim == 3 and treat_cond.shape[0] == 1: treat_cond = treat_cond.squeeze(0)

        x0_batch[i, :x0.shape[0], :] = x0 if isinstance(x0, torch.Tensor) else torch.tensor(x0)
        x1_batch[i, :x1.shape[0], :] = x1 if isinstance(x1, torch.Tensor) else torch.tensor(x1)
        
        cell_conds_batch[i, :cell_cond.shape[0], :] = cell_cond if isinstance(cell_cond, torch.Tensor) else torch.tensor(cell_cond)
        treat_conds_batch[i, :treat_cond.shape[0], :] = treat_cond if isinstance(treat_cond, torch.Tensor) else torch.tensor(treat_cond)

        if d1_full is not None:
            if x1_full.ndim == 3 and x1_full.shape[0] == 1: x1_full = x1_full.squeeze(0)
            x1_full_batch[i, :x1_full.shape[0], :] = x1_full if isinstance(x1_full, torch.Tensor) else torch.tensor(x1_full)

        if needs_padding_x0:
            zero_pad_idx_x0[i] = x0.shape[0]
        if needs_padding_x1:
            zero_pad_idx_x1[i] = x1.shape[0]

    idxs = torch.tensor(idxs)

    if needs_padding_x0 or needs_padding_x1:
        return idxs, cultures, x0_batch, x1_batch, x1_full_batch, cell_conds_batch, treat_conds_batch, zero_pad_idx_x0, zero_pad_idx_x1, patients
    else:
        return idxs, cultures, x0_batch, x1_batch, x1_full_batch, cell_conds_batch, treat_conds_batch, patients


class TrellisDatamodule(pl.LightningDataModule):
    def __init__(
        self,
        batch_size=1,
        ivp_batch_size=1024,
        split="patients",  # ["replicas-1", "replicas-2", "pdo21", "pdo27", "pdo75"]
        plot_pca=False,
        marker_cols=None,  # defaults to src/conf/datamodule/trellis_marker_col.yaml
        data_dir=None,  # defaults to <repo>/data
        control=set(["DMSO", "AH", "H2O"]),
        treatment=["O", "S", "VS", "L", "V", "F", "C", "SF", "CS", "CF", "CSF"],
        culture=["PDO", "PDOF", "F"],
        cell_type=["PDOs", "Fibs"],
        name="trellis",
        num_components=None,
        use_small_exp_num=False,
        save_embeddings=False,
        filtered_ed_dataset=False,  # if True, use filtered_trellis_dataset
        paired_samples=False,
        select_markers=True,
        seed=0,
    ):
        super().__init__()

        if marker_cols is None:
            marker_cols = str(REPO_ROOT / "src" / "conf" / "datamodule" / "trellis_marker_col.yaml")
        if data_dir is None:
            data_dir = str(REPO_ROOT / "data")

        self.batch_size = batch_size
        self.ivp_batch_size = ivp_batch_size
        self.save_embeddings = save_embeddings
        self.split = split
        self.filtered_ed_dataset = filtered_ed_dataset
        self.paired_samples = paired_samples
        
        assert split in ["replicas-1", "replicas-2", "pdo21", "pdo27", "pdo75"], "split not recognized"
        if split == "replicas-1":
            raise NotImplementedError("replicas-1 split data not in path")
            self.split_source = (
                "data/data_splits_replicas_1.pickle"
            )
            data_path = "data/trellis_replicas_1_normalized.npy"
        elif split == "replicas-2":
            raise NotImplementedError("replicas-2 split data not in path")
            self.split_source = (
                "data/data_splits_replicas_2.pickle"
            )
            data_path = "data/trellis_replicas_2_normalized.npy"
        elif split in ["pdo21", "pdo27", "pdo75"]:
            self.split_source = os.path.join(data_dir, f"split_patient_test_{split}.pickle")
            data_path = os.path.join(data_dir, f"trellis_patients_{split}_normalized.npy")
        else:
            raise ValueError("split not recognized")
        
        self.cell_type = cell_type
        self.name = name
        self.num_components = num_components
        self.use_small_exp_num = use_small_exp_num
        self.seed = seed
        with open(self.split_source, "rb") as handle:
            self.data_splits = pickle.load(handle)

        self.marker_cols = list(
            yml.safe_load(open(marker_cols))["marker"]
        )
        print("markers:", self.marker_cols)



        if select_markers:
            top_5_markers = [
                "pHistone_H2A", "CK18", "Pan_CK", "pP120_catenin", "IdU", 
            ]
            marker_cols_to_drop = [col for col in self.marker_cols if col not in top_5_markers]
        else:
            marker_cols_to_drop = []

        print("\n Dropping markers:", marker_cols_to_drop)
        
        drop_indices = []
        for col in marker_cols_to_drop:
            if col in self.marker_cols:
                drop_indices.append(self.marker_cols.index(col))
        

        keep_indices = [i for i in range(len(self.marker_cols)) if i not in drop_indices]
        
        self.marker_cols = [self.marker_cols[i] for i in keep_indices]
        print(f"Markers after drop ({len(self.marker_cols)}):", self.marker_cols)

        self.input_dim = len(self.marker_cols)

        
        self.control = control
        self.treatment = treatment
        self.treatment_test = self.treatment
        self.cell_type = cell_type
        self.culture = culture
    
        if self.filtered_ed_dataset:
            PATH = os.path.join(data_dir, "")
            if self.paired_samples:
                
                PICKLE_PATH = PATH + f"trellis_44d_filtered_OT_w_5PCs_paired_data_{self.split}_thresh_0.1.pkl"
            else:
                PICKLE_PATH = PATH + f"trellis_44d_ed_filtered_data_{self.split}_thresh_0.1.pkl"

            print(f"Loading data from {PICKLE_PATH}...")
            with open(PICKLE_PATH, "rb") as f:
                data_dict = pickle.load(f)

            raw_samples = data_dict["train_samples"]
            print(f"Loaded {len(raw_samples)} raw samples. Filtering features...")

            # keep only the selected markers
            all_train_samples = []
            
            for i, sample in enumerate(raw_samples):


                if len(sample) == 8: 
                    culture, _, _, x0, x1, cell_cond, treat_cond, patient = sample
                else: 
                    culture, x0, x1, cell_cond, treat_cond, patient = sample
                    
                x0_filtered = x0[:, keep_indices]
                x1_filtered = x1[:, keep_indices]

                new_sample = (culture, x0_filtered, x1_filtered, cell_cond, treat_cond, patient)
                all_train_samples.append(new_sample)
                
                if i == 0:
                    print(f"Feature filtering check: Old shape {x0.shape} -> New shape {x0_filtered.shape}")

            pca_model = None 

            # hold out VAL_PER_PDO replicas per PDO for validation
            VAL_PER_PDO = 1
            print(f"Splitting validation set (holding out {VAL_PER_PDO} per PDO)...")

            pdo_map = defaultdict(list)
            for i, sample in enumerate(all_train_samples):
                patient_id = sample[-1]  
                pdo_map[patient_id].append(i)

            
            val_indices = []
            rng = np.random.default_rng(42)

            for pdo, indices in pdo_map.items():
                if len(indices) <= VAL_PER_PDO:
                    if len(indices) > 1:
                        chosen = rng.choice(indices, size=1, replace=False)
                        val_indices.extend(chosen)
                else:
                    chosen = rng.choice(indices, size=VAL_PER_PDO, replace=False)
                    val_indices.extend(chosen)

            val_indices_set = set(val_indices)
            
            final_train_list = [s for i, s in enumerate(all_train_samples) if i not in val_indices_set]
            final_val_list   = [s for i, s in enumerate(all_train_samples) if i in val_indices_set]

            print(f"Split Complete: {len(final_train_list)} Train, {len(final_val_list)} Validation.")

            self.train_dataset = filtered_trellis_dataset(
                samples_list=final_train_list, 
                pca_model=pca_model, 
                prefix="train", 
                ivp_batch_size=self.ivp_batch_size,
                treatments=self.treatment,
                paired_samples=self.paired_samples,
            )
            self.num_train_replica = len(self.train_dataset.samples)
            self.pca_for_plot = self.train_dataset.pca_for_plot if plot_pca else None

            self.val_dataset = filtered_trellis_dataset(
                samples_list=final_val_list, 
                pca_model=pca_model, 
                prefix="val", 
                ivp_batch_size=None, 
                treatments=self.treatment,
                paired_samples=self.paired_samples,
            )
            self.num_val_replica = len(self.val_dataset.samples)


            raw_test_samples = data_dict["test_samples"]

            all_test_samples = []
            for i, sample in enumerate(raw_test_samples):
                t, x0, x1, cond, extra, patient_id = sample
                
                x0_filtered = x0[:, keep_indices]
                x1_filtered = x1[:, keep_indices]
                
                new_sample = (t, x0_filtered, x1_filtered, cond, extra, patient_id)
                all_test_samples.append(new_sample)

                if i == 0:
                    print(f"Test Filter Check: {x0.shape} -> {x0_filtered.shape}")

            self.test_dataset = filtered_trellis_dataset(
                samples_list=all_test_samples, 
                pca_model=pca_model,
                prefix="test",        
                ivp_batch_size=None,
                treatments=self.treatment,
                paired_samples=False,
            )
            self.num_test_replica = len(self.test_dataset.samples)

            print("\n")
            print(f"Filtered datasets loaded for {self.split}:")
            print("Train dataset length:", len(self.train_dataset))
            if len(self.val_dataset) > 0:
                print("Val dataset length:", len(self.val_dataset))
            print("Test dataset length:", len(self.test_dataset))
            print("\n")

        else:
            self.data = np.load(data_path)
            self.data = self.data[:, keep_indices]

            self.train_dataset = trellis_dataset(
                split=self.data_splits["train"],
                data=self.data,
                ivp_batch_size=self.ivp_batch_size,
                plot_pca=plot_pca,
                num_components=self.num_components,
                use_small_exp_num=self.use_small_exp_num,
                control=self.control,
                treatment=self.treatment,
                culture=self.culture,
                cell_type=self.cell_type,
                prefix="train",
                split_name=self.split,
                seed=self.seed,
            )
            self.num_train_replica = self.train_dataset.num_samples
            self.pca_for_plot = self.train_dataset.pca_for_plot if plot_pca else None

            if "val" not in list(self.data_splits.keys()):
                print("No validation set in this split")
                self.val_dataset = []
                self.num_val_replica = 0
            else:
                self.val_dataset = trellis_dataset(
                    split=self.data_splits["val"],
                    data=self.data,
                    num_components=self.num_components,
                    use_small_exp_num=self.use_small_exp_num,
                    control=self.control,
                    treatment=self.treatment,
                    culture=self.culture,
                    cell_type=self.cell_type,  
                    prefix="val",
                    split_name=self.split,
                    pca=self.train_dataset.pca if self.num_components is not None else None,
                    seed=self.seed,
                )
                self.num_val_replica = self.val_dataset.num_samples

            self.test_dataset = trellis_dataset(
                split=self.data_splits["test"],
                data=self.data,
                num_components=self.num_components,
                use_small_exp_num=self.use_small_exp_num,
                control=self.control,
                treatment=self.treatment,
                culture=self.culture,
                cell_type=self.cell_type,  
                prefix="test",
                split_name=self.split,
                pca=self.train_dataset.pca if self.num_components is not None else None,
                seed=self.seed,
            )
            self.num_test_replica = self.test_dataset.num_samples
        
        print("DataModule initialized")
        
        if save_embeddings: 
            self.data_for_embed_save = defaultdict(lambda: 
                    {
                    'source': [], 
                    'cell_cond': [], 
                    'culture': [], 
                    'treatment': [],
                    'target': [],
                    'predicted': [],
                    'embed': []
                    },
                )
            
            for i, (culture, x0, x1, cell_cond, treat_cond, patient) in enumerate(self.train_dataset.samples):
                if x0.shape[0] > 5000 or x1.shape[0] > 5000:
                    num_source_cells = x0.shape[0]
                    x0 = x0[:5000] if num_source_cells > 5000 else x0
                    cell_cond = cell_cond[:5000] if num_source_cells > 5000 else cell_cond
                    treat_cond = treat_cond[:5000] if num_source_cells > 5000 else treat_cond
                self.data_for_embed_save[patient]['source'].append(x0)
                self.data_for_embed_save[patient]['cell_cond'].append(cell_cond)
                self.data_for_embed_save[patient]['culture'].append(culture)
                
            for i, (culture, x0, x1, cell_cond, treat_cond, patient) in enumerate(self.test_dataset.samples):
                if x0.shape[0] > 5000 or x1.shape[0] > 5000:
                    num_source_cells = x0.shape[0]
                    x0 = x0[:5000] if num_source_cells > 5000 else x0
                    cell_cond = cell_cond[:5000] if num_source_cells > 5000 else cell_cond
                    treat_cond = treat_cond[:5000] if num_source_cells > 5000 else treat_cond
                self.data_for_embed_save[patient]['source'].append(x0)
                self.data_for_embed_save[patient]['cell_cond'].append(cell_cond)
                self.data_for_embed_save[patient]['culture'].append(culture)
        else:
            self.data_for_embed_save = None

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=4,
            shuffle=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=1,
            num_workers=4,
            shuffle=False,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=1,
            num_workers=4,
            shuffle=False,
        )
    
    @property
    def dims(self):
        return {
            "input_dim": self.input_dim,
            "conds": len(self.treatment) + len(self.cell_type),
        }
    