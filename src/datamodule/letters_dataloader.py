"""Datamodule for the synthetic letters dataset."""

import numpy as np
import torch
import pytorch_lightning as pl
import ot as pot
from torch.utils.data import DataLoader, Dataset
from PIL import Image, ImageDraw, ImageFont
from functools import partial

from pathlib import Path

current_directory = Path(__file__).absolute().parent
parent_parent_directory = current_directory.parent.parent

class letters_replica_batch_dataset(Dataset):
    def __init__(
        self,
        noise_scale=0.05,
        source_noise_scale=0.5,
        num_rotations=10,
        char_sample_count=None,
        source_char_sample_count=None,
        target_char_sample_count=None,
        ivp_batch_size=None,
        conditional=False,
        coupling_setting="mini-batch-ot", # ['ideal', 'pre-computed', 'mini-batch-ot', 'ind']
        letters_system="diffusion", # or 'kernel_interaction'
        seed=0,
        mode="train",
    ) -> None:

        self.noise_scale = noise_scale
        self.source_noise_scale = source_noise_scale
        self.num_rotations = num_rotations
        self.char_sample_count = char_sample_count
        self.source_char_sample_count = source_char_sample_count
        self.target_char_sample_count = target_char_sample_count
        self.ivp_batch_size = ivp_batch_size
        self.conditional = conditional
        self.coupling_setting = coupling_setting
        self.letters_system = letters_system
        self.seed = seed

        for name, value in [
            ("char_sample_count", self.char_sample_count),
            ("source_char_sample_count", self.source_char_sample_count),
            ("target_char_sample_count", self.target_char_sample_count),
        ]:
            if value is not None and (not isinstance(value, int) or value <= 0):
                raise ValueError(f"{name} must be a positive integer or None")

        if num_rotations == 10:
            self.idcs_train = [2, 11, 23, 31, 45, 52, 61, 72, 83, 94]
        else:
            list_idcs = np.linspace(0, 23*num_rotations, 10).tolist()
            self.idcs_train = [int(x) for x in list_idcs]
        self.train_eval_letters = []
        
        assert mode in [
            "train",
            "val",
            "test",
        ], "Invalid mode. Must be either 'train' or 'val' or 'test'" 
        self.mode = mode
        
        self.alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        
        if self.conditional:
            self.num_train_conditions = (len(self.alphabet) - 2) * self.num_rotations
            self.num_val_conditions = 10
            self.num_test_conditions = 10
            self.num_conditions = self.num_train_conditions + self.num_val_conditions + self.num_test_conditions
        
        if self.letters_system == "diffusion":
            self.samples = self.get_denoising_samples(mode, num_rotations=num_rotations, seed=seed)
        else:
            self.samples = self.get_mckean_vlasov_samples(mode, num_rotations=num_rotations, seed=seed, system=self.letters_system)
        self.num_samples = len(self.samples)
        
        if mode == "train":
            for idc in self.idcs_train:
                if self.conditional:
                    x0, x1, conds = self.samples[idc]
                    self.train_eval_letters.append(
                        (None, x0.unsqueeze(0).cuda(), x1.unsqueeze(0).cuda(), conds.unsqueeze(0).cuda())
                    )
                else:
                    x0, x1 = self.samples[idc]
                    self.train_eval_letters.append(
                        (None, x0.unsqueeze(0).cuda(), x1.unsqueeze(0).cuda())
                    )

    def _resolve_char_sample_count(self, which):
        if which == "source":
            return (
                self.source_char_sample_count
                if self.source_char_sample_count is not None
                else self.char_sample_count
            )
        if which == "target":
            return (
                self.target_char_sample_count
                if self.target_char_sample_count is not None
                else self.char_sample_count
            )
        raise ValueError(f"Unknown measure type: {which}")

    def _resample_points(self, samples, sample_count):
        if sample_count is None:
            return samples
        if sample_count <= samples.shape[0]:
            select_idx = np.random.choice(samples.shape[0], size=sample_count, replace=False)
        else:
            select_idx = np.random.choice(samples.shape[0], size=sample_count, replace=True)
        return samples[select_idx]

    def char_sampler(self, char, font_size=100, rotation=0.0, sample_count=None):
        # generate samples from a character
        font = ImageFont.truetype(str(parent_parent_directory)+"/arial.ttf", font_size)
        image_size = 2*font_size
        img = Image.new('L', (image_size, image_size), color = 0)
        d = ImageDraw.Draw(img)
        d.text((0,0), char, fill=(255), font=font)

        img = np.array(img)

        img = np.flipud(img)

        # extract samples
        grid = np.indices(img.shape).T
        mask = img > 0
        samples = grid[mask]

        samples = self._resample_points(samples, sample_count)

        samples = torch.from_numpy(samples).float()

        min_vals = samples.min(axis=0).values
        max_vals = samples.max(axis=0).values
        range_vals = max_vals - min_vals
        samples = (samples - min_vals) / range_vals
        ratio = range_vals[0] / range_vals[1]

        samples = samples * 2 - 1
        samples *= 3.

        if ratio.item() < 1.:
            samples[:, 0] *= ratio
        else:
            samples[:, 1] /= ratio

        samples = samples + self.noise_scale*torch.randn_like(samples)

        samples = samples.cuda()

        M = torch.tensor([
            [np.cos(rotation), -np.sin(rotation)],
            [np.sin(rotation), np.cos(rotation)]
        ], device=samples.device, dtype=samples.dtype)
        samples = samples @ M.T

        return samples

    def apply_mckean_vlasov_process(self, samples, num_steps=50, dt=0.05, interaction_strength=5.0, noise_scale=0.1, process_type='attractive_repulsive'):
        """Simulate McKean-Vlasov particle dynamics starting from `samples` ([N, 2])."""
        current = samples.clone()
        
        for step in range(num_steps):
            if process_type == 'kernel_interaction':
                # Gaussian kernel interaction
                dists = torch.cdist(current.unsqueeze(0), current.unsqueeze(0)).squeeze(0)
                kernel = torch.exp(-dists**2 / (2 * 0.75**2))
                kernel = kernel / kernel.sum(dim=1, keepdim=True)
                
                target_pos = kernel @ current

                # repulsion from the kernel-weighted mean
                interaction_strength = 0.3
                drift = interaction_strength * (current - target_pos)
                
                noise_scale = 0.001
                noise = noise_scale * torch.randn_like(current) * np.sqrt(dt)
                current = current + drift * dt + noise
        
        return current
    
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
    
    def select_coupling_setting(self, source_samples, target_samples, mode):
        if mode == 'train':
            if self.coupling_setting == "ideal":
                return source_samples, target_samples
            
            elif self.coupling_setting == "mini-batch-ot" or self.coupling_setting == "ind":
                target_samples = target_samples[torch.randperm(target_samples.size(0))]
                source_samples = source_samples[torch.randperm(source_samples.size(0))]
                return source_samples, target_samples
            
            elif self.coupling_setting == "pre-computed": 
                target_samples = target_samples[torch.randperm(target_samples.size(0))]
                source_samples = source_samples[torch.randperm(source_samples.size(0))]
                source_samples, target_samples = self.sample_ot(source_samples, target_samples)
                return source_samples, target_samples
                
            else:
                raise ValueError("self.couplings not a valid selection! Pick: ['ideal', 'pre-computed', 'mini-batch-ot', 'ind']")
        
        else:
            if self.coupling_setting == "ideal":
                return source_samples, target_samples
            
            elif self.coupling_setting == "mini-batch-ot" or self.coupling_setting == "ind" or self.coupling_setting == "pre-computed":
                target_samples = target_samples[torch.randperm(target_samples.size(0))]
                source_samples = source_samples[torch.randperm(source_samples.size(0))]
                return source_samples, target_samples
                
            else:
                raise ValueError("self.couplings not a valid selection! Pick: ['ideal', 'pre-computed', 'mini-batch-ot', 'ind']")
            
            
    def get_mckean_vlasov_samples(self, mode='train', num_rotations=10, seed=0, system='attractive_repulsive'):
        torch.manual_seed(seed)
        np.random.seed(seed)

        samples = []
        if mode == 'train':
            if self.conditional:
                cond = 0
            for target in self.alphabet:
                if target != "Y" and target != "X":
                    for i in range(num_rotations):
                        rotation = 2.0 * torch.pi * torch.rand(1)
                        target_sample_count = self._resolve_char_sample_count("target")
                        source_sample_count = self._resolve_char_sample_count("source")
                        target_samples = self.char_sampler(
                            target, rotation=rotation.item(), sample_count=target_sample_count
                        )
                        source_samples = self.apply_mckean_vlasov_process(
                            target_samples,
                            num_steps=100,
                            process_type=system,
                        )
                        source_samples = self._resample_points(source_samples, source_sample_count)
                        source_samples, target_samples = self.select_coupling_setting(source_samples, target_samples, mode)
                        if not self.conditional:
                            samples.append((source_samples.cpu(), target_samples.cpu()))
                        else:
                            condition = torch.zeros(
                                (source_samples.shape[0], self.num_conditions)
                            )
                            condition[:, cond] = 1
                            samples.append(
                                (source_samples.cpu(), target_samples.cpu(), condition.cpu())
                            )
                            cond += 1
        elif mode == 'val':
            target = "X"
            if self.conditional:
                cond = self.num_train_conditions
            for i in range(10):
                rotation = 2.0 * torch.pi * torch.rand(1)
                target_sample_count = self._resolve_char_sample_count("target")
                source_sample_count = self._resolve_char_sample_count("source")
                target_samples = self.char_sampler(target, rotation=rotation.item(), sample_count=target_sample_count)
                source_samples = self.apply_mckean_vlasov_process(
                        target_samples,
                        num_steps=100,
                        process_type=system,
                    )
                source_samples = self._resample_points(source_samples, source_sample_count)
                source_samples, target_samples = self.select_coupling_setting(source_samples, target_samples, mode)
                if not self.conditional:
                    samples.append(
                        (source_samples.cpu(), target_samples.cpu())
                    )
                else:
                    condition = torch.zeros((source_samples.shape[0], self.num_conditions))
                    condition[:, cond] = 1
                    samples.append(
                        (source_samples.cpu(), target_samples.cpu(), condition.cpu())
                    )
                    cond += 1
        elif mode == "test":
            target = "Y"
            if self.conditional:
                cond = self.num_train_conditions + self.num_val_conditions
            for i in range(10):
                rotation = 2.0 * torch.pi * torch.rand(1)
                target_sample_count = self._resolve_char_sample_count("target")
                source_sample_count = self._resolve_char_sample_count("source")
                target_samples = self.char_sampler(target, rotation=rotation.item(), sample_count=target_sample_count)
                source_samples = self.apply_mckean_vlasov_process(
                        target_samples,
                        num_steps=100,
                        process_type=system,
                    )
                source_samples = self._resample_points(source_samples, source_sample_count)
                source_samples, target_samples = self.select_coupling_setting(source_samples, target_samples, mode)
                if not self.conditional:
                    samples.append(
                        (source_samples.cpu(), target_samples.cpu())
                    )
                else:
                    condition = torch.zeros((source_samples.shape[0], self.num_conditions))
                    condition[:, cond] = 1
                    samples.append(
                        (source_samples.cpu(), target_samples.cpu(), condition.cpu())
                    )
                    cond += 1
        else:
            raise ValueError('Invalid mode')

        return samples

    def get_denoising_samples(self, mode='train', num_rotations=10, seed=0):
        torch.manual_seed(seed)
        np.random.seed(seed)

        samples = []
        if mode == 'train':
            if self.conditional:
                cond = 0
            for target in self.alphabet:
                if target != "Y" and target != "X":
                    for i in range(num_rotations):
                        rotation = 2.0 * torch.pi * torch.rand(1)
                        target_sample_count = self._resolve_char_sample_count("target")
                        source_sample_count = self._resolve_char_sample_count("source")
                        target_samples = self.char_sampler(
                            target, rotation=rotation.item(), sample_count=target_sample_count
                        )
                        source_samples = (
                            target_samples
                            + self.source_noise_scale * torch.randn_like(target_samples)
                        )
                        source_samples = self._resample_points(source_samples, source_sample_count)
                        source_samples, target_samples = self.select_coupling_setting(source_samples, target_samples, mode)
                        if not self.conditional:
                            samples.append((source_samples.cpu(), target_samples.cpu()))
                        else:
                            condition = torch.zeros(
                                (source_samples.shape[0], self.num_conditions)
                            )
                            condition[:, cond] = 1
                            samples.append(
                                (source_samples.cpu(), target_samples.cpu(), condition.cpu())
                            )
                            cond += 1
        elif mode == 'val':
            target = "X"
            if self.conditional:
                cond = self.num_train_conditions
            for i in range(10):
                rotation = 2.0 * torch.pi * torch.rand(1)
                target_sample_count = self._resolve_char_sample_count("target")
                source_sample_count = self._resolve_char_sample_count("source")
                target_samples = self.char_sampler(target, rotation=rotation.item(), sample_count=target_sample_count)
                source_samples = (
                    target_samples + self.source_noise_scale * torch.randn_like(target_samples)
                )
                source_samples = self._resample_points(source_samples, source_sample_count)
                source_samples, target_samples = self.select_coupling_setting(source_samples, target_samples, mode)
                if not self.conditional:
                    samples.append(
                        (source_samples.cpu(), target_samples.cpu())
                    )
                else:
                    condition = torch.zeros((source_samples.shape[0], self.num_conditions))
                    condition[:, cond] = 1
                    samples.append(
                        (source_samples.cpu(), target_samples.cpu(), condition.cpu())
                    )
                    cond += 1
        elif mode == "test":
            target = "Y"
            if self.conditional:
                cond = self.num_train_conditions + self.num_val_conditions
            for i in range(10):
                rotation = 2.0 * torch.pi * torch.rand(1)
                target_sample_count = self._resolve_char_sample_count("target")
                source_sample_count = self._resolve_char_sample_count("source")
                target_samples = self.char_sampler(target, rotation=rotation.item(), sample_count=target_sample_count)
                source_samples = (
                    target_samples + self.source_noise_scale * torch.randn_like(target_samples)
                )
                source_samples = self._resample_points(source_samples, source_sample_count)
                source_samples, target_samples = self.select_coupling_setting(source_samples, target_samples, mode)
                if not self.conditional:
                    samples.append(
                        (source_samples.cpu(), target_samples.cpu())
                    )
                else:
                    condition = torch.zeros((source_samples.shape[0], self.num_conditions))
                    condition[:, cond] = 1
                    samples.append(
                        (source_samples.cpu(), target_samples.cpu(), condition.cpu())
                    )
                    cond += 1
        else:
            raise ValueError('Invalid mode')

        return samples

    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        if self.conditional:
            source, target, cond = self.samples[idx]
            if self.ivp_batch_size is not None:
                if self.mode == "val" or self.mode == "test":
                    return idx, source, target, cond
                ivp_idx = np.random.choice(
                    np.arange(source.shape[0]), size=self.ivp_batch_size, replace=False
                )
                return idx, source[ivp_idx], target[ivp_idx], cond[ivp_idx]
            return idx, source, target, cond  
        else:
            source, target = self.samples[idx]
            if self.ivp_batch_size is not None:
                if self.mode == "val" or self.mode == "test":
                    return idx, source, target
                ivp_idx = np.random.choice(
                    np.arange(source.shape[0]), size=self.ivp_batch_size, replace=False
                )
                return idx, source[ivp_idx], target[ivp_idx]
            return idx, source, target 


def custom_collate_fn(batch, include_cond=False):
    """Stack point sets into a batch, zero-padding to the largest set.
    Padded batches are not supported during training."""
    if include_cond:
        idxs, x0s, x1s, conds = zip(*batch)
    else:
        idxs, x0s, x1s = zip(*batch)
        conds = None

    lengths_x0 = [x0.shape[0] for x0 in x0s]
    lengths_x1 = [x1.shape[0] for x1 in x1s]

    max_n = max(lengths_x0)
    max_m = max(lengths_x1)

    d = x0s[0].shape[-1]

    needs_padding_x0 = any(length != max_n for length in lengths_x0)
    needs_padding_x1 = any(length != max_m for length in lengths_x1)

    x0_batch = torch.zeros((len(x0s), max_n, d))
    x1_batch = torch.zeros((len(x1s), max_m, d))

    if needs_padding_x0:
        zero_pad_idx_x0 = torch.zeros(len(x0s), dtype=torch.long)
    if needs_padding_x1:
        zero_pad_idx_x1 = torch.zeros(len(x1s), dtype=torch.long)

    for i, (x0, x1) in enumerate(zip(x0s, x1s)):
        x0_batch[i, : x0.shape[0], :] = x0
        x1_batch[i, : x1.shape[0], :] = x1
        if needs_padding_x0:
            zero_pad_idx_x0[i] = x0.shape[0]
        if needs_padding_x1:
            zero_pad_idx_x1[i] = x1.shape[0]

    idxs = torch.tensor(idxs)
    
    if include_cond:
        c = conds[0].shape[1]
        conds_batch = torch.zeros((len(conds), max_n, c))
        
        if needs_padding_x0:
            zero_pad_idx_cond = torch.zeros(len(conds), dtype=torch.long)

        for i, cond in enumerate(conds):
            conds_batch[i, : cond.shape[0], :] = cond
            if needs_padding_x0:
                zero_pad_idx_cond[i] = cond.shape[0]

    if needs_padding_x0 or needs_padding_x1:
        if include_cond:
            return idxs, x0_batch, x1_batch, conds_batch, zero_pad_idx_x0, zero_pad_idx_x1
        else:
            return idxs, x0_batch, x1_batch, zero_pad_idx_x0, zero_pad_idx_x1
    else:
        if include_cond:
            return idxs, x0_batch, x1_batch, conds_batch
        else:
            return idxs, x0_batch, x1_batch


class LettersBatchDatamodule(pl.LightningDataModule):
    def __init__(
        self,
        batch_size=256,
        ivp_batch_size=None,
        noise_scale=0.05,
        source_noise_scale=0.5,
        num_rotations=10,
        char_sample_count=None,
        source_char_sample_count=None,
        target_char_sample_count=None,
        conditional=False,
        coupling_setting="mini-batch-ot", # ['ideal', 'pre-computed', 'mini-batch-ot', 'ind']
        letters_system="diffusion", 
        seed=0,
        shuffle=None,
    ) -> None:
        super().__init__()
        self.batch_size = batch_size
        self.ivp_batch_size = ivp_batch_size
        self.noise_scale = noise_scale
        self.source_noise_scale = source_noise_scale
        self.num_rotations = num_rotations
        self.char_sample_count = char_sample_count
        self.source_char_sample_count = source_char_sample_count
        self.target_char_sample_count = target_char_sample_count
        self.conditional = conditional
        self.coupling_setting = coupling_setting
        self.letters_system = letters_system
        self.seed = seed
        self.shuffle = shuffle

        self.save_hyperparameters(logger=True)

        assert letters_system in ['diffusion', 'kernel_interaction']

        if letters_system in ['diffusion', 'kernel_interaction']:
            letters_dataset_opt = partial(letters_replica_batch_dataset, letters_system=letters_system)
        else:
            raise ValueError('Invalid letters_system option!')

        self.train_dataset = letters_dataset_opt(
            mode="train",
            noise_scale=self.noise_scale,
            source_noise_scale=self.source_noise_scale,
            num_rotations=self.num_rotations,
            char_sample_count=self.char_sample_count,
            source_char_sample_count=self.source_char_sample_count,
            target_char_sample_count=self.target_char_sample_count,
            ivp_batch_size=self.ivp_batch_size,
            conditional=self.conditional,
            coupling_setting=self.coupling_setting,
            seed=self.seed,
        )

        self.val_dataset = letters_dataset_opt(
            mode="val",
            noise_scale=self.noise_scale,
            source_noise_scale=self.source_noise_scale,
            num_rotations=self.num_rotations,
            char_sample_count=self.char_sample_count,
            source_char_sample_count=self.source_char_sample_count,
            target_char_sample_count=self.target_char_sample_count,
            ivp_batch_size=self.ivp_batch_size,
            conditional=self.conditional,
            coupling_setting=self.coupling_setting,
            seed=self.seed,
        )

        self.test_dataset = letters_dataset_opt(
            mode="test",
            noise_scale=self.noise_scale,
            source_noise_scale=self.source_noise_scale,
            num_rotations=self.num_rotations,
            char_sample_count=self.char_sample_count,
            source_char_sample_count=self.source_char_sample_count,
            target_char_sample_count=self.target_char_sample_count,
            ivp_batch_size=self.ivp_batch_size,
            conditional=self.conditional,
            coupling_setting=self.coupling_setting,
            seed=self.seed,
        )

    def train_dataloader(self):
        return DataLoader(
            dataset=self.train_dataset,
            batch_size=self.batch_size,
            shuffle=self.shuffle,  # False for testing_pipeline
            num_workers=4,
            pin_memory=True,
            collate_fn=lambda batch: custom_collate_fn(batch, include_cond=self.conditional),
        )

    def val_dataloader(self):
        return DataLoader(
            dataset=self.val_dataset,
            batch_size=10,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            collate_fn=lambda batch: custom_collate_fn(batch, include_cond=self.conditional),
        )

    def test_dataloader(self):
        return DataLoader(
            dataset=self.test_dataset,
            batch_size=10,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            collate_fn=lambda batch: custom_collate_fn(batch, include_cond=self.conditional),
        )