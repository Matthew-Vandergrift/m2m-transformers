from typing import List

from pytorch_lightning import Callback, Trainer, seed_everything
from pytorch_lightning.loggers import Logger

import torch
import os
import hydra
from omegaconf import DictConfig, ListConfig
from hydra.utils import instantiate

from src import utils

log = utils.get_logger(__name__)

torch.serialization.add_safe_globals([ListConfig, DictConfig])

def train(cfg: DictConfig):
    """Train the model described by `cfg`, then test it if `cfg.test` is set."""
    if cfg.get("seed"):
        seed_everything(cfg.seed, workers=True)

    print("cfg.datamodule: ", cfg.datamodule)
    datamodule = instantiate(cfg.datamodule)

    if (
        cfg.datamodule._target_ == "src.datamodule.letters_dataloader.LettersDatamodule"
        or cfg.datamodule._target_ == "src.datamodule.letters_dataloader.LettersBatchDatamodule"
    ):
        if cfg.datamodule.conditional:
            model = instantiate(
                cfg.model,
                datamodule.train_dataset.train_eval_letters,
                num_conditions=datamodule.train_dataset.num_conditions,
            )
        else:
            model = instantiate(
                cfg.model,
                datamodule.train_dataset.train_eval_letters,
                datamodule.coupling_setting,
            )
    elif cfg.datamodule._target_ == "src.datamodule.trellis_dataloader.TrellisDatamodule":
        if cfg.datamodule.num_components is not None:
            model = instantiate(
                cfg.model,
                datamodule.train_dataset.train_eval_replicas,
                split=datamodule.split,
                dim=cfg.datamodule.num_components,
                pca=datamodule.train_dataset.pca,
                num_train_replica=datamodule.num_train_replica,
                num_test_replica=datamodule.num_test_replica,
                num_val_replica=datamodule.num_val_replica,
                pca_for_plot=datamodule.pca_for_plot,
                treatments=datamodule.train_dataset.treatment,
                paired_samples=datamodule.paired_samples,
                ivp_batch_size=cfg.datamodule.ivp_batch_size,
                batch_size=cfg.datamodule.batch_size,
            )
        else:
            model = instantiate(
                cfg.model,
                datamodule.train_dataset.train_eval_replicas,
                split=datamodule.split,
                num_train_replica=datamodule.num_train_replica,
                num_test_replica=datamodule.num_test_replica,
                num_val_replica=datamodule.num_val_replica,
                pca_for_plot=datamodule.pca_for_plot,
                treatments=datamodule.train_dataset.treatment,
                paired_samples=datamodule.paired_samples,
                ivp_batch_size=cfg.datamodule.ivp_batch_size,
                batch_size=cfg.datamodule.batch_size,
            )
    else:
        model = instantiate(cfg.model)

    callbacks: List[Callback] = []
    if "callbacks" in cfg:
        for _, cb_conf in cfg.callbacks.items():
            if "_target_" in cb_conf:
                log.info(f"Instantiating callback <{cb_conf._target_}>")
                callbacks.append(hydra.utils.instantiate(cb_conf))

    logger: List[Logger] = []
    if "logger" in cfg:
        for _, lg_conf in cfg.logger.items():
            if "_target_" in lg_conf:
                log.info(f"Instantiating logger <{lg_conf._target_}>")
                logger.append(hydra.utils.instantiate(lg_conf))

    ckpt_path = cfg.trainer.resume_from_checkpoint if cfg.trainer.resume_from_checkpoint else None
    print("Checkpoint path:", ckpt_path)

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(
        cfg.trainer,
        callbacks=callbacks,
        logger=logger,
        _convert_="partial",
        resume_from_checkpoint=ckpt_path,
    )

    log.info("Logging hyperparameters!")
    utils.log_hyperparameters(
        config=cfg,
        model=model,
        datamodule=datamodule,
        trainer=trainer,
        callbacks=callbacks,
        logger=logger,
    )

    if cfg.get("train"):
        log.info("Starting training!")
        trainer.fit(model=model, datamodule=datamodule)

    if cfg.get("test"):
        log.info("Starting testing!")

        if cfg.datamodule._target_ == "src.datamodule.trellis_dataloader.TrellisDatamodule":
            # best checkpoint of the ModelCheckpoint callback; on_load_checkpoint restores the EMA weights
            trainer.test(model=model, datamodule=datamodule, ckpt_path="best")
        else:
            ckpt_name = "last.ckpt"
            ckpt_path = os.path.join(trainer.log_dir, "checkpoints", ckpt_name)

            if ckpt_path and os.path.exists(ckpt_path):
                checkpoint = torch.load(ckpt_path, weights_only=False)
                model.load_state_dict(checkpoint['state_dict'])
                ckpt_path = None  # already loaded
            else:
                raise FileNotFoundError(
                    f"No checkpoint at {ckpt_path} to test. A trained model always writes one "
                    f"(training_epoch_end).")

            log.info("Starting testing!")
            trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path)

    log.info("Finalizing!")
    utils.finish(
        config=cfg,
        model=model,
        datamodule=datamodule,
        trainer=trainer,
        callbacks=callbacks,
        logger=logger,
    )
