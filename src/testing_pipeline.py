import os
import torch
from typing import List

import hydra
from omegaconf import DictConfig
from hydra.utils import instantiate

from pytorch_lightning import (
    LightningDataModule,
    Trainer,
    Callback,
    seed_everything,
)
from pytorch_lightning.loggers import Logger

from src import utils

log = utils.get_logger(__name__)

# lets torch>=2.6 load checkpoints whose hyperparameters contain nn.SELU
torch.serialization.add_safe_globals([torch.nn.SELU])

def test(cfg: DictConfig) -> None:
    """Evaluate the checkpoint at `cfg.ckpt_path + cfg.ckpt`."""

    cfg.ckpt_path = cfg.ckpt_path + cfg.ckpt

    if cfg.get("seed"):
        seed_everything(cfg.seed, workers=True)

    if not os.path.isabs(cfg.ckpt_path):
        cfg.ckpt_path = os.path.join(
            hydra.utils.get_original_cwd(), cfg.ckpt_path
        )

    log.info(f"Instantiating datamodule <{cfg.datamodule._target_}>")
    datamodule: LightningDataModule = instantiate(cfg.datamodule)

    if (
        cfg.datamodule._target_ == "src.datamodule.letters_dataloader.LettersDatamodule"
        or cfg.datamodule._target_
        == "src.datamodule.letters_dataloader.LettersBatchDatamodule"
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

        model_dict = model.state_dict()
        PATH = cfg.ckpt_path
        checkpoint = torch.load(PATH, weights_only=False)
        param_dict = {k: v for k, v in checkpoint["state_dict"].items() if k in model_dict}
        model_dict.update(param_dict)
        model.load_state_dict(model_dict)

    elif (
        cfg.datamodule._target_ == "src.datamodule.trellis_dataloader.TrellisDatamodule"
    ):
        if cfg.datamodule.num_components is not None:
            model = instantiate(
                cfg.model,
                datamodule.train_dataset.train_eval_replicas,
                dim=cfg.datamodule.num_components,
                pca=datamodule.train_dataset.pca,
                pca_space=True,
                num_train_replica=datamodule.num_train_replica,
                num_test_replica=datamodule.num_test_replica,
                num_val_replica=datamodule.num_val_replica,
                pca_for_plot=datamodule.pca_for_plot,
                treatments=datamodule.train_dataset.treatment,
            )
        else:
            model = instantiate(
                cfg.model,
                datamodule.train_dataset.train_eval_replicas,
                num_train_replica=datamodule.num_train_replica,
                num_test_replica=datamodule.num_test_replica,
                num_val_replica=datamodule.num_val_replica,
                pca_for_plot=datamodule.pca_for_plot,
                treatments=datamodule.train_dataset.treatment,
            )

    else:
        model = instantiate(cfg.model).load_from_checkpoint(cfg.ckpt_path)
        model.eval()

    logger: List[Logger] = []
    if "logger" in cfg:
        for _, lg_conf in cfg.logger.items():
            if "_target_" in lg_conf:
                log.info(f"Instantiating logger <{lg_conf._target_}>")
                logger.append(instantiate(lg_conf))

    if (
        cfg.datamodule._target_ == "src.datamodule.letters_dataloader.LettersDatamodule"
        or cfg.datamodule._target_
        == "src.datamodule.letters_dataloader.LettersBatchDatamodule"
    ):
        assert datamodule.batch_size == 1, "Set datamodule.batch_size=1 for testing!"
        assert datamodule.shuffle is False, "Set datamodule.shuffle=False for testing!"

        fname = cfg.model.name
        # map models predict in one step, so their plots have two columns
        num_step = 2 if cfg.model._target_.endswith("Map") else 3
        print("Generating plots for:", fname)

        log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
        trainer: Trainer = instantiate(cfg.trainer, logger=logger)

        trainer.logger.log_hyperparams({"ckpt_path": cfg.ckpt_path})

        log.info("Starting prediction on train!")
        model.predict_count = 0
        preds_train = trainer.predict(model, datamodule.train_dataloader())

        idcs_train = [2, 11, 23, 31, 45, 52]
        samples_train, trajs_train = [], []
        for i in idcs_train:
            p = preds_train[i]
            traj = p[1]
            idx = p[0]
            source = p[2]
            true = p[4]
            samples_train.append((idx, source[:, :, :], true[:, :, :]))
            trajs_train.append(traj[0])

        model.plot(
            trajs_train,
            samples_train,
            num_row=6,
            num_step=num_step,
            tag=f"fig_{fname}_train",
        )

        log.info("Starting prediction on val!")
        model.predict_count = 0
        preds_val = trainer.predict(model, datamodule.val_dataloader())

        samples_val, trajs_val = [], []
        for i in range(6):
            p = preds_val[0]
            traj = p[1]
            idx = p[0]
            source = p[2]
            true = p[4]
            samples_val.append((idx[i], source[i].unsqueeze(0), true[i].unsqueeze(0)))
            trajs_val.append(traj[i])

        model.plot(
            trajs_val,
            samples_val,
            num_row=6,
            num_step=num_step,
            tag=f"fig_{fname}_val",
        )

        log.info("Starting prediction on test!")
        model.predict_count = 0
        preds_test = trainer.predict(model, datamodule.test_dataloader())

        samples_test, trajs_test = [], []
        for i in range(6):
            p = preds_test[0]
            traj = p[1]
            idx = p[0]
            source = p[2]
            true = p[4]
            samples_test.append((idx[i], source[i].unsqueeze(0), true[i].unsqueeze(0)))
            trajs_test.append(traj[i])

        model.plot(
            trajs_test,
            samples_test,
            num_row=6,
            num_step=num_step,
            tag=f"fig_{fname}_test",
        )

        # train and test examples in one figure
        trajs = trajs_train[3:5] + trajs_test[2:4]
        samples = samples_train[3:5] + samples_test[2:4]
        model.plot(
            trajs,
            samples,
            num_row=4,
            num_step=num_step,
            tag=f"fig_{fname}_main",
        )

        log.info("Starting validating!")
        trainer.validate(model=model, datamodule=datamodule)

        log.info("Starting testing!")
        trainer.test(model=model, datamodule=datamodule)

    elif (
        cfg.datamodule._target_ == "src.datamodule.trellis_dataloader.TrellisDatamodule"
    ):
        callbacks: List[Callback] = []
        if "callbacks" in cfg:
            for _, cb_conf in cfg.callbacks.items():
                if "_target_" in cb_conf:
                    log.info(f"Instantiating callback <{cb_conf._target_}>")
                    callbacks.append(hydra.utils.instantiate(cb_conf))

        log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
        trainer: Trainer = hydra.utils.instantiate(
            cfg.trainer,
            callbacks=callbacks,
            logger=logger,
            _convert_="partial",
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

        log.info("Starting testing!")
        # loads the checkpoint weights; on_load_checkpoint restores the EMA weights
        trainer.test(model=model, datamodule=datamodule, ckpt_path=cfg.ckpt_path)

        log.info("Finalizing!")
        utils.finish(
            config=cfg,
            model=model,
            datamodule=datamodule,
            trainer=trainer,
            callbacks=callbacks,
            logger=logger,
        )

    else:
        raise ValueError("Unknown datamodule!")
