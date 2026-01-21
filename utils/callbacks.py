# ---------------------------------------------
#  callbacks.py  完整 PyTorch 版（无壳，直接可用）
# ---------------------------------------------
import os
import torch
import scipy.signal
import pytorch_lightning as pl
from torch.utils.tensorboard import SummaryWriter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ---------------------------------------------
#  LossHistory
# ---------------------------------------------
class LossHistory(pl.Callback):
    def __init__(self, log_dir: str):
        super().__init__()
        self.log_dir = log_dir
        self.losses = []
        self.val_loss = []
        os.makedirs(self.log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=self.log_dir)

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        current_loss = trainer.callback_metrics.get("train_loss")
        current_val_loss = trainer.callback_metrics.get("val_loss")
        if current_loss is not None:
            self.losses.append(current_loss.item())
        if current_val_loss is not None:
            self.val_loss.append(current_val_loss.item())

        # 写入 txt
        with open(os.path.join(self.log_dir, "epoch_loss.txt"), 'a') as f:
            f.write(f"{current_loss.item() if current_loss is not None else 'nan'}\n")
        with open(os.path.join(self.log_dir, "epoch_val_loss.txt"), 'a') as f:
            f.write(f"{current_val_loss.item() if current_val_loss is not None else 'nan'}\n")

        self.loss_plot()

    def loss_plot(self):
        iters = range(len(self.losses))
        plt.figure()
        plt.plot(iters, self.losses, 'red', linewidth=2, label='train loss')
        plt.plot(iters, self.val_loss, 'coral', linewidth=2, label='val loss')
        try:
            num = 5 if len(self.losses) < 25 else 15
            plt.plot(iters, scipy.signal.savgol_filter(self.losses, num, 3), 'green', linestyle='--', linewidth=2, label='smooth train loss')
            plt.plot(iters, scipy.signal.savgol_filter(self.val_loss, num, 3), '#8B4513', linestyle='--', linewidth=2, label='smooth val loss')
        except Exception:
            pass

        plt.grid(True)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('A Loss Curve')
        plt.legend(loc="upper right")
        plt.savefig(os.path.join(self.log_dir, "epoch_loss.png"))
        plt.cla()
        plt.close("all")


# ---------------------------------------------
#  ExponentDecayScheduler
# ---------------------------------------------
class ExponentDecayScheduler(pl.Callback):
    def __init__(self, decay_rate: float, verbose: int = 0):
        super().__init__()
        self.decay_rate = decay_rate
        self.verbose = verbose
        self.learning_rates = []

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        optimizer = pl_module.optimizers()
        if not isinstance(optimizer, list):
            optimizer = [optimizer]
        for opt in optimizer:
            for param_group in opt.param_groups:
                param_group['lr'] *= self.decay_rate
                current_lr = param_group['lr']
                self.learning_rates.append(current_lr)
                if self.verbose > 0:
                    print(f'Setting learning rate to {current_lr:.7f}.')


# ---------------------------------------------
#  ParallelModelCheckpoint
# ---------------------------------------------
class ParallelModelCheckpoint(pl.Callback):
    def __init__(self, model: torch.nn.Module, filepath: str, monitor: str = 'val_loss',
                 verbose: int = 0, save_best_only: bool = False,
                 save_weights_only: bool = False, mode: str = 'auto'):
        super().__init__()
        self.single_model = model
        self.filepath = filepath
        self.monitor = monitor
        self.verbose = verbose
        self.save_best_only = save_best_only
        self.save_weights_only = save_weights_only
        self.mode = mode
        self.best_score = None

        if mode == 'auto':
            if monitor in ['val_loss', 'loss']:
                self.mode = 'min'
            else:
                self.mode = 'max'

        os.makedirs(os.path.dirname(self.filepath), exist_ok=True)

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        current = trainer.callback_metrics.get(self.monitor)
        if current is None:
            return

        if self.best_score is None:
            self.best_score = current
        flag = (self.mode == 'min' and current <= self.best_score) or \
               (self.mode == 'max' and current >= self.best_score)

        if flag or not self.save_best_only:
            if self.verbose > 0:
                print(f'Saving model to {self.filepath}')
            if self.save_weights_only:
                torch.save(self.single_model.state_dict(), self.filepath)
            else:
                torch.save(self.single_model, self.filepath)
            if flag:
                self.best_score = current