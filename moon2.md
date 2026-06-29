# # # main.py
# import os
# import wandb
# from pytorch_lightning.loggers import WandbLogger
# import sys  # For redirecting stdout and stderr
# import torch
# from datetime import datetime
# import logging
# import argparse
# import numpy as np
# import matplotlib.pyplot as plt

# import pytorch_lightning as pl
# from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
# from pytorch_lightning.loggers import TensorBoardLogger

# from data.datamodule import AudioWatermarkingDataModule
# from models.lightning_model import AudioWatermarkingModel
# from utils.audio_utils import save_audio
# from utils.plot_utils import plot_watermarks, plot_metrics
# from utils.earlystop_callback import EarlyStoppingByOverfitting
# from utils.log_metrics_callback import LogMetricsCallback
# from utils.plot_callback import PlotMetricsCallback
# from utils.save_sample_callback import SaveSampleCallback 
# from utils.log_metrics_callback import LogMetricsCallback
#  # 추가된 부분


# def setup_logging(trial_dir, timestamp):
#     log_filename = f"training_{timestamp}.log"
#     log_path = os.path.join(trial_dir, 'logs', log_filename)
#     os.makedirs(os.path.dirname(log_path), exist_ok=True)
#     logging.basicConfig(
#         filename=log_path,
#         filemode='w',
#         level=logging.INFO,
#         format='%(asctime)s - %(levelname)s - %(message)s'
#     )
#     # Redirect console logs to the log file
#     console = logging.StreamHandler(sys.stdout)
#     console.setLevel(logging.INFO)
#     formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
#     console.setFormatter(formatter)
#     logging.getLogger('').addHandler(console)
#     return log_path


# def main():
#     parser = argparse.ArgumentParser(description="Audio Watermarking with PyTorch Lightning")
#     parser.add_argument('--mode', type=str, choices=['train', 'demo'], default='train', help='Mode: train or demo')
#     parser.add_argument('--data_dir', type=str, required=True, help='Path to the directory containing prepared NumPy audio chunks.')
#     parser.add_argument('--batch_size', type=int, default=8, help='Batch size for training')
#     parser.add_argument('--max_epochs', type=int, default=100, help='Maximum number of epochs')
#     parser.add_argument('--learning_rate', type=float, default=1e-3, help='Learning rate')
#     parser.add_argument('--checkpoint_path', type=str, default=None, help='Path to checkpoint to resume from')
#     parser.add_argument('--results_dir', type=str, default='final_1', help='Directory to save results')

#     # New arguments for lambda1, lambda2, and scaling_factor
#     parser.add_argument('--lambda1', type=float, default=1.0, help='Weight for loss component 1')
#     parser.add_argument('--lambda2', type=float, default=1.0, help='Weight for loss component 2')
#     parser.add_argument('--scaling_factor', type=float, default=1.0, help='Scaling factor for specific parameters')
#     parser.add_argument('--optimizer', type=str, choices=['adam', 'nadam', 'sgd', 'radam'], default='adam',
#                         help='Optimizer to use: adam, nadam, sgd, or radam')

#     args = parser.parse_args()

#     # Initialize wandb
#     wandb.init(
#         project="audio-watermarking",  # Replace with your wandb project name
#         config={
#             "batch_size": args.batch_size,
#             "learning_rate": args.learning_rate,
#             "max_epochs": args.max_epochs,
#             "lambda1": args.lambda1,
#             "lambda2": args.lambda2,
#             "scaling_factor": args.scaling_factor,
#             "optimizer": args.optimizer
#         }
#     )
#     logging.info(f"Initialized wandb for project: {wandb.run.project}")


#     # Device setup
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     torch.set_float32_matmul_precision('medium')
    
#     # Create results directory with current timestamp
#     timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
#     trial_dir = os.path.join(args.results_dir, timestamp)
#     os.makedirs(trial_dir, exist_ok=True)
    
#     # Setup logging
#     log_path = setup_logging(trial_dir, timestamp)
#     logging.info("Starting Audio Watermarking")
#     logging.info(f"Mode: {args.mode}")
    
#     if args.mode == 'train':
#         # Initialize DataModule
#         data_module = AudioWatermarkingDataModule(
#             prepared_data_dir=args.data_dir,
#             batch_size=args.batch_size
#         )
#         data_module.setup()
#         # Initialize model
#         model = AudioWatermarkingModel(learning_rate=args.learning_rate)

#         # Setup wandb logger
#         wandb_logger = WandbLogger(
#             project="audio-watermarking",  # Replace with your project name
#             name=f"Run_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}",
#             save_dir=trial_dir
#         )
        
#         # Log hyperparameters to wandb
#         wandb_logger.experiment.config.update({
#             "batch_size": args.batch_size,
#             "learning_rate": args.learning_rate,
#             "max_epochs": args.max_epochs,
#             "lambda1": args.lambda1,
#             "lambda2": args.lambda2,
#             "scaling_factor": args.scaling_factor,
#             "optimizer": args.optimizer
#         })
        
#         # Setup logger
#         logger = TensorBoardLogger(save_dir=trial_dir, name='tb_logs')
        
#         # Setup checkpoint callback
#         checkpoint_callback = ModelCheckpoint(
#             dirpath=os.path.join(trial_dir, 'checkpoints'),
#             filename='best_model',
#             save_top_k=1,
#             verbose=True,
#             monitor='val_total_loss',
#             mode='min'
#         )
        
#         # Learning rate monitor
#         lr_monitor = LearningRateMonitor(logging_interval='epoch')
        
#         # Setup plot callback
#         plot_callback = PlotMetricsCallback(
#             save_dir=os.path.join(trial_dir, 'plots')
#         )
#         os.makedirs(os.path.join(trial_dir, 'plots'), exist_ok=True)
        
#         # Setup save sample callback
#         save_sample_callback = SaveSampleCallback(
#             save_dir=os.path.join(trial_dir, 'samples'),
#             sample_idx=0
#         )
#         os.makedirs(os.path.join(trial_dir, 'samples'), exist_ok=True)

#         log_metrics_callback = LogMetricsCallback()
#         early_stop_callback = EarlyStoppingByOverfitting(patience=500, min_delta=0.0, monitor='val_total_loss')


        
#         # Initialize trainer
#         trainer = pl.Trainer(
#             max_epochs=args.max_epochs,
#             logger=wandb_logger, #logger,
#             callbacks=[checkpoint_callback, lr_monitor, plot_callback, save_sample_callback, log_metrics_callback, early_stop_callback], # 콜백 리스트에 추가
#             accelerator="gpu" if torch.cuda.is_available() else "cpu",  # 최신 버전에 맞게 수정됨
#             devices=1 if torch.cuda.is_available() else None,  # GPU 개수 지정
#             enable_progress_bar=True,  # progress_bar_refresh_rate 대신 사용
#             default_root_dir=trial_dir,
#             num_sanity_val_steps=0  # Sanity Check 비활성화
#         )
        
#         # Resume from checkpoint if provided
#         if args.checkpoint_path:
#             logging.info(f"Resuming from checkpoint: {args.checkpoint_path}")
#             trainer.fit(model, datamodule=data_module, ckpt_path=args.checkpoint_path)
#         else:
#             trainer.fit(model, datamodule=data_module)

#         trainer.fit(model, datamodule=data_module)

#         # Log BER & NCC every 10 epochs###########################################################
#         if trainer.current_epoch % 10 == 0:
#             train_ber = trainer.callback_metrics.get("train_ber_epoch", None)
#             val_ber = trainer.callback_metrics.get("val_ber_epoch", None)
#             train_ncc = trainer.callback_metrics.get("train_ncc_epoch", None)
#             val_ncc = trainer.callback_metrics.get("val_ncc_epoch", None)

#             wandb_logger.log_metrics({
#                 "train_ber_epoch": train_ber,
#                 "val_ber_epoch": val_ber,
#                 "train_ncc_epoch": train_ncc,
#                 "val_ncc_epoch": val_ncc
#             })
# ###############################################################################################################################
#         # Save the final model
#         final_model_path = os.path.join(trial_dir, 'checkpoints', 'final_model.ckpt')
#         trainer.save_checkpoint(final_model_path)

#         wandb_logger.experiment.log_artifact(final_model_path)

#         logging.info(f"Training completed. Final model saved at {final_model_path}")
    
#     elif args.mode == 'demo':
#         logging.info("Demo mode is not implemented yet.")
#         print("TODO")

# if __name__ == "__main__":
#     main()

# def training_step(self, batch, batch_idx):
    #     audio, watermark, _ = batch
    #     audio = audio.to(self.device)
    #     watermark = watermark.to(self.device)

    #     # **Randomly choose one attack function**
    #     attack_fn = random.choice([
    #         bypass, low_pass_filter, high_pass_filter, band_pass_filter,
    #         add_white_noise, apply_echo, quantization, shifting_attack,
    #         amplitude_normalization
    #     ])  # Make sure it's the same pool as training!

    #     # Forward pass
    #     watermarked_audio, attacked_audio, extracted_watermark = self(audio, watermark, attack_fn)

    #     # Compute losses
    #     g2_loss = refn_loss(audio, attacked_audio)
    #     g1_loss = extraction_loss(watermark, extracted_watermark)
    #     total_loss = self.lamda1 * g1_loss + self.lamda2 * g2_loss

    #     # Convert extracted watermark to binary
    #     binary_extracted = (extracted_watermark > 0.5).float()
    #     psnr_val = calculate_psnr(audio.squeeze(1), attacked_audio.squeeze(1))
    #     ber_val = calculate_ber(watermark, binary_extracted)
    #     ncc_val = calculate_ncc(watermark, binary_extracted)

    #     # Log individual metrics
    #     self.log("train_total_loss", total_loss, on_epoch=True, prog_bar=True)
    #     self.log("train_g1_loss", g1_loss, on_epoch=True, prog_bar=True)
    #     self.log("train_g2_loss", g2_loss, on_epoch=True, prog_bar=True)
    #     self.log("train_psnr", psnr_val, on_epoch=True, prog_bar=True)
    #     self.log("train_ber", ber_val, on_epoch=True, prog_bar=True)
    #     self.log("train_ncc", ncc_val, on_epoch=True, prog_bar=True)

    #     # Stack all extracted watermarks after different attacks
    #     extracted_watermarks_list = []
    #     for _ in range(9):  # Apply the same attack 9 times for evaluation consistency
    #         _, _, extracted = self(audio, watermark, attack_fn)
    #         extracted_watermarks_list.append(extracted.detach())

    #     all_extracted_watermarks = torch.stack(extracted_watermarks_list)

    #     # **Fix TypeError: Convert BER to a Tensor**
    #     ber_values = torch.stack([
    #         torch.tensor(calculate_ber(watermark, extracted), device=self.device).detach()
    #         for extracted in all_extracted_watermarks
    #     ])

    #     total_ber = ber_values.mean()

    #     # print(f"Extracted watermark shape: {extracted.shape}, Type: {type(extracted)}")
    #     # print(f"BER value: {calculate_ber(watermark, extracted)}")


    #     # Log total BER
    #     self.log("train_total_ber", total_ber, on_epoch=True, prog_bar=True)

    #     # ✅ Log BER per attack dynamically
    #     if attack_fn:
    #         #self.log(f"{attack_fn.__name__}_train_psnr", ber_val, on_epoch=True, prog_bar=True)
    #         self.log(f"{attack_fn.__name__}_train_ber", ber_val, on_epoch=True, prog_bar=True)

    #     return total_loss


    # def validation_step(self, batch, batch_idx):
    #     audio, watermark, _ = batch
    #     audio = audio.to(self.device)
    #     watermark = watermark.to(self.device)

    #     # **Apply a random attack for individual validation**
    #     # attack_fn = random.choice([
    #     #     bypass, low_pass_filter, high_pass_filter,
    #     #     add_white_noise, apply_echo, quantization, shifting_attack, amplitude_normalization, band_pass_filter
    #     # ]) if self.apply_attack else None
    #     for attack_fn in [bypass, low_pass_filter, high_pass_filter, band_pass_filter,
    #            add_white_noise, apply_echo, quantization, shifting_attack,
    #            amplitude_normalization]:
    #         _, attacked_audio, extracted_watermark = self(audio, watermark, attack_fn)
    #         ber_val = calculate_ber(watermark, (extracted_watermark > 0.5).float())
    #         self.log(f"{attack_fn.__name__}_val_ber", ber_val, on_epoch=True, prog_bar=True)


    #     # Forward pass (with attack if enabled)
    #     watermarked_audio, attacked_audio, extracted_watermark = self(audio, watermark, attack_fn)

    #     # Compute losses & metrics
    #     g2_loss = refn_loss(audio.squeeze(1), attacked_audio.squeeze(1))
    #     g1_loss = extraction_loss(watermark, extracted_watermark)
    #     total_loss = self.lamda1 * g1_loss + self.lamda2 * g2_loss

    #     # Convert extracted watermark to binary
    #     binary_extracted = (extracted_watermark > 0.5).float()
    #     psnr_val = calculate_psnr(audio.squeeze(1), attacked_audio.squeeze(1))
    #     ber_val = calculate_ber(watermark, binary_extracted)
    #     ncc_val = calculate_ncc(watermark, binary_extracted)

    #     # **Log individual attack results**
    #     self.log("val_total_loss", total_loss, on_epoch=True, prog_bar=True)
    #     self.log("val_g1_loss", g1_loss, on_epoch=True, prog_bar=True)
    #     self.log("val_g2_loss", g2_loss, on_epoch=True, prog_bar=True)
    #     self.log("val_psnr", psnr_val, on_epoch=True, prog_bar=True)
    #     self.log("val_ber", ber_val, on_epoch=True, prog_bar=True)
    #     self.log("val_ncc", ncc_val, on_epoch=True, prog_bar=True)

    #     # ✅ **Store extracted watermarks from all attacks for total BER calculation**
    #     extracted_watermarks_list = []
    #     for _ in range(9):  # 8 attacks
    #         _, _, extracted = self(audio, watermark, random.choice([
    #             bypass, low_pass_filter, high_pass_filter,
    #             add_white_noise, apply_echo, quantization, shifting_attack, amplitude_normalization, band_pass_filter
    #         ]))
    #         extracted_watermarks_list.append(extracted.detach())  # Detach to avoid gradient issues

    #     # ✅ **Compute total validation BER**
    #     all_extracted_watermarks = torch.stack(extracted_watermarks_list)
    #     # **Fix TypeError: Convert BER to a Tensor**
    #     ber_values = torch.stack([
    #         torch.tensor(calculate_ber(watermark, extracted), device=self.device).detach()
    #         for extracted in all_extracted_watermarks
    #     ])

    #     total_val_ber = ber_values.mean()

    #     # ✅ **Log total validation BER**
    #     self.log("val_total_ber", total_val_ber, on_epoch=True, prog_bar=True)

    #     # ✅ Log BER per attack dynamically
    #     if attack_fn:
    #         # self.log(f"{attack_fn.__name__}_val_psnr", ber_val, on_epoch=True, prog_bar=True)
    #         self.log(f"{attack_fn.__name__}_val_ber", ber_val, on_epoch=True, prog_bar=True)

    #     return {"watermarked_audio": attacked_audio.detach().cpu()}






    # import torch
# import torch.nn as nn
# import pytorch_lightning as pl
# from torch.optim import AdamW
# from torch.optim.lr_scheduler import ReduceLROnPlateau
# import torch.nn.functional as F
# from scipy.signal import butter, filtfilt
# import numpy as np
# # Import utilities
# from utils.audio_utils import save_audio
# from models.audio_watermarking import AU_WM
# from utils.metrics_utils import extraction_loss, calculate_psnr, calculate_ber, calculate_ncc, calculate_stft_loss   #refn_loss, 
# from utils.attack_utils import low_pass_filter, high_pass_filter, band_pass_filter, bypass, add_white_noise, apply_echo, quantization, mp3_encode_decode, shifting_attack

# # Define the Lightning model
# class AudioWatermarkingModel(pl.LightningModule):
#     def __init__(self, learning_rate=1e-4, lamda1=100, lamda2=1, scaling_factor=1, apply_attack=True):
#         super(AudioWatermarkingModel, self).__init__()
#         self.save_hyperparameters()
#         self.model = AU_WM()
#         self.lamda1 = lamda1
#         self.lamda2 = lamda2
#         self.sr = 16000
#         self.scaling_factor = scaling_factor
#         self.criterion = nn.BCELoss()
        
#         # Flag to apply attack or not
#         self.apply_attack = apply_attack

#     def forward(self, audio, watermark, attack_fn=None):
#         """
#         Forward pass with optional attack simulation.
#         """
#         audio = audio.to(self.device)
#         watermark = watermark.to(self.device)

#         # Generate watermarked audio
#         watermarked_audio, _ = self.model(audio, watermark, scaling_factor=100)#===============================================================1

#         # Apply attack (if specified)
#         if attack_fn:
#             attacked_audio = attack_fn(watermarked_audio)
#         else:
#             attacked_audio = watermarked_audio

#         # Extract watermark from attacked audio
#         extracted_watermark = self.model.ext(attacked_audio)

#         return watermarked_audio, attacked_audio, extracted_watermark  # ✅ Returns three values

#     def training_step(self, batch, batch_idx):
#         audio, watermark, _ = batch
#         audio = audio.to(self.device)
#         watermark = watermark.to(self.device)


# #==================================== Apply attack if enabled===============================================================
#         attack_fn = bypass if self.apply_attack else None
#         attack_fn = low_pass_filter if self.apply_attack else None
#         attack_fn = high_pass_filter if self.apply_attack else None
#         attack_fn = band_pass_filter if self.apply_attack else None
#         attack_fn = add_white_noise if self.apply_attack else None
#         attack_fn = apply_echo if self.apply_attack else None
#         attack_fn = quantization if self.apply_attack else None
#         attack_fn = mp3_encode_decode if self.apply_attack else None
#         attack_fn = shifting_attack if self.apply_attack else None
# #===========================================================================================================================


#         # Forward pass
#         watermarked_audio, attacked_audio, extracted_watermark = self(audio, watermark, attack_fn)

#         # Compute losses
#         # g2_loss = refn_loss(audio.squeeze(1), attacked_audio.squeeze(1))
#         g2_loss = calculate_stft_loss(audio, attacked_audio)
#         g1_loss = extraction_loss(watermark, extracted_watermark)
#         total_loss = self.lamda1 * g1_loss + self.lamda2 * g2_loss

#         # Convert extracted watermark to binary
#         binary_extracted = (extracted_watermark > 0.5).float()
#         psnr_val = calculate_psnr(audio.squeeze(1), attacked_audio.squeeze(1))
#         ber_val = calculate_ber(watermark, binary_extracted)
#         ncc_val = calculate_ncc(watermark, binary_extracted)

#         # Log metrics
#         self.log("train_total_loss", total_loss, on_epoch=True, prog_bar=True)
#         self.log("train_g1_loss", g1_loss, on_epoch=True, prog_bar=True)
#         self.log("train_g2_loss", g2_loss, on_epoch=True, prog_bar=True)
#         self.log("train_psnr", psnr_val, on_epoch=True, prog_bar=True)
#         self.log("train_ber", ber_val, on_epoch=True, prog_bar=True)
#         self.log("train_ncc", ncc_val, on_epoch=True, prog_bar=True)
#         #=====================================================================
#         self.log('by_pass_train_ber', ber_val, on_epoch=True, prog_bar=True)
#         self.log("lowpass_train_ber", ber_val, on_epoch=True, prog_bar=True)
#         self.log('highpass_train_ber', ber_val, on_epoch=True, prog_bar=True)
#         self.log('bandpass_train_ber', ber_val, on_epoch=True, prog_bar=True)
#         self.log('whitenoise_train_ber', ber_val, on_epoch=True, prog_bar=True)
#         self.log('echo_train_ber', ber_val, on_epoch=True, prog_bar=True)
#         self.log('quantization_train_ber', ber_val, on_epoch=True, prog_bar=True)
#         self.log('mp3_train_ber', ber_val, on_epoch=True, prog_bar=True)
#         self.log('shifting_train_ber', ber_val, on_epoch=True, prog_bar=True)


#         return total_loss


#     def validation_step(self, batch, batch_idx):
#         audio, watermark, _ = batch
#         audio = audio.to(self.device)
#         watermark = watermark.to(self.device)

#         # 1) Forward pass (with attack if enabled)
#         attack_fn = low_pass_filter if self.apply_attack else None
#         watermarked_audio, attacked_audio, extracted_watermark = self(audio, watermark, attack_fn)

#         # 2) Compute losses & metrics
#         g2_loss = calculate_stft_loss(audio.squeeze(1), attacked_audio.squeeze(1))
#         g1_loss = extraction_loss(watermark, extracted_watermark)
#         total_loss = self.lamda1 * g1_loss + self.lamda2 * g2_loss

#         # 3) Convert extracted watermark to binary
#         binary_extracted = (extracted_watermark > 0.5).float()
#         psnr_val = calculate_psnr(audio.squeeze(1), attacked_audio.squeeze(1))
#         ber_val = calculate_ber(watermark, binary_extracted)
#         ncc_val = calculate_ncc(watermark, binary_extracted)

#         # 4) Log metrics
#         self.log("val_total_loss", total_loss, on_epoch=True, prog_bar=True)
#         self.log("val_g1_loss", g1_loss, on_epoch=True, prog_bar=True)
#         self.log("val_g2_loss", g2_loss, on_epoch=True, prog_bar=True)
#         self.log("val_psnr", psnr_val, on_epoch=True, prog_bar=True)
#         self.log("val_ber", ber_val, on_epoch=True, prog_bar=True)
#         self.log("val_ncc", ncc_val, on_epoch=True, prog_bar=True)

#         #=====================================================================
#         self.log("lowpass_val_ber", ber_val, on_epoch=True, prog_bar=True)
#         self.log('highpass_val_ber', ber_val, on_epoch=True, prog_bar=True)
#         self.log('bandpass_val_ber', ber_val, on_epoch=True, prog_bar=True)
#         self.log('whitenoise_val_ber', ber_val, on_epoch=True, prog_bar=True)
#         self.log('by_pass_val_ber', ber_val, on_epoch=True, prog_bar=True)
#         self.log('echo_val_ber', ber_val, on_epoch=True, prog_bar=True)
#         self.log('quantization_val_ber', ber_val, on_epoch=True, prog_bar=True)
#         self.log('mp3_val_ber', ber_val, on_epoch=True, prog_bar=True)
#         self.log('shifting_val_ber', ber_val, on_epoch=True, prog_bar=True)

#         return {"watermarked_audio": attacked_audio.detach().cpu()}

#     def configure_optimizers(self):
#         optimizer = AdamW(self.parameters(), lr=1e-4)
#         scheduler = {
#             'scheduler': ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3),
#             'monitor': 'val_total_loss',
#             'interval': 'epoch',
#             'frequency': 1
#         }
#         return [optimizer], [scheduler]
























import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.optim import AdamW
from torch.optim import RAdam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from scipy.signal import butter, filtfilt
import numpy as np
import random  # Import random for attack selection

# Import utilities
from utils.audio_utils import save_audio
from models.audio_watermarking import AU_WM
from utils.metrics_utils import extraction_loss, calculate_psnr, calculate_ber, calculate_ncc, refn_loss #calculate_stft_loss   
from utils.attack_utils import low_pass_filter, high_pass_filter, bypass, add_white_noise, apply_echo, quantization, shifting_attack, amplitude_normalization, band_pass_filter, mp3_compression_attack

# Define the Lightning model
class AudioWatermarkingModel(pl.LightningModule):
    def __init__(self, learning_rate=1e-4, lamda1=100, lamda2=1, scaling_factor= 600, apply_attack=True):
        super(AudioWatermarkingModel, self).__init__()
        self.save_hyperparameters()
        self.model = AU_WM()
        self.lamda1 = lamda1
        self.lamda2 = lamda2
        self.sr = 16000
        self.scaling_factor = scaling_factor
        self.criterion = nn.BCELoss()
        
        # Flag to apply attack or not
        self.apply_attack = apply_attack

    def forward(self, audio, watermark, attack_fn=None):
        """
        Forward pass with optional attack simulation.
        """
        audio = audio.to(self.device)
        watermark = watermark.to(self.device)

        # Generate watermarked audio
        # watermarked_audio, _ = self.model(audio, watermark, scaling_factor=200)
        watermarked_audio, _ = self.model(audio, watermark, scaling_factor=self.scaling_factor)


        # Apply attack (if enabled)
        if attack_fn:
            attacked_audio = attack_fn(watermarked_audio)
        else:
            attacked_audio = watermarked_audio

        # Extract watermark from attacked audio
        extracted_watermark = self.model.ext(attacked_audio)

        return watermarked_audio, attacked_audio, extracted_watermark  

    
    def training_step(self, batch, batch_idx):
        audio, watermark, _ = batch
        audio = audio.to(self.device)
        watermark = watermark.to(self.device)


        # ✅ Check input sizes
        # print(f"🔹 Audio Input Shape: {audio.shape}")  # Expected: (Batch, 16000, 1)
        # print(f"🔹 Watermark Shape: {watermark.shape}")  # Expected: (Batch, 1, 64)
        

        # ✅ Pick one attack per batch to ensure consistency
        # attack_fn = random.choice([
        #     bypass, low_pass_filter, high_pass_filter, band_pass_filter,
        #     add_white_noise, apply_echo, quantization, shifting_attack,
        #     amplitude_normalization
        # ])

        # # Forward pass
        # ✅ Forward pass: Generate watermarked audio
        watermarked_audio, _ = self.model(audio, watermark, scaling_factor=self.scaling_factor)

        # ✅ Ensure `watermarked_audio` is properly initialized before applying attacks
        attacked_audio = watermarked_audio

        # ✅ Apply one or multiple attacks
        attack_fns = random.sample([bypass, low_pass_filter, high_pass_filter, band_pass_filter,
                                    add_white_noise, apply_echo, quantization, shifting_attack,
                                    amplitude_normalization, mp3_compression_attack], k=3)  # Apply 3 random attacks

        for attack_fn in attack_fns:
            attacked_audio = attack_fn(attacked_audio)  # Apply attacks sequentially

        # ✅ Extract watermark
        extracted_watermark = self.model.ext(attacked_audio)
        # extracted_watermark = self.model.ext(attacked_audio.to(self.device))



        # # ✅ Check watermarked audio size
        # print(f"🔹 Watermarked Audio Shape: {watermarked_audio.shape}")  # Expected: (Batch, 4096, 2)

        # # ✅ Check extracted watermark size
        # print(f"🔹 Extracted Watermark Shape: {extracted_watermark.shape}")

        # Compute losses
        g2_loss = refn_loss(audio, attacked_audio)
        g1_loss = extraction_loss(watermark, extracted_watermark)
        total_loss = self.lamda1 * g1_loss + self.lamda2 * g2_loss

        # Convert extracted watermark to binary
        binary_extracted = (extracted_watermark > 0.5).float()
        psnr_val = calculate_psnr(audio.squeeze(1), attacked_audio.squeeze(1))
        ber_val = calculate_ber(watermark, binary_extracted)
        ncc_val = calculate_ncc(watermark, binary_extracted)

        # Log individual metrics
        self.log("train_total_loss", total_loss, on_epoch=True, prog_bar=True)
        self.log("train_g1_loss", g1_loss, on_epoch=True, prog_bar=True)
        self.log("train_g2_loss", g2_loss, on_epoch=True, prog_bar=True)
        self.log("train_psnr", psnr_val, on_epoch=True, prog_bar=True)
        self.log("train_ber", ber_val, on_epoch=True, prog_bar=True)
        self.log("train_ncc", ncc_val, on_epoch=True, prog_bar=True)

        # ✅ Apply the same attack multiple times for BER evaluation
        extracted_watermarks_list = []
        for _ in range(9):  # Apply the same attack 9 times
            _, _, extracted = self(audio, watermark, attack_fn)
            extracted_watermarks_list.append(extracted.detach())

        all_extracted_watermarks = torch.stack(extracted_watermarks_list)

        # ✅ Compute total BER (ensure correct averaging)
        total_ber = torch.stack([
            torch.tensor(calculate_ber(watermark, extracted), device=self.device).detach()
            for extracted in all_extracted_watermarks
        ]).mean()  # ✅ Use `.mean()` to get the final averaged BER

        # ✅ Log total BER
        self.log("train_total_ber", total_ber, on_epoch=True, prog_bar=True)


        # ✅ Log BER per attack dynamically
        self.log(f"{attack_fn.__name__}_train_ber", ber_val, on_epoch=True, prog_bar=True)

        return total_loss

    def validation_step(self, batch, batch_idx):
        audio, watermark, _ = batch
        audio = audio.to(self.device)
        watermark = watermark.to(self.device)

        # ✅ Initialize accumulators for losses and metrics
        total_g1_loss = 0
        total_g2_loss = 0
        total_loss = 0
        total_psnr = 0
        total_ncc = 0
        ber_values = []  # Store BER values as tensors

        attack_list = [bypass, low_pass_filter, high_pass_filter, band_pass_filter,
                    add_white_noise, apply_echo, quantization, shifting_attack,
                    amplitude_normalization, mp3_compression_attack]

        for attack_fn in attack_list:
            _, attacked_audio, extracted_watermark = self(audio, watermark, attack_fn)

            # Compute losses
            g2_loss = refn_loss(audio, attacked_audio)
            g1_loss = extraction_loss(watermark, extracted_watermark)
            batch_loss = self.lamda1 * g1_loss + self.lamda2 * g2_loss

            # Convert extracted watermark to binary
            binary_extracted = (extracted_watermark > 0.5).float()

            # Compute metrics
            psnr_val = calculate_psnr(audio, attacked_audio)
            ncc_val = calculate_ncc(watermark, binary_extracted)
            ber_val = calculate_ber(watermark, binary_extracted)

            # ✅ Convert `ber_val` to a PyTorch tensor before appending
            ber_values.append(torch.tensor(ber_val, dtype=torch.float32, device=self.device))

            # ✅ Log per-attack BER
            self.log(f"{attack_fn.__name__}_val_ber", ber_val, on_epoch=True, prog_bar=True)

            # ✅ Accumulate values for averaging
            total_g1_loss += g1_loss
            total_g2_loss += g2_loss
            total_loss += batch_loss
            total_psnr += psnr_val
            total_ncc += ncc_val

        # ✅ Compute average loss & metrics across all attacks
        total_g1_loss /= len(attack_list)
        total_g2_loss /= len(attack_list)
        total_loss /= len(attack_list)
        total_psnr /= len(attack_list)
        total_ncc /= len(attack_list)

        # ✅ Fix TypeError by ensuring `ber_values` is a tensor list
        total_val_ber = torch.mean(torch.stack(ber_values))  

        # ✅ Log aggregated validation metrics
        self.log("val_total_loss", total_loss, on_epoch=True, prog_bar=True)
        self.log("val_g1_loss", total_g1_loss, on_epoch=True, prog_bar=True)
        self.log("val_g2_loss", total_g2_loss, on_epoch=True, prog_bar=True)
        self.log("val_psnr", total_psnr, on_epoch=True, prog_bar=True)
        self.log("val_ncc", total_ncc, on_epoch=True, prog_bar=True)
        self.log("val_total_ber", total_val_ber, on_epoch=True, prog_bar=True)

        return {"watermarked_audio": attacked_audio.detach().cpu()}





    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=5e-4, weight_decay=1e-5)

        # ✅ Fix: Add gradient clipping to stabilize training
        self.trainer.clip_gradients = 1.0  # ✅ Clip gradients at 1.0

        scheduler = {
            'scheduler': ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3),
            'monitor': 'val_total_loss',
            'interval': 'epoch',
            'frequency': 1
        }
        return [optimizer], [scheduler]












import torch

def evaluate_attacks(model, audio, watermark, sample_rate, prev_ber=None):
    """
    Applies adaptive attacks based on model performance.

    Args:
        model: The watermarking model.
        audio: Input audio tensor.
        watermark: Watermark tensor.
        sample_rate: Audio sample rate.
        prev_ber: BER from the previous epoch (used for adaptation).

    Returns:
        attack_results: Dictionary with attack names and their corresponding BER values.
    """
    attack_results = {}

    # ✅ Compute baseline BER (No attack)
    _, extracted_watermark = model(audio, watermark)
    baseline_ber = calculate_ber(watermark, (extracted_watermark > 0.5).float())
    attack_results["baseline"] = baseline_ber.item()

    # ✅ Adjust attack intensity dynamically
    if prev_ber is None:  # First epoch
        attack_strength = "medium"
    elif prev_ber < 0.1:  # Model is too strong, increase attack
        attack_strength = "high"
    elif prev_ber > 0.4:  # Model is struggling, reduce attack
        attack_strength = "low"
    else:
        attack_strength = "medium"  # Default

    # Define adaptive attack parameters
    attack_params = {
        "low": {"noise_level": 0.001, "cutoff_freq": 7000, "bitrate": "128k", "shift_amount": 50},
        "medium": {"noise_level": 0.005, "cutoff_freq": 5000, "bitrate": "64k", "shift_amount": 100},
        "high": {"noise_level": 0.01, "cutoff_freq": 3000, "bitrate": "32k", "shift_amount": 150},
    }
    params = attack_params[attack_strength]

    # ✅ Apply Adaptive Attacks
    attacked_audio = add_white_noise(audio, params["noise_level"])
    _, extracted_watermark = model(attacked_audio, watermark)
    attack_results[f"white_noise_{attack_strength}"] = calculate_ber(watermark, (extracted_watermark > 0.5).float()).item()

    attacked_audio = low_pass_filter(audio, params["cutoff_freq"], sample_rate)
    _, extracted_watermark = model(attacked_audio, watermark)
    attack_results[f"low_pass_{attack_strength}"] = calculate_ber(watermark, (extracted_watermark > 0.5).float()).item()

    attacked_audio = mp3_compression_attack(audio, sample_rate, params["bitrate"])
    _, extracted_watermark = model(attacked_audio, watermark)
    attack_results[f"mp3_{attack_strength}"] = calculate_ber(watermark, (extracted_watermark > 0.5).float()).item()

    attacked_audio = shifting_attack(audio, params["shift_amount"])
    _, extracted_watermark = model(attacked_audio, watermark)
    attack_results[f"shifting_{attack_strength}"] = calculate_ber(watermark, (extracted_watermark > 0.5).float()).item()

    return attack_results, attack_strength  # Also return attack level for logging










############################################################################################################################################################

def training_step(self, batch, batch_idx):
        """
        Training step with attack application and metric logging.
        """
        audio, watermark, _ = batch
        audio = audio.to(self.device)
        watermark = watermark.to(self.device)

         # ✅ Apply Adaptive Scaling
        result = apply_adaptive_scaling(audio, watermark, scaling_factor=self.scaling_factor)

        # Ensure it returns exactly 2 values
        if isinstance(result, tuple) and len(result) == 2:
            scaled_watermark, scaling_values = result
        else:
            raise ValueError(f"Unexpected return value from apply_adaptive_scaling(): {result}")


        # ✅ Compute statistics for logging
        mean_scaling = torch.mean(scaling_values)
        min_scaling = torch.min(scaling_values)
        max_scaling = torch.max(scaling_values)

        # ✅ Log Adaptive Scaling Statistics
        self.log("adaptive_scaling_mean", mean_scaling, on_epoch=True, prog_bar=True)
        self.log("adaptive_scaling_min", min_scaling, on_epoch=True, prog_bar=False)
        self.log("adaptive_scaling_max", max_scaling, on_epoch=True, prog_bar=False)

        # ✅ 1. Apply Guided Attack BEFORE Training
        attack_type = random.choice(list(self.attack_list.keys()))  # Choose random attack for guided attack
        guided_audio = guided_attack(self.model, audio, watermark, attack_type=attack_type)
        guided_watermarked_audio, guided_extracted_watermark = self(guided_audio, watermark, apply_attack=False)

        # Compute BER for guided attack
        binary_extracted_guided = (guided_extracted_watermark > 0.5).float()
        guided_ber_val = calculate_ber(watermark, binary_extracted_guided)

        # ✅ Log guided attack BER separately
        self.log(f"guided_ber_{attack_type}", guided_ber_val, on_epoch=True, prog_bar=False)

        # ✅ 2. Apply Individual Attack and Log PSNR & BER
        attack_type = random.choice(list(self.attack_list.keys()))  # Choose one attack per training step
        watermarked_audio, extracted_watermark = self(audio, watermark, apply_attack=True, attack_type=attack_type)

        # Compute PSNR & BER for individual attack
        binary_extracted = (extracted_watermark > 0.5).float()
        psnr_val = calculate_psnr(audio.squeeze(1), watermarked_audio.squeeze(1))
        ber_val = calculate_ber(watermark, binary_extracted)

        self.log(f"train_ber_{attack_type}", ber_val, on_epoch=True, prog_bar=False)  # Log BER per attack
        self.log(f"train_psnr_{attack_type}", psnr_val, on_epoch=True, prog_bar=False)  # Log PSNR per attack

        # ✅ 3. Apply Combined Attacks and Compute Final BER
        attack_types = random.sample(list(self.attack_list.keys()), k=3)  # Apply 3 attacks sequentially
        attacked_audio = watermarked_audio.clone()
        for attack in attack_types:
            attacked_audio = self.attack_list[attack](attacked_audio)  # Apply attack in sequence

        # Extract watermark after combined attacks
        extracted_watermark_combined = self.model.ext(attacked_audio)
        binary_extracted_combined = (extracted_watermark_combined > 0.5).float()
        ber_combined = calculate_ber(watermark, binary_extracted_combined)

        # ✅ Use torch.stack to track the combined BER across attacks
        # ✅ Compute Combined Attack BER using torch.stack
        ber_stack = torch.stack([
            torch.tensor(calculate_ber(watermark, (self.model.ext(self.attack_list[attack](watermarked_audio.clone())) > 0.5).float()), device=self.device)
            for attack in attack_types
        ])

        final_combined_ber = torch.mean(ber_stack)  # Compute mean BER across combined attacks

        self.log("train_ber_combined", final_combined_ber, on_epoch=True, prog_bar=True)  # Log combined attack BER

        # ✅ Compute Losses
        g2_loss = refn_loss(audio.squeeze(1), watermarked_audio.squeeze(1))
        g1_loss = extraction_loss(watermark, extracted_watermark)
        total_loss = self.lamda1 * g1_loss + self.lamda2 * g2_loss

        # ✅ Log overall metrics
        self.log("train_total_loss", total_loss, on_epoch=True, prog_bar=True)
        self.log("train_g1_loss", g1_loss, on_epoch=True, prog_bar=True)
        self.log("train_g2_loss", g2_loss, on_epoch=True, prog_bar=True)
        self.log("train_psnr", psnr_val, on_epoch=True, prog_bar=True)
        self.log("train_ber", final_combined_ber, on_epoch=True, prog_bar=True)  # Use combined BER
        self.log("train_ncc", calculate_ncc(watermark, binary_extracted), on_epoch=True, prog_bar=True)

        return total_loss


    def validation_step(self, batch, batch_idx):
        """
        Validation step with attack application and metric logging.
        """
        audio, watermark, _ = batch
        audio = audio.to(self.device)
        watermark = watermark.to(self.device)

        # ✅ Apply Individual Attack and Log PSNR & BER
        attack_type = random.choice(list(self.attack_list.keys()))  # Choose one attack
        watermarked_audio, extracted_watermark = self(audio, watermark, apply_attack=True, attack_type=attack_type)

        # Compute PSNR & BER for individual attack
        binary_extracted = (extracted_watermark > 0.5).float()
        psnr_val = calculate_psnr(audio.squeeze(1), watermarked_audio.squeeze(1))
        ber_val = calculate_ber(watermark, binary_extracted)

        self.log(f"val_ber_{attack_type}", ber_val, on_epoch=True, prog_bar=False)  # Log BER per attack
        self.log(f"val_psnr_{attack_type}", psnr_val, on_epoch=True, prog_bar=False)  # Log PSNR per attack

        # ✅ Apply Combined Attacks and Compute Final BER
        attack_types = random.sample(list(self.attack_list.keys()), k=3)  # Apply 3 attacks sequentially
        attacked_audio = watermarked_audio.clone()
        for attack in attack_types:
            attacked_audio = self.attack_list[attack](attacked_audio)  # Apply attack in sequence

        # Extract watermark after combined attacks
        extracted_watermark_combined = self.model.ext(attacked_audio)
        binary_extracted_combined = (extracted_watermark_combined > 0.5).float()
        ber_combined = calculate_ber(watermark, binary_extracted_combined)

        # ✅ Use torch.stack to track the combined BER across attacks
        # ber_stack = torch.stack([calculate_ber(watermark, (self.model.ext(self.attack_list[attack](watermarked_audio.clone())) > 0.5).float()) for attack in attack_types])
        # final_combined_ber = torch.mean(ber_stack)

        # self.log("val_ber_combined", final_combined_ber, on_epoch=True, prog_bar=True)  # Log combined attack BER

        # ✅ Compute Losses
        g2_loss = refn_loss(audio.squeeze(1), watermarked_audio.squeeze(1))
        g1_loss = extraction_loss(watermark, extracted_watermark)
        total_loss = self.lamda1 * g1_loss + self.lamda2 * g2_loss

        # ✅ Log validation metrics
        self.log("val_total_loss", total_loss, on_epoch=True, prog_bar=True)
        self.log("val_g1_loss", g1_loss, on_epoch=True, prog_bar=True)
        self.log("val_g2_loss", g2_loss, on_epoch=True, prog_bar=True)
        self.log("val_psnr", psnr_val, on_epoch=True, prog_bar=True)
        self.log("val_ber", ber_val, on_epoch=True, prog_bar=True)  # Use combined BER
        self.log("val_ncc", calculate_ncc(watermark, binary_extracted), on_epoch=True, prog_bar=True)

        return {"watermarked_audio": watermarked_audio.detach().cpu()}





        #################################################################################################################################################################
# # ✅ Residual Block for BER Reduction
# class ResidualBlock(nn.Module):
#     def __init__(self, in_channels):
#         super(ResidualBlock, self).__init__()
#         self.conv1 = nn.Conv1d(in_channels, in_channels, kernel_size=3, padding=1)
#         self.bn1 = nn.BatchNorm1d(in_channels)
#         self.relu = nn.ReLU(inplace=True)
#         self.conv2 = nn.Conv1d(in_channels, in_channels, kernel_size=3, padding=1)
#         self.bn2 = nn.BatchNorm1d(in_channels)

#     def forward(self, x):
#         residual = x
#         out = self.conv1(x)
#         out = self.bn1(out)
#         out = self.relu(out)
#         out = self.conv2(out)
#         out = self.bn2(out)
#         out += residual  # Skip connection
#         out = self.relu(out)
#         return out

# # ✅ SE Block for PSNR Preservation
# class SEBlock(nn.Module):
#     def __init__(self, in_channels, reduction=8):
#         super(SEBlock, self).__init__()

#         reduced_channels = max(16, in_channels // reduction)  # Ensure valid size

#         self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

#         # ✅ Fix: Adjust fc1 dynamically to match squeeze shape
#         self.fc1 = nn.Linear(in_channels, reduced_channels, bias=False)  
#         self.relu = nn.ReLU(inplace=True)

#         # ✅ Fix: Adjust fc2 dynamically to match fc1 output
#         self.fc2 = nn.Linear(reduced_channels, in_channels, bias=False)  
#         self.sigmoid = nn.Sigmoid()

#     def forward(self, x):
#         batch, channels, length = x.shape  # Shape: (batch_size, 256, length)

#         squeeze = self.global_avg_pool(x)  # Shape: (batch, channels, 1)
#         squeeze = squeeze.view(batch, channels)  # Shape: (batch, 256)

#         # print(f"DEBUG: squeeze shape before fc1: {squeeze.shape}")  
#         # print(f"DEBUG: Expected fc1 input size: {self.fc1.in_features}")

#         if squeeze.shape[1] != self.fc1.in_features:
#             # print(f"⚠️ Mismatch Detected: Updating fc1 from {self.fc1.in_features} to {squeeze.shape[1]}")
#             reduced_channels = max(16, squeeze.shape[1] // 8)  # Update reduction
#             self.fc1 = nn.Linear(squeeze.shape[1], reduced_channels, bias=False).to(squeeze.device)
#             self.fc2 = nn.Linear(reduced_channels, squeeze.shape[1], bias=False).to(squeeze.device)

#         excitation = self.fc1(squeeze)  # ✅ Fix size mismatch
#         excitation = self.relu(excitation)
#         excitation = self.fc2(excitation)  # ✅ Fix fc2 size mismatch
#         excitation = self.sigmoid(excitation)

#         excitation = excitation.view(batch, channels, 1)  # ✅ Correct reshape

#         return x * excitation  # Apply attention

# models/audio_watermarking.py
import torch
import torch.nn as nn
import torch.nn.functional as F

# Watermark Upscaling Network (from 64 to 16000 samples)
class GeneratorWM(nn.Module):
    def __init__(self):
        super(GeneratorWM, self).__init__()
        self.deconv1 = nn.ConvTranspose1d(
            in_channels=1, out_channels=128,
            kernel_size=4, stride=2, padding=1
        )  # 64 -> 128
        self.bnorm1 = nn.BatchNorm1d(128)

        self.deconv2 = nn.ConvTranspose1d(
            in_channels=128, out_channels=64,
            kernel_size=4, stride=5, padding=0, output_padding=1
        )  # 128 -> 640
        self.bnorm2 = nn.BatchNorm1d(64)

        self.deconv3 = nn.ConvTranspose1d(
            in_channels=64, out_channels=32,
            kernel_size=4, stride=5, padding=1, output_padding=3
        )  # Adjust output_padding to match 3200
        self.bnorm3 = nn.BatchNorm1d(32)

        self.deconv4 = nn.ConvTranspose1d(
            in_channels=32, out_channels=4,
            kernel_size=4, stride=5, padding=1, output_padding=3
        )  # 3200 -> 16000
        # No batch norm on the final layer

    def forward(self, z1):
        """
        Forward pass through the GeneratorWM.
        
        Args:
            z1 (torch.Tensor): Input tensor of shape [batch_size, 1, 64]
        
        Returns:
            torch.Tensor: Upsampled watermark of shape [batch_size, 1, 16000]
        """
        x = z1.view(z1.size(0), 1, -1)  # Ensure shape [batch_size, 1, 64]
        x = F.relu(self.bnorm1(self.deconv1(x)))  # [batch_size, 128, 128]
        x = F.relu(self.bnorm2(self.deconv2(x)))  # [batch_size, 64, 640]
        x = F.relu(self.bnorm3(self.deconv3(x)))  # [batch_size, 32, 3200]
        x = self.deconv4(x)  # [batch_size, 1, 16000]
        return x


# Audio Feature Generation Network
class GeneratorAudio(nn.Module):
    def __init__(self, kernel_size=7):
        super(GeneratorAudio, self).__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=kernel_size, stride=1, padding='same')
        self.bnorm1 = nn.BatchNorm1d(32)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=kernel_size, stride=1, padding='same')
        self.bnorm2 = nn.BatchNorm1d(64)
        self.conv3 = nn.Conv1d(64, 128, kernel_size=kernel_size, stride=1, padding='same')
        self.bnorm3 = nn.BatchNorm1d(128)
        self.conv4 = nn.Conv1d(128, 256, kernel_size=kernel_size, stride=1, padding='same')
        self.bnorm4 = nn.BatchNorm1d(256)
        self.conv5 = nn.Conv1d(256, 512, kernel_size=kernel_size, stride=1, padding='same')

    def forward(self, z2):
        x = z2.view(z2.size(0), -1)
        x = x.view(x.size(0), 1, -1)  # Reshape into 1D sequence for Conv1d
        x = F.relu(self.bnorm1(self.conv1(x)))
        x = F.relu(self.bnorm2(self.conv2(x)))
        x = F.relu(self.bnorm3(self.conv3(x)))
        x = F.relu(self.bnorm4(self.conv4(x)))
        logit = self.conv5(x)
        out = torch.tanh(logit)
        return out, logit
    
#######################################################################################################################
# ✅ Residual Block for BER Reduction
class ResidualBlock(nn.Module):
    def __init__(self, in_channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, in_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(in_channels, in_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(in_channels)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += residual  # Skip connection
        out = self.relu(out)
        return out

# ✅ SE Block for PSNR Preservation
class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=8):
        super(SEBlock, self).__init__()

        reduced_channels = max(16, in_channels // reduction)  # Ensure valid size

        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

        # ✅ Fix: Adjust fc1 dynamically to match squeeze shape
        self.fc1 = nn.Linear(in_channels, reduced_channels, bias=False)  
        self.relu = nn.ReLU(inplace=True)

        # ✅ Fix: Adjust fc2 dynamically to match fc1 output
        self.fc2 = nn.Linear(reduced_channels, in_channels, bias=False)  
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        batch, channels, length = x.shape  # Shape: (batch_size, 256, length)

        squeeze = self.global_avg_pool(x)  # Shape: (batch, channels, 1)
        squeeze = squeeze.view(batch, channels)  # Shape: (batch, 256)

        # print(f"DEBUG: squeeze shape before fc1: {squeeze.shape}")  
        # print(f"DEBUG: Expected fc1 input size: {self.fc1.in_features}")

        if squeeze.shape[1] != self.fc1.in_features:
            # print(f"⚠️ Mismatch Detected: Updating fc1 from {self.fc1.in_features} to {squeeze.shape[1]}")
            reduced_channels = max(16, squeeze.shape[1] // 8)  # Update reduction
            self.fc1 = nn.Linear(squeeze.shape[1], reduced_channels, bias=False).to(squeeze.device)
            self.fc2 = nn.Linear(reduced_channels, squeeze.shape[1], bias=False).to(squeeze.device)

        excitation = self.fc1(squeeze)  # ✅ Fix size mismatch
        excitation = self.relu(excitation)
        excitation = self.fc2(excitation)  # ✅ Fix fc2 size mismatch
        excitation = self.sigmoid(excitation)

        excitation = excitation.view(batch, channels, 1)  # ✅ Correct reshape

        return x * excitation  # Apply attention -->

#######################################################################################################################

# Embedding Network (Embedding Watermark into Audio)
class Generator1Emb(nn.Module):
    def __init__(self, kernel_size=7):
        super(Generator1Emb, self).__init__()
        self.conv_x1 = nn.Conv1d(516, 256, kernel_size=kernel_size, stride=1, padding='same')
        self.conv1 = nn.Conv1d(256, 128, kernel_size=kernel_size, stride=1, padding='same')
        self.bnorm1 = nn.BatchNorm1d(128)
        self.conv2 = nn.Conv1d(128, 32, kernel_size=kernel_size, stride=1, padding='same')
        self.bnorm2 = nn.BatchNorm1d(32)
        self.conv3 = nn.Conv1d(32, 4, kernel_size=kernel_size, stride=1, padding='same')
        self.bnorm3 = nn.BatchNorm1d(4)
        self.conv4 = nn.Conv1d(4, 1, kernel_size=kernel_size, stride=1, padding='same')

    def forward(self, audio, watermark, scaling_factor=0.05):
        # Ensure inputs are float tensors
        audio = audio.float()
        watermark = watermark.float()

        # Apply scaling factor to watermark
        scaled_watermark = watermark * scaling_factor

        # Adjust the dimensions of scaled_watermark to match audio
        if scaled_watermark.size(2) < audio.size(2):
            # Pad the watermark if it's smaller than audio
            padding_size = audio.size(2) - scaled_watermark.size(2)
            scaled_watermark = F.pad(scaled_watermark, (0, padding_size))
        elif scaled_watermark.size(2) > audio.size(2):
            # Truncate the watermark if it's larger than audio
            scaled_watermark = scaled_watermark[:, :, :audio.size(2)]

        # Concatenate audio and scaled watermark
        combined_input = torch.cat((audio, scaled_watermark), dim=1)

        # Process through layers
        x1_conv = F.relu(self.conv_x1(combined_input))
        x = F.relu(self.bnorm1(self.conv1(x1_conv)))
        x = F.relu(self.bnorm2(self.conv2(x)))
        x = F.relu(self.bnorm3(self.conv3(x)))
        logit = self.conv4(x)
        out = logit
        return out, logit


# Extraction Network (Extract Watermark from Watermarked Audio)
class Extraction(nn.Module):
    def __init__(self, in_channel=11, output_size=64, dropout_prob=0.3):
        super(Extraction, self).__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=9, stride=2, padding=4),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 256, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(256, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )
        self.pool = nn.AdaptiveAvgPool1d(output_size)
        self.fc = nn.Linear(64 * output_size, 64)
        self.sigmoid = nn.Sigmoid()  # 시그모이드 활성화 추가

    def forward(self, watermarked_audio):
        watermarked_audio_flatten = watermarked_audio.view(watermarked_audio.size(0)*watermarked_audio.size(1),1,16000)
        x = self.features(watermarked_audio_flatten)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        # x = self.sigmoid(x)  # 시그모이드로 0~1로 정규화
        x = x.unsqueeze(1)
        x = x.view(watermarked_audio.size(0),watermarked_audio.size(1),-1)
        return x

# Full Model: Audio Watermarking (Embedding and Extraction)
class AU_WM(nn.Module):
    def __init__(self, kernel1=7, kernel2=7):
        super(AU_WM, self).__init__()
        self.gen1_wm = GeneratorWM()
        # self.gen1_wm = GeneratorWM(kernel_size=kernel1)
        self.gen1_audio = GeneratorAudio(kernel_size=kernel2)
        self.gen1_emb = Generator1Emb(kernel_size=kernel1)
        self.ext = Extraction(output_size=64)

    def forward(self, audioinput, watermark, scaling_factor=0.5):
        audioinput = audioinput.float()  # Ensure input is float32
        watermark = watermark.float()  # Ensure input is float32
        
        g2_output_audio, _ = self.gen1_audio(audioinput)
        g1_up_output_watermark = self.gen1_wm(watermark)
        watermarked_audio, _ = self.gen1_emb(g2_output_audio, g1_up_output_watermark, scaling_factor=scaling_factor) #watermarked_audio(batch, 1, 16000)
        # attacked_audio = attack_audio(watermarked_audio) #combined_audio.shape (batch, attack_num, 1 , 16000)

        extracted_watermark = self.ext(watermarked_audio)  # attacked_audio :(batch, attack_num, 1 , 16000)
        return watermarked_audio, extracted_watermark  # extracted_watermark : (batch, attack_num, 1, 64)




    
