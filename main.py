import os
import wandb
import random
from pytorch_lightning.loggers import WandbLogger
import sys  # For redirecting stdout and stderr
import torch
from datetime import datetime
import logging
import argparse
import numpy as np
import matplotlib.pyplot as plt
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from data.datamodule import AudioWatermarkingDataModule
from models.lightning_model import AudioWatermarkingModel
from utils.audio_utils import save_audio
from utils.earlystop_callback import EarlyStoppingByOverfitting  #EarlyStoppingByBER #
# from utils.earlystop_callback import EarlyStoppingByBER
# from utils.plot_utils import plot_watermarks, plot_metrics
# from utils.plot_callback import PlotMetricsCallback
# from utils.save_sample_callback import SaveSampleCallback
from utils.log_metrics_callback import LogMetricsCallback
from utils.setup_logger import setup_logging
from all_result.save_attack import save_attacked_audio

def setup_logging(trial_dir, timestamp):
    log_filename = f"training_{timestamp}.log"
    log_path = os.path.join(trial_dir, 'logs', log_filename)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logging.basicConfig(
        filename=log_path,
        filemode='w',
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    # Redirect console logs to the log file
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console.setFormatter(formatter)
    logging.getLogger('').addHandler(console)
    return log_path

def main():
    parser = argparse.ArgumentParser(description="Audio Watermarking with PyTorch Lightning")
    parser.add_argument('--mode', type=str, choices=['train', 'demo'], default='train', help='Mode: train or demo')
    parser.add_argument('--data_dir', type=str, required=True, help='Path to the directory containing prepared NumPy audio chunks.')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size for training')
    parser.add_argument('--max_epochs', type=int, default=1000, help='Maximum number of epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--checkpoint_path', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--results_dir', type=str, default='version2_Result', help='Directory to save results')

    # New arguments for lambda1, lambda2, and scaling_factor
    parser.add_argument('--lambda1', type=float, default=1.0, help='Weight for loss component 1')
    parser.add_argument('--lambda2', type=float, default=1.0, help='Weight for loss component 2')
    parser.add_argument('--scaling_factor', type=float, default=1.0, help='Scaling factor for specific parameters')
    parser.add_argument('--optimizer', type=str, choices=['adam', 'nadam', 'sgd', 'radam'], default='adam',
                        help='Optimizer to use: adam, nadam, sgd, or radam')

    args = parser.parse_args()
    
    # Create results directory with current timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    trial_dir = os.path.join(args.results_dir, timestamp)
    os.makedirs(trial_dir, exist_ok=True)

    # Setup logging
    log_path = setup_logging(trial_dir, timestamp)
    logging.info("Starting Audio Watermarking")
    logging.info(f"Mode: {args.mode}")

    # Initialize wandb
    run_name = f"experiment_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    wandb.login()
    wandb.init(
        project="audio_watermarking_dl",  # Replace with your wandb project name
        name=run_name,
        resume="allow",
        config={
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "max_epochs": args.max_epochs,
            "lambda1": args.lambda1,
            "lambda2": args.lambda2,
            "scaling_factor": args.scaling_factor,
            "optimizer": args.optimizer
        }
    )
    logging.info(f"Initialized wandb for project: {wandb.run.project}")

    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision('medium')

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,  # Log level
        format="%(asctime)s - %(levelname)s - %(message)s",  # Log format
        handlers=[
            logging.FileHandler(log_path),  # Log to file
            logging.StreamHandler()  # Log to console
        ]
    )

    if args.mode == 'train':
        # Initialize DataModule
        data_module = AudioWatermarkingDataModule(
            prepared_data_dir=args.data_dir,
            batch_size=args.batch_size
        )
        data_module.setup()

        # Initialize model
        model = AudioWatermarkingModel(learning_rate=args.learning_rate)

        wandb_logger = WandbLogger(
            project="My CNN Model",  # Use the EXACT project name
            entity="your_wandb_username",  # Replace with your W&B username or team
            name=f"Run_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}",
            save_dir=trial_dir
        )

        # Log hyperparameters
        wandb_logger.experiment.config.update({
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "max_epochs": args.max_epochs,
            "lambda1": args.lambda1,
            "lambda2": args.lambda2,
            "scaling_factor": args.scaling_factor,
            "optimizer": args.optimizer
        })

        # Setup logger
        logger = TensorBoardLogger(save_dir=trial_dir, name='tb_logs')

        # Setup checkpoint callback
        checkpoint_callback = ModelCheckpoint(
            dirpath=os.path.join(trial_dir, 'checkpoints'),
            filename='best_model',
            save_top_k=3,
            verbose=True,
            monitor='val_total_loss',
            mode='min'
        )

        # Learning rate monitor
        lr_monitor = LearningRateMonitor(logging_interval='epoch')

        # Setup plot callback
        # plot_callback = PlotMetricsCallback(
        #     save_dir=os.path.join(trial_dir, 'plots')
        # )
        # save_sample_callback = SaveSampleCallback(save_dir=os.path.join(trial_dir, "samples"), sample_idx=0)
        log_metrics_callback = LogMetricsCallback()

        os.makedirs(os.path.join(trial_dir, 'plots'), exist_ok=True)

        early_stop_callback = EarlyStoppingByOverfitting(patience=1500, min_delta=0.0, monitor='val_total_loss')

        # early_stop_callback = EarlyStoppingByBER(patience=5, monitor='val_ber', min_ber=0.001)

        #plot_callback, save_sample_callback, 
        # Initialize trainer
        trainer = pl.Trainer(
            max_epochs=args.max_epochs,
            logger=wandb_logger,
            callbacks=[checkpoint_callback, lr_monitor, log_metrics_callback, early_stop_callback],
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1 if torch.cuda.is_available() else None,
            enable_progress_bar=True,
            default_root_dir=trial_dir,
            log_every_n_steps=5,
            gradient_clip_val=1.0,
            num_sanity_val_steps=0

        )

        # Resume from checkpoint if provided
        if args.checkpoint_path:
            logging.info(f"Resuming from checkpoint: {args.checkpoint_path}")
            trainer.fit(model, datamodule=data_module, ckpt_path=args.checkpoint_path)
        else:
            trainer.fit(model, datamodule=data_module)

        # Save the final model
        final_model_path = os.path.join(trial_dir, 'checkpoints', 'final_model.ckpt')
        trainer.save_checkpoint(final_model_path)

        

################### ✅ Evaluate attacks on the trained model############################################
        # logging.info("🔍 Evaluating Attacks on Watermarked Audio after training...")  #from here edit
        # # Fetch a sample audio from the dataset for testing
        # original_audio, watermarked_audio, sr, original_watermark = data_module.get_sample_for_evaluation()

        # # Evaluate attacks and log results
        # ber_results = evaluate_attacks_and_log(model, original_audio, watermarked_audio, sr, original_watermark)

        # # Log BER results in WandB
        # wandb.log(ber_results)

        # # Print results for debugging
        # logging.info("✅ Attack Evaluation Completed. BER Results:")
        # for attack, ber in ber_results.items():
        #     logging.info(f"{attack}: {ber:.5f}") # to here edit
 ########################################################################################

        # Log the final model with W&B Artifacts
        artifact = wandb.Artifact(name="final_model", type="model")
        artifact.add_file(final_model_path)
        wandb_logger.experiment.log_artifact(artifact)

        logging.info(f"Training completed. Final model saved at {final_model_path}")

    elif args.mode == 'demo':
        logging.info("Demo mode is not implemented yet.")
        print("TODO")

if __name__ == "__main__":
    main()
