import sys
import os
import shutil
import yaml
from pprint import pprint
import argparse
import torch
import torchmetrics
import pandas as pd
from torch import nn
from utils.utils import save_model, Struct, set_seed
from datasets.dataset import build_HDF5_feat_dataset, create_data_loaders
from architecture.HFEModel import HFEModel
from engine import train_one_epoch, evaluate
import wandb
import logging
from datetime import datetime
import warnings
from utils.utils import adjust_learning_rate

warnings.filterwarnings("ignore", message="torch.utils._pytree._register_pytree_node is deprecated")

# Set environment variables
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
device = torch.device('cuda')


def get_arguments(config_defaults=None):
    parser = argparse.ArgumentParser('Patch classification training', add_help=True)
    parser.add_argument('--config', dest='config', default='config/CRC_TASK1.yml',
                        help='settings of dataset in yaml format')

    if config_defaults:
        for key, value in config_defaults.items():
            # make sure argparse Parameter names start with double dashes
            if key in ['n_class', 'D_feat', 'D_inner']:
                arg_type = int
            else:
                arg_type = type(value)
            parser.add_argument(f'--{key}', type=arg_type, default=value, help=f'Default from config: {value}')
    else:
        parser.add_argument("--seed", type=int, help="set the random seed to ensure reproducibility")
        parser.add_argument('--wandb_mode', choices=['offline', 'online', 'disabled'],
                            help='the mode of wandb')
        parser.add_argument("--w_loss", type=float, help="weight loss")
        parser.add_argument(
            "--arch", type=str, choices=['HFEModel'],
            help="architecture type"
        )
        parser.add_argument('--val_dir', type=str, default='', help='path to external validation dataset')
        parser.add_argument("--lr", type=float, help="learning rate")
        parser.add_argument("--D_feat", type=int, help="input feat")
        parser.add_argument("--D_inner", type=int, help="middle feat")
        parser.add_argument("--train_ratio", type=float, help="Training set proportion")
        parser.add_argument("--val_ratio", type=float, help="Validation set proportion")
        parser.add_argument("--test_ratio", type=float, help="Test set proportion")
        parser.add_argument("--n_class", type=int, help="Number of categories")
        parser.add_argument("--use_youden", type=int, default=1, help="Whether to use Youden index to find optimal threshold: 1=on, 0=off")
        parser.add_argument("--manual_threshold", type=float, default=0.5, help="Manual threshold, effective when use_youden=0")
        parser.add_argument("--early_stopping", type=int, default=1, help="Whether to enable early stopping: 1=on, 0=off")
        parser.add_argument("--patience", type=int, default=10, help="Early stopping patience: number of consecutive epochs without improvement before stopping")
        parser.add_argument("--min_delta", type=float, default=0.001, help="Minimum change considered as improvement")
        parser.add_argument(
            "--monitor", type=str, default="val_auc",
            choices=["val_auc", "val_acc", "val_f1", "val_loss", "val_youden", 'external_test_auc'],
            help="Metric to monitor for early stopping"
        )
        parser.add_argument("--enable_attention_export", type=int, default=1, help="Whether to enable attention score export: 1=on, 0=off")
        parser.add_argument("--mode", type=str, default="train",
                            choices=["train", "evaluate"],
                            help="Operating mode: train or evaluate")
        parser.add_argument("--checkpoint_path", type=str, default="",
                            help="Pretrained model checkpoint path (only used in evaluate mode)")
        parser.add_argument("--eval_data_dir", type=str, default="",
                            help="Evaluation dataset path (used if different from data_dir)")
    args = parser.parse_args()
    return args


@torch.no_grad()
def calculate_optimal_threshold(net, criterion, data_loader, device, conf):
    """
    Calculate optimal threshold using Youden index, consistent with the method in train_one_epoch.
    """
    net.eval()
    y_pred_raw = []
    y_true = []

    # Collect all predicted and ground truth labels
    for data in data_loader:
        image_patches = data['input'].to(device, dtype=torch.float32)
        labels = data['label']

        # Forward propagation
        try:
            outputs = net(image_patches)

            # CrossEntropyLoss: label needs to be long integer
            labels = labels.long().to(device)

            # Calculate predicted probability
            pred_prob = torch.softmax(outputs, dim=1)[:, 1]

            # Store predictions and labels
            y_pred_raw.append(pred_prob.cpu())
            y_true.append(labels.view(-1).cpu())

        except Exception as e:
            logging.error(f"Error while calculating optimal threshold: {e}")
            continue

    # Check if there are valid predictions
    if not y_pred_raw or not y_true:
        logging.warning("No valid predictions collected, using default threshold 0.5")
        return 0.5

    # Merge all predictions and labels
    y_true = torch.cat(y_true, dim=0)
    y_pred_raw = torch.cat(y_pred_raw, dim=0)

    # Move to device for computation
    y_true = y_true.to(device)
    y_pred_raw = y_pred_raw.to(device)

    # Calculate optimal threshold
    thresholds = torch.linspace(0, 1, 100).to(device)
    best_youden = -1
    best_threshold = 0.5
    best_metrics = {
        'threshold': best_threshold,
        'sensitivity': 0.0,
        'specificity': 0.0,
        'youden': -1.0
    }

    confusion_matrix = torchmetrics.ConfusionMatrix(task='binary', num_classes=2).to(device)
    for threshold in thresholds:
        y_pred = (y_pred_raw >= threshold).long()
        cm = confusion_matrix(y_pred, y_true)
        confusion_matrix.reset()

        tn, fp, fn, tp = cm.flatten()

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        youden = sensitivity + specificity - 1

        if youden > best_youden:
            best_youden = youden
            best_threshold = threshold.item()
            best_metrics = {
                'threshold': threshold.item(),
                'sensitivity': sensitivity.item(),
                'specificity': specificity.item(),
                'youden': youden.item()
            }

    logging.info(f"Optimal threshold result: {best_threshold:.4f}, Youden Index: {best_youden:.4f}")
    logging.info(f"Corresponding sensitivity: {best_metrics['sensitivity']:.4f}, specificity: {best_metrics['specificity']:.4f}")

    return best_threshold


def evaluate_mode(conf, checkpoint_path, run_dir, tables_dir, images_dir, logs_dir):
    """
    Load a pretrained model and evaluate the dataset.

    Args:
        conf: Configuration object
        checkpoint_path: Pretrained model path
        run_dir: Main output directory
        tables_dir: Table output directory
        images_dir: Image output directory
        logs_dir: Log output directory
    """
    device = torch.device('cuda')

    # Prepare dataset - use eval_data_dir if specified, otherwise use data_dir
    data_dir = conf.eval_data_dir if conf.eval_data_dir else conf.data_dir

    logging.info(f"Reading dataset from the following path for evaluation:")
    logging.info(f"Data directory: {data_dir}")
    logging.info(f"External validation set 1: {conf.val_dir}")

    # ============================= Core change: also load the training set =============================
    train_data, val_data, internal_test_data, external_test_split, external_test_split2 = build_HDF5_feat_dataset(
        os.path.join(data_dir),
        os.path.join(conf.val_dir),
        "",  # If there is a third dataset path, put it here; otherwise keep empty string
        conf.seed,
        conf.train_ratio,
        conf.val_ratio,
        conf.test_ratio,
        conf
    )

    train_loader, val_loader, internal_test_loader, external_test_loader, external_test_loader2 = create_data_loaders(
        train_data,
        val_data,
        internal_test_data,
        external_test_split,
        external_test_split2,
        conf
    )

    # Create model
    net = create_model(conf)
    if net is None:
        logging.error(f"Unable to create model {conf.arch}")
        return

    # Load checkpoint
    if os.path.exists(checkpoint_path):
        logging.info(f"Loading model checkpoint: {checkpoint_path}")
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    net.load_state_dict(checkpoint['model_state_dict'])
                    logging.info("Loaded model weights from 'model_state_dict' key")
                elif 'net' in checkpoint:
                    net.load_state_dict(checkpoint['net'])
                    logging.info("Loaded model weights from 'net' key")
                elif 'model' in checkpoint:
                    net.load_state_dict(checkpoint['model'])
                    logging.info("Loaded model weights from 'model' key")
                elif 'state_dict' in checkpoint:
                    net.load_state_dict(checkpoint['state_dict'])
                    logging.info("Loaded model weights from 'state_dict' key")
                elif all(k in checkpoint for k in ['model', 'optimizer', 'epoch']):
                    net.load_state_dict(checkpoint['model'])
                    logging.info("Loaded model weights from full training checkpoint 'model' key")
                else:
                    # Try loading directly
                    try:
                        net.load_state_dict(checkpoint)
                        logging.info("Directly loaded model weights")
                    except Exception as e:
                        logging.error(f"Unrecognized checkpoint format: {e}")
                        logging.info(f"Checkpoint contains the following keys: {list(checkpoint.keys())}")
                        return
            else:
                # Non-dictionary checkpoint
                try:
                    net.load_state_dict(checkpoint)
                    logging.info("Loaded non-dictionary checkpoint")
                except Exception as e:
                    logging.error(f"Failed to load non-dict type checkpoint: {e}")
                    return

            logging.info("Successfully loaded model weights")
        except Exception as e:
            logging.error(f"Error loading model: {e}", exc_info=True)
            return
    else:
        logging.error(f"Checkpoint file does not exist: {checkpoint_path}")
        return

    net.to(device)
    net.eval()

    # Define loss function
    criterion = create_criterion(conf)

    # Set evaluation epoch (for output file naming)
    eval_epoch = 0

    # Get threshold settings
    use_youden = getattr(conf, 'use_youden', 1)
    manual_threshold = getattr(conf, 'manual_threshold', 0.5)

    # ============================= Core change: determine threshold method based on use_youden =============================
    if use_youden == 1:
        logging.info("Calculating optimal threshold using Youden index...")
        # Calculate optimal threshold on the training set first
        if train_loader is not None and len(train_loader) > 0:
            threshold = calculate_optimal_threshold(net, criterion, train_loader, device, conf)
            logging.info(f"Optimal threshold from Youden index: {threshold:.4f}")
        else:
            logging.warning("Training data loader is empty, unable to calculate Youden index threshold, using default threshold 0.5")
            threshold = 0.5
    else:
        # Use manually set threshold
        threshold = manual_threshold
        logging.info(f"Using manually set threshold: {threshold:.4f}")

    logging.info(f"Starting evaluation...")
    logging.info(f"Using threshold: {threshold:.4f} ({'Youden Index' if use_youden == 1 else 'Manual setting'})")

    # Enable attention export
    enable_attention_export = getattr(conf, 'enable_attention_export', 1) == 1

    # ============================= Core change: evaluate on train_loader =============================
    # Same calling convention as val and test below
    if train_loader is not None and len(train_loader) > 0:
        train_auc, train_acc, train_f1, train_loss, train_sensitivity, train_specificity, train_youden = evaluate(
            net, criterion, train_loader, device, conf, 'Train', eval_epoch, tables_dir, images_dir,
            threshold=threshold, enable_attention_export=enable_attention_export
        )
    else:
        train_auc = train_acc = train_f1 = 0
        train_loss = train_sensitivity = train_specificity = train_youden = 0

    # Evaluate validation set
    val_auc, val_acc, val_f1, val_loss, val_sensitivity, val_specificity, val_youden = evaluate(
        net, criterion, val_loader, device, conf, 'Val', eval_epoch,
        tables_dir, images_dir, threshold=threshold,
        enable_attention_export=enable_attention_export
    )

    # Evaluate internal test set (if available)
    if internal_test_loader is not None and len(internal_test_loader) > 0:
        internal_test_auc, internal_test_acc, internal_test_f1, internal_test_loss, \
            internal_test_sensitivity, internal_test_specificity, internal_test_youden = evaluate(
            net, criterion, internal_test_loader, device, conf, 'Internal_Test', eval_epoch,
            tables_dir, images_dir, threshold=threshold,
            enable_attention_export=enable_attention_export
        )
    else:
        internal_test_auc = internal_test_acc = internal_test_f1 = 0
        internal_test_loss = internal_test_sensitivity = internal_test_specificity = internal_test_youden = 0

    # Evaluate external test set 1
    if len(external_test_loader) > 0:
        external_test_auc, external_test_acc, external_test_f1, external_test_loss, \
            external_test_sensitivity, external_test_specificity, external_test_youden = evaluate(
            net, criterion, external_test_loader, device, conf, 'External_Test', eval_epoch,
            tables_dir, images_dir, threshold=threshold,
            enable_attention_export=enable_attention_export
        )
    else:
        external_test_auc = external_test_acc = external_test_f1 = 0
        external_test_loss = external_test_sensitivity = external_test_specificity = external_test_youden = 0


    # Write consolidated evaluation results to CSV
    results = {
        'Dataset': ['Training set', 'Validation set', 'Internal test set', 'External test set 1'],
        'AUC': [train_auc, val_auc, internal_test_auc, external_test_auc],
        'Accuracy': [train_acc, val_acc, internal_test_acc, external_test_acc],
        'F1 Score': [train_f1, val_f1, internal_test_f1, external_test_f1],
        'Sensitivity': [train_sensitivity, val_sensitivity, internal_test_sensitivity, external_test_sensitivity],
        'Specificity': [train_specificity, val_specificity, internal_test_specificity, external_test_specificity],
        'Youden Index': [train_youden, val_youden, internal_test_youden, external_test_youden]
    }

    results_df = pd.DataFrame(results)
    results_path = os.path.join(tables_dir, 'evaluation_results.csv')
    results_df.to_csv(results_path, index=False)

    # Output evaluation results summary
    logging.info("\nEvaluation results summary:")
    logging.info(f"Model used: {checkpoint_path}")
    logging.info(f"Threshold method: {'Youden Index' if use_youden == 1 else 'Manual setting'}")
    logging.info(f"Threshold used: {threshold:.4f}")
    logging.info(f"Detailed results saved to: {results_path}")

    # Print results for each dataset
    logging.info("\nTraining set results:")
    logging.info(f"AUC: {train_auc:.4f}, Accuracy: {train_acc:.4f}, F1: {train_f1:.4f}")
    logging.info(f"Sensitivity: {train_sensitivity:.4f}, Specificity: {train_specificity:.4f}, Youden Index: {train_youden:.4f}")

    logging.info("\nValidation set results:")
    logging.info(f"AUC: {val_auc:.4f}, Accuracy: {val_acc:.4f}, F1: {val_f1:.4f}")
    logging.info(f"Sensitivity: {val_sensitivity:.4f}, Specificity: {val_specificity:.4f}, Youden Index: {val_youden:.4f}")

    if internal_test_loader is not None and len(internal_test_loader) > 0:
        logging.info("\nInternal test set results:")
        logging.info(f"AUC: {internal_test_auc:.4f}, Accuracy: {internal_test_acc:.4f}, F1: {internal_test_f1:.4f}")
        logging.info(
            f"Sensitivity: {internal_test_sensitivity:.4f}, Specificity: {internal_test_specificity:.4f}, Youden Index: {internal_test_youden:.4f}")

    if len(external_test_loader) > 0:
        logging.info("\nExternal test set 1 results:")
        logging.info(f"AUC: {external_test_auc:.4f}, Accuracy: {external_test_acc:.4f}, F1: {external_test_f1:.4f}")
        logging.info(
            f"Sensitivity: {external_test_sensitivity:.4f}, Specificity: {external_test_specificity:.4f}, Youden Index: {external_test_youden:.4f}")


def main():
    # Parse initial args first to locate config path.
    initial_parser = argparse.ArgumentParser(description='Initial parser', add_help=False)
    initial_parser.add_argument('--config', dest='config', default='config/CRC_TASK1.yml',
                                help='settings of dataset in yaml format')
    initial_parser.add_argument('--mode', dest='mode', default='train',
                                help='Operating mode: train or evaluate')
    initial_args, _ = initial_parser.parse_known_args()

    try:
        with open(initial_args.config, 'r', encoding='utf-8') as ymlfile:
            config_from_file = yaml.load(ymlfile, Loader=yaml.FullLoader)
    except Exception as e:
        logging.error(f'Unable to load configuration file: {e}', exc_info=True)
        sys.exit(1)

    args = get_arguments(config_defaults=config_from_file)
    config_from_file.update(vars(args))
    conf = Struct(**config_from_file)

    output_root = 'Output'
    os.makedirs(output_root, exist_ok=True)

    current_time = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.join(output_root, current_time)
    os.makedirs(run_dir, exist_ok=True)

    images_dir = os.path.join(run_dir, 'images')
    tables_dir = os.path.join(run_dir, 'tables')
    models_dir = os.path.join(run_dir, 'models')
    logs_dir = os.path.join(run_dir, 'logs')

    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log_file = os.path.join(logs_dir, 'training.log')
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )

    config_copy_path = os.path.join(run_dir, 'config_copy.yml')
    with open(initial_args.config, 'r', encoding='utf-8') as src, open(config_copy_path, 'w', encoding='utf-8') as dst:
        dst.write(src.read())

    mode = getattr(conf, 'mode', 'train')
    if mode == 'evaluate':
        checkpoint_path = getattr(conf, 'checkpoint_path', '')
        if not checkpoint_path:
            logging.error('Evaluate mode requires --checkpoint_path parameter')
            sys.exit(1)

        logging.info(f'Running evaluate mode, using checkpoint: {checkpoint_path}')
        evaluate_mode(conf, checkpoint_path, run_dir, tables_dir, images_dir, logs_dir)
        return

    # Single-run training path (CV removed).
    wandb.init(
        project='wsi_classification',
        config=config_from_file,
        mode=conf.wandb_mode,
        dir=run_dir,
        name=current_time,
    )
    logging.info('Wandb run dir: %s' % wandb.run.dir)

    ckpt_dir = os.path.join(models_dir)
    os.makedirs(ckpt_dir, exist_ok=True)

    logging.info('Used config:')
    pprint(vars(conf))
    try:
        run_obj = getattr(wandb, 'run', None)
        run_files_dir = getattr(run_obj, 'dir', None)
        if run_files_dir:
            wandb_config_path = os.path.join(run_files_dir, 'config_copy.yml')
            shutil.copy2(config_copy_path, wandb_config_path)
            logging.info('Copied config to wandb files dir: %s', wandb_config_path)
        else:
            logging.warning('Wandb run dir unavailable, skip config copy to wandb files.')
    except Exception as e:
        logging.warning('Failed to copy config into wandb run dir: %s', e)

    set_seed(conf.seed)
    try:
        train_data, val_data, internal_test_data, external_test_split, external_test_split2 = build_HDF5_feat_dataset(
            os.path.join(conf.data_dir), os.path.join(conf.val_dir), '', conf.seed,
            conf.train_ratio, conf.val_ratio, conf.test_ratio, conf
        )
    except Exception as e:
        logging.error(f'Error while building dataset: {e}', exc_info=True)
        sys.exit(1)

    train_loader, val_loader, internal_test_loader, external_test_loader, external_test_loader2 = create_data_loaders(
        train_data, val_data, internal_test_data, external_test_split, external_test_split2, conf
    )

    net = create_model(conf)
    if net is None:
        logging.error(f'Unable to create model {conf.arch}')
        sys.exit(1)
    net.to(device)

    criterion = create_criterion(conf)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, net.parameters()),
                                  lr=conf.lr, weight_decay=conf.wd)

    best_state = {
        'epoch': -1,
        'val_acc': 0,
        'val_auc': 0,
        'val_f1': 0,
        'val_loss': 0.0,
        'val_sensitivity': 0.0,
        'val_specificity': 0.0,
        'val_youden': 0.0,
        'threshold': 0.5,
        'threshold_method': 'manual' if getattr(conf, 'use_youden', 1) == 0 else 'youden_index',
    }

    early_stopping_enabled = getattr(conf, 'early_stopping', 1) == 1
    patience = getattr(conf, 'patience', 10)
    min_delta = getattr(conf, 'min_delta', 0.001)
    monitor = getattr(conf, 'monitor', 'val_auc')
    wait = 0
    best_monitor_value = float('-inf')
    if monitor == 'val_loss':
        best_monitor_value = float('inf')

    logging.info(
        f'Early stopping config: enabled={early_stopping_enabled}, patience={patience}, min_delta={min_delta}, monitor={monitor}')

    for epoch in range(conf.train_epoch):
        lr = adjust_learning_rate(optimizer, epoch, conf)
        logging.info(f'Epoch {epoch + 1}/{conf.train_epoch} starting training')

        threshold_method = 'Youden Index' if getattr(conf, 'use_youden', 1) == 1 else 'Manual setting'
        logging.info(f'Using {threshold_method} to determine threshold')

        if getattr(conf, 'use_youden', 1) == 0:
            logging.info(f'Manual threshold is: {conf.manual_threshold}')

        enable_attention_export = getattr(conf, 'enable_attention_export', 1) == 1

        (train_loss, train_auc, train_acc, train_f1, train_sensitivity,
         train_specificity, train_youden, optimal_threshold) = train_one_epoch(
            net, criterion, train_loader, optimizer, device, epoch, conf,
            tables_dir, images_dir, enable_attention_export=enable_attention_export
        )

        logging.info(f'Threshold used: {optimal_threshold:.4f}')

        val_auc, val_acc, val_f1, val_loss, val_sensitivity, val_specificity, val_youden = evaluate(
            net, criterion, val_loader, device, conf, 'Val', epoch,
            tables_dir, images_dir, threshold=optimal_threshold,
            enable_attention_export=enable_attention_export
        )

        if conf.wandb_mode != 'disabled':
            wandb.config.update({
                'loss_function': conf.lossindex,
                'w_loss': getattr(conf, 'w_loss', 1),
                'threshold_method': 'youden_index' if getattr(conf, 'use_youden', 1) == 1 else 'manual',
            }, allow_val_change=True)

            log_dict = {
                'epoch': epoch + 1,
                'learning_rate': lr,
                'threshold': optimal_threshold,
                'threshold_method': 'youden_index' if getattr(conf, 'use_youden', 1) == 1 else 'manual',
                'train_loss': train_loss,
                'train_auc': train_auc,
                'train_acc': train_acc,
                'train_f1': train_f1,
                'train_sensitivity': train_sensitivity,
                'train_specificity': train_specificity,
                'train_youden': train_youden,
                'val_loss': val_loss,
                'val_auc': val_auc,
                'val_acc': val_acc,
                'val_f1': val_f1,
                'val_sensitivity': val_sensitivity,
                'val_specificity': val_specificity,
                'val_youden': val_youden,
            }

            wandb.log(log_dict, commit=True)

        if val_auc > best_state.get('val_auc', 0):
            best_state['epoch'] = epoch
            best_state['val_auc'] = val_auc
            best_state['val_acc'] = val_acc
            best_state['val_f1'] = val_f1
            best_state['val_loss'] = val_loss
            best_state['val_sensitivity'] = val_sensitivity
            best_state['val_specificity'] = val_specificity
            best_state['val_youden'] = val_youden
            best_state['threshold'] = optimal_threshold
            best_state['threshold_method'] = 'youden_index' if getattr(conf, 'use_youden', 1) == 1 else 'manual'

            best_save_path = os.path.join(ckpt_dir, 'checkpoint-best.pth')
            save_model(conf=conf, model=net, optimizer=optimizer, epoch=epoch, save_path=best_save_path)
            logging.info(f'New best val_auc: {val_auc:.3f} at epoch {epoch + 1}, saving checkpoint-best.pth')

        if early_stopping_enabled:
            current_value = locals().get(monitor, 0)
            improved = False
            if monitor == 'val_loss':
                if current_value < best_monitor_value - min_delta:
                    improved = True
                    best_monitor_value = current_value
            else:
                if current_value > best_monitor_value + min_delta:
                    improved = True
                    best_monitor_value = current_value

            if improved:
                wait = 0
                logging.info(f'Monitor {monitor} improved to {current_value:.4f}')
            else:
                wait += 1
                logging.info(f'Monitor {monitor} did not improve, wait count: {wait}/{patience}')
                if wait >= patience:
                    logging.info(f'Early stopping triggered! No improvement in {monitor} for {patience} consecutive epochs')
                    break

        logging.info(f'Epoch {epoch + 1}/{conf.train_epoch} finished\n')

    last_ckpt_path = os.path.join(ckpt_dir, 'checkpoint-last.pth')
    save_model(conf=conf, model=net, optimizer=optimizer, epoch=epoch, save_path=last_ckpt_path)
    logging.info(f'Saved last model checkpoint to {last_ckpt_path}')

    logging.info('Best epoch result (validation):')
    logging.info(f'Threshold method: {best_state["threshold_method"]}')
    logging.info(f'Threshold used: {best_state["threshold"]:.4f}')
    logging.info(best_state)
    pprint(best_state)

    if early_stopping_enabled and epoch < conf.train_epoch - 1:
        logging.info(f'Due to early stopping, training ended at epoch {epoch + 1}, out of {conf.train_epoch} planned epochs')
        if conf.wandb_mode != 'disabled':
            wandb.log({'early_stopped': True, 'early_stopped_epoch': epoch + 1})
    else:
        if conf.wandb_mode != 'disabled':
            wandb.log({'early_stopped': False, 'completed_all_epochs': True})

    # --- Post-training evaluation: load best model and run test once ---
    best_ckpt_path = os.path.join(ckpt_dir, 'checkpoint-best.pth')
    if os.path.exists(best_ckpt_path):
        logging.info(f'Loading best model from {best_ckpt_path} for final test evaluation...')
        best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        net.load_state_dict(best_ckpt['model'])
        net.eval()

        best_threshold = best_state.get('threshold', 0.5)
        best_epoch = best_state.get('epoch', -1)
        logging.info(f'Best model from epoch {best_epoch + 1}, using threshold {best_threshold:.4f}')

        final_test_results = {}

        if conf.test_ratio > 0 and internal_test_loader is not None:
            logging.info('Running final Internal Test evaluation...')
            (internal_test_auc, internal_test_acc, internal_test_f1, internal_test_loss,
             internal_test_sensitivity, internal_test_specificity, internal_test_youden) = evaluate(
                net, criterion, internal_test_loader, device, conf, 'Internal_Test', best_epoch,
                tables_dir, images_dir, threshold=best_threshold
            )
            final_test_results.update({
                'internal_test_auc': internal_test_auc,
                'internal_test_acc': internal_test_acc,
                'internal_test_f1': internal_test_f1,
                'internal_test_loss': internal_test_loss,
                'internal_test_sensitivity': internal_test_sensitivity,
                'internal_test_specificity': internal_test_specificity,
                'internal_test_youden': internal_test_youden,
            })

        logging.info('Running final External Test evaluation...')
        (external_test_auc, external_test_acc, external_test_f1, external_test_loss,
         external_test_sensitivity, external_test_specificity, external_test_youden) = evaluate(
            net, criterion, external_test_loader, device, conf, 'External_Test', best_epoch,
            tables_dir, images_dir, threshold=best_threshold,
            enable_attention_export=enable_attention_export
        )
        final_test_results.update({
            'external_test_auc': external_test_auc,
            'external_test_acc': external_test_acc,
            'external_test_f1': external_test_f1,
            'external_test_loss': external_test_loss,
            'external_test_sensitivity': external_test_sensitivity,
            'external_test_specificity': external_test_specificity,
            'external_test_youden': external_test_youden,
        })

        logging.info('=== Final Test Results (best model) ===')
        logging.info(final_test_results)
        pprint(final_test_results)

        if conf.wandb_mode != 'disabled':
            wandb.log(final_test_results, commit=True)
    else:
        logging.warning(f'Best checkpoint not found at {best_ckpt_path}, skipping final test evaluation.')

    if conf.wandb_mode != 'disabled':
        wandb.finish()

def create_model(conf):
    if conf.arch == 'HFEModel':
        return HFEModel(conf).to(device)
    else:
        logging.error(f"Architecture {conf.arch} does not exist.")
        return None


def create_criterion(conf):
    """Fixed use of CrossEntropyLoss."""
    if getattr(conf, 'lossindex', 'CrossEntropyLoss') != 'CrossEntropyLoss':
        raise ValueError("This training script now only supports lossindex='CrossEntropyLoss'.")

    if hasattr(conf, 'w_loss') and conf.w_loss != 1:
        if conf.n_class == 2:
            weights = torch.tensor([1.0, conf.w_loss], device=device)
        else:
            weights = torch.ones(conf.n_class, device=device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        logging.info(f"Using weighted CrossEntropyLoss, weights: {weights}")
    else:
        criterion = nn.CrossEntropyLoss()
        logging.info("Using standard CrossEntropyLoss, no weights")

    return criterion


def handle_exception(exc_type, exc_value, exc_traceback):
    if issubclass(exc_type, KeyboardInterrupt):
        # For keyboard interrupt, use default handling
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return
    # Log uncaught exceptions with stack trace
    logging.error("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))


# Set global exception handler
sys.excepthook = handle_exception

if __name__ == '__main__':
    main()
