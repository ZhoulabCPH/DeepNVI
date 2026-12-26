import numpy as np
import torch
import pandas as pd
import os
import seaborn as sns
import matplotlib.pyplot as plt
from utils.utils import MetricLogger, SmoothedValue, adjust_learning_rate
import torchmetrics
import logging
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from scipy import stats


def plot_roc_curve(y_true, y_pred_prob, header, epoch, threshold, save_path, method="Youden Index"):
    """
    Plot ROC curve with threshold method info, optimal threshold marker, and confidence intervals.
    Uses the DeLong method to compute AUC confidence interval, consistent with R pROC package.
    """
    # Convert method name to English display
    method_name = "Youden Index" if method == "Youden Index" else "Manual Setting"

    # Ensure data is on CPU and converted to numpy
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred_prob, torch.Tensor):
        y_pred_prob = y_pred_prob.cpu().numpy()

    # Compute ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_prob)
    roc_auc = auc(fpr, tpr)

    # Compute AUC confidence interval using DeLong method
    def compute_midrank(x):
        """Compute midrank"""
        J = np.argsort(x)
        Z = x[J]
        N = len(x)
        T = np.zeros(N, dtype=float)
        i = 0
        while i < N:
            j = i
            while j < N and Z[j] == Z[i]:
                j += 1
            T[i:j] = 0.5 * (i + j - 1)
            i = j
        T2 = np.empty(N, dtype=float)
        T2[J] = T + 1
        return T2

    def delong_roc_variance(ground_truth, predictions):
        """
        Compute AUC variance using DeLong method.
        Reference: DeLong et al. (1988) Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves
        """
        n1 = np.sum(ground_truth == 1)
        n2 = np.sum(ground_truth == 0)

        # Compute ranks
        order = predictions.argsort()
        label_1_count = 0
        ranked_pred = np.zeros(len(predictions))

        for i in range(len(order)):
            if ground_truth[order[i]] == 1:
                label_1_count += 1
            ranked_pred[order[i]] = i + 1

        # Compute mean ranks for positive and negative samples
        pos_ranks = ranked_pred[ground_truth == 1]
        neg_ranks = ranked_pred[ground_truth == 0]

        # Compute U statistic
        U1 = np.sum(pos_ranks) - n1 * (n1 + 1) / 2
        U2 = n1 * n2 - U1

        # Compute AUC
        auc_value = U1 / (n1 * n2)

        # Compute variance components
        V10 = np.zeros(n2)
        V01 = np.zeros(n1)

        for i in range(n1):
            V01[i] = np.sum(neg_ranks < pos_ranks[i]) / n2

        for i in range(n2):
            V10[i] = np.sum(pos_ranks > neg_ranks[i]) / n1

        S10 = np.var(V10, ddof=1)
        S01 = np.var(V01, ddof=1)

        # DeLong variance estimate
        var = (S10 / n2 + S01 / n1)

        return auc_value, var

    # Compute DeLong AUC and variance
    auc_delong, auc_var = delong_roc_variance(y_true, y_pred_prob)
    auc_std = np.sqrt(auc_var)

    # Compute 95% confidence interval (normal approximation)
    alpha = 0.05
    z_score = stats.norm.ppf(1 - alpha / 2)
    confidence_lower = roc_auc - z_score * auc_std
    confidence_upper = roc_auc + z_score * auc_std

    # Clamp confidence interval to [0, 1]
    confidence_lower = max(0, confidence_lower)
    confidence_upper = min(1, confidence_upper)

    # Bootstrap ROC curve confidence band
    n_bootstraps = 2000  # Increase bootstrap iterations for better accuracy
    rng_seed = 42

    rng = np.random.RandomState(rng_seed)
    tprs = []
    base_fpr = np.linspace(0, 1, 101)

    for i in range(n_bootstraps):
        # Stratified bootstrap sampling to maintain positive/negative ratio
        pos_indices = np.where(y_true == 1)[0]
        neg_indices = np.where(y_true == 0)[0]

        # Bootstrap positive and negative samples separately
        pos_sample = rng.choice(pos_indices, size=len(pos_indices), replace=True)
        neg_sample = rng.choice(neg_indices, size=len(neg_indices), replace=True)

        # Combine samples
        indices = np.concatenate([pos_sample, neg_sample])

        fpr_boot, tpr_boot, _ = roc_curve(y_true[indices], y_pred_prob[indices])
        tpr_boot_interp = np.interp(base_fpr, fpr_boot, tpr_boot)
        tpr_boot_interp[0] = 0.0
        tprs.append(tpr_boot_interp)

    tprs = np.array(tprs)
    mean_tprs = tprs.mean(axis=0)
    std_tprs = tprs.std(axis=0)

    # Use 2.5% and 97.5% percentiles as confidence bands
    tprs_upper = np.percentile(tprs, 97.5, axis=0)
    tprs_lower = np.percentile(tprs, 2.5, axis=0)

    # Find the point closest to the used threshold
    distances = np.abs(thresholds - threshold)
    closest_idx = np.argmin(distances)

    # Use context manager to ensure consistent font settings
    with plt.rc_context({
        'font.size': 12,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'legend.fontsize': 11,
        'font.family': 'DejaVu Sans',
        'font.weight': 'normal'
    }):
        # Create figure
        fig, ax = plt.subplots(figsize=(8, 6))

        # Draw confidence band
        ax.fill_between(base_fpr, tprs_lower, tprs_upper,
                        color='#2E86AB', alpha=0.2,
                        label='95% Confidence interval')

        # Draw ROC curve
        ax.plot(fpr, tpr, color='#2E86AB', linewidth=2,
                label=f'ROC curve (AUC = {roc_auc:.3f} [{confidence_lower:.3f}-{confidence_upper:.3f}])')

        # Draw diagonal line
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5)

        # Mark the operating point at the used threshold
        ax.scatter(fpr[closest_idx], tpr[closest_idx],
                   color='red', s=100, zorder=5,
                   label=f'Operating point (threshold={threshold:.3f})')

        # Add vertical and horizontal lines for the threshold point
        ax.vlines(fpr[closest_idx], 0, tpr[closest_idx],
                  colors='red', linestyles='dotted', alpha=0.5)
        ax.hlines(tpr[closest_idx], 0, fpr[closest_idx],
                  colors='red', linestyles='dotted', alpha=0.5)

        # Set title and labels
        ax.set_title(f'ROC Curve - {header} - Epoch {epoch}\n' +
                     f'Threshold: {threshold:.3f} (determined by {method_name})',
                     fontsize=14, fontweight='bold')
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)

        # Set axis range
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])

        # Add grid
        ax.grid(True, alpha=0.3)

        # Add legend
        ax.legend(loc='lower right', fontsize=11)

        # Adjust layout
        plt.tight_layout()

        # Save PNG format
        plt.savefig(save_path, bbox_inches='tight', dpi=300, facecolor='white', edgecolor='none')

        # Also save PDF format
        pdf_save_path = save_path.replace('.png', '.pdf')
        plt.savefig(pdf_save_path, bbox_inches='tight', dpi=300, format='pdf', facecolor='white', edgecolor='none')

        plt.close(fig)


def plot_prc_curve(y_true, y_pred_prob, header, epoch, threshold, save_path, method="Youden Index"):
    """
    Plot Precision-Recall curve with threshold method info, optimal threshold marker, and confidence intervals.
    """
    # Convert method name to English display
    method_name = "Youden Index" if method == "Youden Index" else "Manual Setting"

    # Ensure data is on CPU and converted to numpy
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred_prob, torch.Tensor):
        y_pred_prob = y_pred_prob.cpu().numpy()

    # Compute PR curve
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_prob)
    avg_precision = average_precision_score(y_true, y_pred_prob)

    # Bootstrap confidence interval (stratified sampling)
    n_bootstraps = 2000
    rng_seed = 42
    bootstrapped_scores = []

    rng = np.random.RandomState(rng_seed)

    for i in range(n_bootstraps):
        # Stratified bootstrap sampling
        pos_indices = np.where(y_true == 1)[0]
        neg_indices = np.where(y_true == 0)[0]

        pos_sample = rng.choice(pos_indices, size=len(pos_indices), replace=True)
        neg_sample = rng.choice(neg_indices, size=len(neg_indices), replace=True)

        indices = np.concatenate([pos_sample, neg_sample])

        score = average_precision_score(y_true[indices], y_pred_prob[indices])
        bootstrapped_scores.append(score)

    # Compute confidence interval using percentile method
    confidence_lower = np.percentile(bootstrapped_scores, 2.5)
    confidence_upper = np.percentile(bootstrapped_scores, 97.5)

    # Compute PR curve confidence band
    precisions = []
    base_recall = np.linspace(0, 1, 101)

    for i in range(n_bootstraps):
        # Stratified bootstrap sampling
        pos_indices = np.where(y_true == 1)[0]
        neg_indices = np.where(y_true == 0)[0]

        pos_sample = rng.choice(pos_indices, size=len(pos_indices), replace=True)
        neg_sample = rng.choice(neg_indices, size=len(neg_indices), replace=True)

        indices = np.concatenate([pos_sample, neg_sample])

        precision_boot, recall_boot, _ = precision_recall_curve(y_true[indices], y_pred_prob[indices])
        # Reverse arrays for interpolation (since recall is decreasing)
        precision_boot = precision_boot[::-1]
        recall_boot = recall_boot[::-1]

        # Ensure recall_boot includes 0 and 1
        if recall_boot[0] != 0:
            recall_boot = np.concatenate([[0], recall_boot])
            precision_boot = np.concatenate([[precision_boot[0]], precision_boot])
        if recall_boot[-1] != 1:
            recall_boot = np.concatenate([recall_boot, [1]])
            precision_boot = np.concatenate([precision_boot, [0]])

        precision_interp = np.interp(base_recall, recall_boot, precision_boot)
        precisions.append(precision_interp)

    precisions = np.array(precisions)

    # Compute confidence bands using percentile method
    precisions_upper = np.percentile(precisions, 97.5, axis=0)
    precisions_lower = np.percentile(precisions, 2.5, axis=0)

    # Find the point closest to the used threshold
    distances = np.abs(thresholds - threshold)
    closest_idx = np.argmin(distances)

    # Use context manager to ensure consistent font settings
    with plt.rc_context({
        'font.size': 12,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'legend.fontsize': 11,
        'font.family': 'DejaVu Sans',
        'font.weight': 'normal'
    }):
        # Create figure
        fig, ax = plt.subplots(figsize=(8, 6))

        # Draw confidence band
        ax.fill_between(base_recall, precisions_lower, precisions_upper,
                        color='#A23B72', alpha=0.2,
                        label='95% Confidence interval')

        # Draw PR curve
        ax.plot(recall, precision, color='#A23B72', linewidth=2,
                label=f'PR curve (AP = {avg_precision:.3f} [{confidence_lower:.3f}-{confidence_upper:.3f}])')

        # Mark the operating point at the used threshold
        ax.scatter(recall[closest_idx], precision[closest_idx],
                   color='red', s=100, zorder=5,
                   label=f'Operating point (threshold={threshold:.3f})')

        # Add vertical and horizontal lines for the threshold point
        ax.vlines(recall[closest_idx], 0, precision[closest_idx],
                  colors='red', linestyles='dotted', alpha=0.5)
        ax.hlines(precision[closest_idx], 0, recall[closest_idx],
                  colors='red', linestyles='dotted', alpha=0.5)

        # Calculate and draw baseline (random classifier)
        no_skill = np.sum(y_true) / len(y_true)
        ax.hlines(no_skill, 0, 1, colors='k', linestyles='dashed', alpha=0.5,
                  label=f'No skill (baseline = {no_skill:.3f})')

        # Set title and labels
        ax.set_title(f'Precision-Recall Curve - {header} - Epoch {epoch}\n' +
                     f'Threshold: {threshold:.3f} (determined by {method_name})',
                     fontsize=14, fontweight='bold')
        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)

        # Set axis range
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])

        # Add grid
        ax.grid(True, alpha=0.3)

        # Add legend
        ax.legend(loc='lower left', fontsize=11)

        # Adjust layout
        plt.tight_layout()

        # Save PNG format
        plt.savefig(save_path, bbox_inches='tight', dpi=300, facecolor='white', edgecolor='none')

        # Also save PDF format
        pdf_save_path = save_path.replace('.png', '.pdf')
        plt.savefig(pdf_save_path, bbox_inches='tight', dpi=300, format='pdf', facecolor='white', edgecolor='none')

        plt.close(fig)


def plot_roc_prc_curves(y_true, y_pred_prob, header, epoch, threshold, images_dir, method="Youden Index"):
    """
    Generate and save both ROC and PRC curves simultaneously, ensuring font consistency with confidence intervals.
    """
    # ROC curve filename
    roc_filename = f"{header.lower()}_roc_curve_epoch_{epoch}.png"
    roc_save_path = os.path.join(images_dir, roc_filename)

    # PRC curve filename
    prc_filename = f"{header.lower()}_prc_curve_epoch_{epoch}.png"
    prc_save_path = os.path.join(images_dir, prc_filename)

    # Plot ROC curve
    plot_roc_curve(y_true, y_pred_prob, header, epoch, threshold, roc_save_path, method)
    logging.info(f'Saved ROC curve to {roc_save_path}')

    # Plot PRC curve
    plot_prc_curve(y_true, y_pred_prob, header, epoch, threshold, prc_save_path, method)
    logging.info(f'Saved PRC curve to {prc_save_path}')



def loss_forward_and_backward_HFEModel(net, image_patches, labels, criterion, conf,
                                         device, optimizer, metric_logger, log_writer=None):
    """
    HFEModel forward and backward propagation loss computation, with attention output support.
    """
    # Move image patches to device (if not already moved)
    if image_patches.device != device:
        image_patches = image_patches.to(device)

    # CrossEntropyLoss: label needs to be long integer
    labels = labels.long().to(device)

    # Forward pass with instance evaluation and attention
    forward_result = net(image_patches, labels, instance_eval=True, return_attention=True)

    if len(forward_result) == 3:
        logits, instance_loss, attention_values = forward_result
    elif len(forward_result) == 2:
        logits, instance_loss = forward_result
        attention_values = None
    else:
        logits = forward_result
        instance_loss = torch.tensor(0.0).to(device)
        attention_values = None

    # Calculate loss
    loss = criterion(logits, labels)

    # Calculate total loss
    total_loss = conf.w_loss * loss + (1 - conf.w_loss) * instance_loss

    # Backpropagation
    total_loss.backward()

    # Reuse logits from the first forward pass (no need for a second forward pass)
    with torch.no_grad():
        pred_prob = torch.softmax(logits.detach(), dim=1)[:, 1]

    # Update metrics
    metric_logger.update(lr=optimizer.param_groups[0]['lr'])
    metric_logger.update(bag_loss=loss.item())
    metric_logger.update(instance_loss=instance_loss.item())

    if log_writer is not None:
        log_writer.log('bag_loss', loss, commit=False)
        log_writer.log('instance_loss', instance_loss)

    # Return loss, predicted probability, and attention values
    return loss, pred_prob, attention_values


def export_attention_scores(attention, coords, slide_id, tables_dir, epoch, dataset_type, model_type='unknown'):
    """
    Export attention scores to CSV file.

    Args:
        attention: Attention weight tensor
        coords: Coordinate tensor
        slide_id: Slide ID
        tables_dir: Table save directory
        epoch: Current epoch
        dataset_type: Dataset type (train, val, external_test, external_test2)
        model_type: Model type
    """

    # Create attention_score base directory
    attention_dir = os.path.join(tables_dir, 'attention_score')
    os.makedirs(attention_dir, exist_ok=True)

    # Create epoch subdirectory
    epoch_dir = os.path.join(attention_dir, f'epoch_{epoch}')
    os.makedirs(epoch_dir, exist_ok=True)

    # Create dataset type subdirectory
    dataset_dir = os.path.join(epoch_dir, dataset_type)
    os.makedirs(dataset_dir, exist_ok=True)

    try:
        # If attention value is None, log warning and return
        if attention is None:
            logging.warning(f"Cannot export attention for {model_type} model {slide_id}, attention value is None")
            return

        # Handle attention value - convert to numpy array
        attention_np = None
        if isinstance(attention, torch.Tensor):
            attention = attention.detach()
            # Convert Tensor to numpy array
            if attention.device != torch.device('cpu'):
                attention = attention.cpu()

            # Process according to attention shape
            if len(attention.shape) == 3:  # [batch, n_token, n_patches]
                attention_np = attention.mean(dim=1).numpy()
            elif len(attention.shape) == 2:  # [n_token, n_patches] or [batch, n_patches]
                if attention.shape[0] == 1:
                    attention_np = attention[0].numpy()
                else:
                    attention_np = attention.mean(dim=0).numpy()
            else:
                attention_np = attention.numpy()
        else:
            logging.warning(f"Cannot export attention for {slide_id}, unsupported attention type: {type(attention)}")
            return

        # Process coordinates
        if coords is None:
            logging.warning(f"Cannot export attention for {slide_id}, coordinates are None")
            return

        coords_np = None
        if isinstance(coords, torch.Tensor):
            coords = coords.detach()
            if coords.device != torch.device('cpu'):
                coords = coords.cpu()
            coords_np = coords.numpy()
            if len(coords_np.shape) == 3:  # [batch, n_patches, coord_dim]
                coords_np = coords_np[0]
        else:
            coords_np = coords

        # Ensure attention values and coordinate counts match
        n_patches = coords_np.shape[0]
        if attention_np.size != n_patches and attention_np.shape[0] == 1:
            attention_np = attention_np.reshape(-1)

        if attention_np.size != n_patches:
            logging.warning(
                f"Attention ({attention_np.shape}) and coordinates ({coords_np.shape}) count mismatch, cannot export {slide_id} attention")
            return

        # Create data frame
        df_data = {'attention_score': attention_np}

        # Add coordinate columns
        if coords_np.shape[1] >= 1:
            df_data['coords_x'] = coords_np[:, 0]
        if coords_np.shape[1] >= 2:
            df_data['coords_y'] = coords_np[:, 1]

        df = pd.DataFrame(df_data)

        # Save to CSV
        save_path = os.path.join(dataset_dir, f'{slide_id}.csv')
        df.to_csv(save_path, index=False)

    except Exception as e:
        logging.error(f"Error exporting attention for {slide_id}: {e}")


def train_one_epoch(net, criterion, data_loader, optimizer, device, epoch, conf, tables_dir, images_dir,
                    log_writer=None, enable_attention_export=False):
    """
    Train one epoch and compute training metrics. Returns a threshold based on configuration (automatic or manual).

    Args:
        enable_attention_export: Whether to enable attention export
    """
    net.train()
    y_pred_raw = []
    y_true = []
    slide_ids = []
    cumulative_loss = 0

    # Log attention export settings
    if enable_attention_export:
        logging.info("Attention score export enabled")
        # Create attention_score directory
        attention_dir = os.path.join(tables_dir, 'attention_score')
        os.makedirs(attention_dir, exist_ok=True)

    # Check Youden index switch and manual threshold settings
    use_youden = getattr(conf, 'use_youden', 1)
    manual_threshold = getattr(conf, 'manual_threshold', 0.5)

    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = f'Epoch: [{epoch}]'
    print_freq = 100


    # Main training loop: collect model outputs and ground truth labels
    for data_it, data in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        image_patches = data['input'].to(device, dtype=torch.float32)
        labels = data['label']
        coords = data.get('coords', None)

        optimizer.zero_grad()

        # Collect slide IDs directly from data
        if 'slide_id' in data:
            batch_slide_ids = data['slide_id']
            slide_ids.extend(batch_slide_ids)
        else:
            # Fallback: use sequential numbering if no slide_id available
            batch_slide_ids = [f"slide_{len(slide_ids) + i}" for i in range(labels.size(0))]
            slide_ids.extend(batch_slide_ids)

        try:
            # Handle HFEModel architecture
            attention_values = None

            loss, pred_prob, attention_values = loss_forward_and_backward_HFEModel(
                net, image_patches, labels, criterion, conf, device, optimizer,
                metric_logger, log_writer
            )
            # Store predicted probabilities and labels
            y_pred_raw.append(pred_prob.detach().cpu())
            y_true.append(labels.view(-1).detach().cpu())

            # Export attention scores (if enabled)
            if enable_attention_export and attention_values is not None and coords is not None:

                for i, slide_id in enumerate(batch_slide_ids):
                    # Export attention scores for each sample
                    if isinstance(attention_values, list) and len(attention_values) > i:
                        # If returning an attention list for each sample
                        export_attention_scores(
                            attention_values[i],
                            coords[i] if coords.shape[0] > 1 else coords,
                            slide_id,
                            tables_dir,
                            epoch,
                            'train',  # Explicitly designated as training set
                            conf.arch
                        )
                    elif isinstance(attention_values, torch.Tensor):
                        # If returning a single attention tensor
                        if len(attention_values.shape) == 3:  # [batch, *, *]
                            export_attention_scores(
                                attention_values[i],
                                coords[i] if coords.shape[0] > 1 else coords,
                                slide_id,
                                tables_dir,
                                epoch,
                                'train',  # Explicitly designated as training set
                                conf.arch
                            )
                        elif i == 0:  # Only process the first sample
                            export_attention_scores(
                                attention_values,
                                coords[i] if coords.shape[0] > 1 else coords,
                                slide_id,
                                tables_dir,
                                epoch,
                                'train',  # Explicitly designated as training set
                                conf.arch
                            )

            optimizer.step()
            # Adjust learning rate
            adjust_learning_rate(optimizer, epoch + data_it / len(data_loader), conf)

            cumulative_loss += loss.item()
            metric_logger.update(loss=loss.item())
            metric_logger.update(lr=optimizer.param_groups[0]['lr'])

        except Exception as e:
            logging.error(f"Training error: {e}")
            continue

    # Compute training metrics and thresholds
    if y_pred_raw and y_true:
        # Merge tensors on CPU
        y_true = torch.cat(y_true, dim=0)
        y_pred_raw = torch.cat(y_pred_raw, dim=0)

        # Move to device for computation
        y_true = y_true.to(device)
        y_pred_raw = y_pred_raw.to(device)

        # Determine threshold method based on configuration
        if use_youden == 1:
            # Find optimal threshold using Youden index
            logging.info("Automatically finding optimal threshold using Youden index")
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
        else:
            # Use manually set threshold
            best_threshold = manual_threshold
            logging.info(f"Using manually set threshold: {best_threshold}")

            # Compute metrics using manual threshold
            y_pred = (y_pred_raw >= best_threshold).long()
            confusion_matrix = torchmetrics.ConfusionMatrix(task='binary', num_classes=2).to(device)
            cm = confusion_matrix(y_pred, y_true)

            tn, fp, fn, tp = cm.flatten()

            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            youden = sensitivity + specificity - 1

            best_metrics = {
                'threshold': best_threshold,
                'sensitivity': sensitivity.item(),
                'specificity': specificity.item(),
                'youden': youden.item()
            }

        # Compute final metrics using the selected threshold
        y_pred = (y_pred_raw >= best_threshold).long()
        metrics = {}

        try:
            AUROC_metric = torchmetrics.AUROC(task='binary', num_classes=2).to(device)
            metrics['auroc'] = AUROC_metric(y_pred_raw, y_true).item()

            F1_metric = torchmetrics.F1Score(task='binary', num_classes=2).to(device)
            metrics['f1_score'] = F1_metric(y_pred, y_true).item()

            Accuracy_metric = torchmetrics.Accuracy(task='binary', num_classes=2).to(device)
            metrics['accuracy'] = Accuracy_metric(y_pred, y_true).item()
        except Exception as e:
            logging.error(f"Error calculating training metrics: {e}")
            return cumulative_loss / len(data_loader), 0, 0, 0, 0, 0, 0, best_threshold  # Return the selected threshold

        metrics.update(best_metrics)

        # Save training results - move back to CPU for DataFrame operations
        results_df = pd.DataFrame({
            'slide_id': slide_ids,
            'prediction_prob': y_pred_raw.cpu().numpy(),
            'prediction': y_pred.cpu().numpy(),
            'true_label': y_true.cpu().numpy()
        })

        # Create confusion matrix - ensure on the same device
        confusion_matrix = torchmetrics.ConfusionMatrix(task='binary', num_classes=2).to(device)
        cm = confusion_matrix(y_pred, y_true)
        cm = cm.cpu()  # Move to CPU for subsequent operations

        # Save results
        filename = f"train_predictions_epoch_{epoch}.csv"
        save_path = os.path.join(tables_dir, filename)
        results_df.to_csv(save_path, index=False)

        # Save threshold information
        threshold_info = pd.DataFrame({
            'epoch': [epoch],
            'threshold': [best_metrics['threshold']],
            'threshold_method': ["youden_index" if use_youden == 1 else "manual"],
            'youden_index': [best_metrics['youden']],
            'sensitivity': [best_metrics['sensitivity']],
            'specificity': [best_metrics['specificity']],
            'accuracy': [metrics['accuracy']],
            'auroc': [metrics['auroc']],
            'f1_score': [metrics['f1_score']]
        })

        threshold_filename = f"train_threshold_info_epoch_{epoch}.csv"
        threshold_save_path = os.path.join(tables_dir, threshold_filename)
        threshold_info.to_csv(threshold_save_path, index=False)

        # Plot and save confusion matrix
        cm_filename = f"train_confusion_matrix_epoch_{epoch}.png"
        cm_save_path = os.path.join(images_dir, cm_filename)
        threshold_method = "Youden Index" if use_youden == 1 else "Manual setting"
        plot_confusion_matrix(cm, 'Train', epoch, best_threshold, cm_save_path, threshold_method)

        # Plot ROC and PRC curves
        plot_roc_prc_curves(y_true, y_pred_raw, 'Train', epoch, best_threshold, images_dir, threshold_method)

        # Logging
        logging.info(f'\nTrain Results - Epoch {epoch}:')
        logging.info(f'* Threshold selection method: {threshold_method}')
        logging.info(f'* threshold: {best_threshold:.4f}')
        for metric_name, value in metrics.items():
            logging.info(f'* {metric_name.capitalize()}: {value:.3f}')
        logging.info(f'Saved predictions to {save_path}')
        logging.info(f'Saved threshold info to {threshold_save_path}')
        logging.info(f'Saved confusion matrix to {cm_save_path}\n')

        return (
            cumulative_loss / len(data_loader),
            metrics['auroc'],
            metrics['accuracy'],
            metrics['f1_score'],
            best_metrics['sensitivity'],
            best_metrics['specificity'],
            best_metrics['youden'],
            best_threshold  # Return the selected threshold
        )

    return cumulative_loss / len(data_loader), 0, 0, 0, 0, 0, 0, getattr(conf, 'manual_threshold', 0.5)  # Default threshold


def plot_confusion_matrix(confusion_matrix, header, epoch, threshold, save_path, method="Youden Index"):
    """Plot confusion matrix with threshold method info, ensuring font consistency."""
    # Convert method name to English display
    method_name = "Youden Index" if method == "Youden Index" else "Manual Setting"

    # Use context manager to ensure font settings don't affect other graphics
    with plt.rc_context({
        'font.size': 14,  # Base font size
        'axes.titlesize': 18,  # Title font size
        'axes.labelsize': 16,  # Axis label font size
        'xtick.labelsize': 14,  # X-axis tick label font size
        'ytick.labelsize': 14,  # Y-axis tick label font size
        'font.family': 'DejaVu Sans',  # Use consistent font family
        'font.weight': 'normal'  # Consistent font weight
    }):
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 8))

        # Draw heatmap with explicit font parameters
        sns.heatmap(confusion_matrix.numpy(),
                    annot=True,
                    fmt='d',
                    cmap='Blues',
                    xticklabels=['Negative', 'Positive'],
                    yticklabels=['Negative', 'Positive'],
                    annot_kws={'size': 20, 'weight': 'bold'},  # Explicit annotation font
                    ax=ax)

        # Set title with explicit font parameters
        ax.set_title(
            f'Confusion Matrix - {header} - Epoch {epoch}\nThreshold: {threshold:.3f} (determined by {method_name})',
            fontsize=18, fontweight='bold', pad=20)

        # Set axis labels with explicit font parameters
        ax.set_ylabel('True Label', fontsize=16, fontweight='bold')
        ax.set_xlabel('Predicted Label', fontsize=16, fontweight='bold')

        # Explicitly set tick label font size
        ax.tick_params(axis='x', labelsize=14)
        ax.tick_params(axis='y', labelsize=14)

        # Adjust layout
        plt.tight_layout()

        # Save PNG format
        plt.savefig(save_path, bbox_inches='tight', dpi=300, facecolor='white', edgecolor='none')

        # Also save PDF format
        pdf_save_path = save_path.replace('.png', '.pdf')
        plt.savefig(pdf_save_path, bbox_inches='tight', dpi=300, format='pdf', facecolor='white', edgecolor='none')

        plt.close(fig)  # Explicitly close figure object

@torch.no_grad()
def evaluate(net, criterion, data_loader, device, conf, header, epoch, tables_dir, images_dir, threshold=0.5,
             enable_attention_export=False):
    """
    Evaluation function using specified threshold (accepts a threshold calculated from the training set).

    Args:
        enable_attention_export: Whether to enable attention export
    """
    net.eval()
    y_pred_raw = []
    y_true = []
    slide_ids = []

    metric_logger = MetricLogger(delimiter="  ")

    logging.info(f"{header} evaluation using threshold: {threshold:.4f}")

    # Log attention export settings
    if enable_attention_export:
        logging.info(f"{header} attention score export enabled")
        # Create attention_score directory
        attention_dir = os.path.join(tables_dir, 'attention_score')
        os.makedirs(attention_dir, exist_ok=True)

    # Determine threshold method (for chart title consistency)
    use_youden = getattr(conf, 'use_youden', 1)
    threshold_method = "Youden Index" if use_youden == 1 else "Manual setting"

    # Evaluation loop
    for data in metric_logger.log_every(data_loader, 100, header):
        image_patches = data['input'].to(device, dtype=torch.float32)
        labels = data['label']
        coords = data.get('coords', None)

        # Get slide_ids directly from data
        if 'slide_id' in data:
            batch_slide_ids = data['slide_id']
            slide_ids.extend(batch_slide_ids)
        else:
            # Fallback: use sequential numbering if no slide_id available
            batch_slide_ids = [f"slide_{len(slide_ids) + i}" for i in range(labels.size(0))]
            slide_ids.extend(batch_slide_ids)

        try:
            attention_values = None

            # HFEModel: forward propagation, request attention return
            forward_result = net(image_patches, return_attention=True)

            if len(forward_result) == 2:
                outputs, attention_values = forward_result
            else:
                outputs = forward_result
                attention_values = None

            # CrossEntropyLoss: label needs to be long integer
            labels = labels.long().to(device)
            loss = criterion(outputs, labels)

            # Calculate prediction probabilities
            pred_prob = torch.softmax(outputs, dim=1)[:, 1]

            # Store predictions and labels on CPU
            y_pred_raw.append(pred_prob.cpu())
            y_true.append(labels.view(-1).cpu())

            metric_logger.update(loss=loss.item())

            # Export attention scores (if enabled)
            if enable_attention_export and attention_values is not None and coords is not None:
                for i, slide_id in enumerate(batch_slide_ids):
                    # Determine dataset type
                    dataset_type = header.lower()

                    # Export attention scores for each sample
                    if isinstance(attention_values, list) and len(attention_values) > i:
                        export_attention_scores(
                            attention_values[i],
                            coords[i] if coords.shape[0] > 1 else coords,
                            slide_id,
                            tables_dir,
                            epoch,
                            dataset_type,  # Dataset type determined by header
                            conf.arch
                        )
                    elif isinstance(attention_values, torch.Tensor):
                        # If returning a single attention tensor
                        if len(attention_values.shape) == 3:  # [batch, *, *]
                            export_attention_scores(
                                attention_values[i],
                                coords[i] if coords.shape[0] > 1 else coords,
                                slide_id,
                                tables_dir,
                                epoch,
                                dataset_type,  # Dataset type determined by header
                                conf.arch
                            )
                        elif i == 0:  # Only process the first sample
                            export_attention_scores(
                                attention_values,
                                coords[i] if coords.shape[0] > 1 else coords,
                                slide_id,
                                tables_dir,
                                epoch,
                                dataset_type,  # Dataset type determined by header
                                conf.arch
                            )

        except Exception as e:
            logging.error(f"Error in evaluation: {e}")
            continue

    # Concatenate all predictions and labels on CPU
    if not y_pred_raw or not y_true:
        logging.error(f"No valid predictions or labels for {header}")
        return 0, 0, 0, 0, 0, 0, 0

    y_true = torch.cat(y_true, dim=0)
    y_pred_raw = torch.cat(y_pred_raw, dim=0)

    # Move to device for metric calculations
    y_true = y_true.to(device)
    y_pred_raw = y_pred_raw.to(device)

    # Prediction using fixed threshold
    best_threshold = threshold
    y_pred = (y_pred_raw >= best_threshold).long()

    # Calculate confusion matrix and metrics
    confusion_matrix = torchmetrics.ConfusionMatrix(task='binary', num_classes=2).to(device)
    cm = confusion_matrix(y_pred, y_true)

    tn, fp, fn, tp = cm.flatten()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    youden = sensitivity + specificity - 1

    best_metrics = {
        'threshold': best_threshold,
        'sensitivity': sensitivity.item() if isinstance(sensitivity, torch.Tensor) else sensitivity,
        'specificity': specificity.item() if isinstance(specificity, torch.Tensor) else specificity,
        'youden': youden.item() if isinstance(youden, torch.Tensor) else youden
    }

    # Calculate final metrics
    metrics = {}
    try:
        AUROC_metric = torchmetrics.AUROC(task='binary', num_classes=2).to(device)
        metrics['auroc'] = AUROC_metric(y_pred_raw, y_true).item()

        F1_metric = torchmetrics.F1Score(task='binary', num_classes=2).to(device)
        metrics['f1_score'] = F1_metric(y_pred, y_true).item()

        Accuracy_metric = torchmetrics.Accuracy(task='binary', num_classes=2).to(device)
        metrics['accuracy'] = Accuracy_metric(y_pred, y_true).item()
    except Exception as e:
        logging.error(f"Error calculating metrics: {e}")
        return 0, 0, 0, 0, 0, 0, 0

    metrics.update(best_metrics)

    # Move tensors to CPU for DataFrame creation and saving
    results_df = pd.DataFrame({
        'slide_id': slide_ids,
        'prediction_prob': y_pred_raw.cpu().numpy(),
        'prediction': y_pred.cpu().numpy(),
        'true_label': y_true.cpu().numpy()
    })

    # Create confusion matrix plot
    confusion_matrix = torchmetrics.ConfusionMatrix(task='binary', num_classes=2).to(device)
    cm = confusion_matrix(y_pred, y_true)
    cm = cm.cpu()  # Move to CPU before plotting

    # Save results
    filename = f"{header.lower()}_predictions_epoch_{epoch}.csv"
    save_path = os.path.join(tables_dir, filename)
    results_df.to_csv(save_path, index=False)

    # Create and save threshold info DataFrame
    threshold_info = pd.DataFrame({
        'epoch': [epoch],
        'used_threshold': [best_metrics['threshold']],  # Named to indicate this is the used threshold
        'youden_index': [best_metrics['youden']],
        'sensitivity': [best_metrics['sensitivity']],
        'specificity': [best_metrics['specificity']],
        'accuracy': [metrics['accuracy']],
        'auroc': [metrics['auroc']],
        'f1_score': [metrics['f1_score']]
    })

    threshold_filename = f"{header.lower()}_threshold_info_epoch_{epoch}.csv"
    threshold_save_path = os.path.join(tables_dir, threshold_filename)
    threshold_info.to_csv(threshold_save_path, index=False)

    # ===== Fix: add threshold_method parameter for consistency with training phase =====
    # Plot and save confusion matrix
    cm_filename = f"{header.lower()}_confusion_matrix_epoch_{epoch}.png"
    cm_save_path = os.path.join(images_dir, cm_filename)
    plot_confusion_matrix(cm, header, epoch, best_threshold, cm_save_path, threshold_method)  # Added threshold_method parameter

    # Plot ROC and PRC curves
    plot_roc_prc_curves(y_true, y_pred_raw, header, epoch, best_threshold, images_dir, threshold_method)  # Added threshold_method parameter

    # Log results
    logging.info(f'\n{header} Evaluation Results - Epoch {epoch} - Using threshold {best_threshold:.4f}:')
    for metric_name, value in metrics.items():
        logging.info(f'* {metric_name.capitalize()}: {value:.3f}')
    logging.info(f'Saved predictions to {save_path}')
    logging.info(f'Saved threshold info to {threshold_save_path}')
    logging.info(f'Saved confusion matrix to {cm_save_path}\n')

    return (
        metrics['auroc'],
        metrics['accuracy'],
        metrics['f1_score'],
        metric_logger.loss.global_avg,
        best_metrics['sensitivity'],
        best_metrics['specificity'],
        best_metrics['youden']
    )
