from pathlib import Path
import torchvision.models as models
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.nn as nn
import sys
import numpy as np

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(project_root))
from OrdinalDRGrading.utils.utils import (
    initialize_model,
    get_criterion,
    log_message_to_file,
    plot_loss_curve,
)
from OrdinalDRGrading.utils.metrics import wilson_index, class_absolute_error, kendal_rank_correlation
from sklearn.metrics import balanced_accuracy_score, confusion_matrix


def get_num_classes(config: dict):
    """
    Get the number of classes based on the loss function.
    """
    loss = config["train"]["loss"]
    class_modifiers = {
        "ce": 0,
        "binomial": 0,
        "ordinal_encoding": -1,
        "unimodalnet": 0, 
        "wu_wass": 0, 
        "Lp": 0,
        "mvl": 0,
        "exp_MSE": 0, 
    }
    return config["train"]["num_classes"] + class_modifiers.get(loss, 0)


def get_model(model_name: str, pretrained: bool, config: dict):
    num_classes = get_num_classes(config)
    model_mapping = {
        "densenet121": models.densenet121,
        "densenet169": models.densenet169,
        "densenet201": models.densenet201,
        "resnet34": models.resnet34,
        "resnet50": models.resnet50,
        "vgg11": models.vgg11,
        "vgg16": models.vgg16,
        "vgg19": models.vgg19,
    }

    if model_name in model_mapping:
        model = initialize_model(model_mapping[model_name], num_classes, pretrained)
    else:
        raise NotImplementedError(
            f"Model {model_name} not implemented yet! Available models: {model_mapping.keys}"
        )

    return model

def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    device: str,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    accumulation_steps: int,
    log_file_name: Path,
    epoch: int,
) -> float:
    
    model.train()
    running_loss = 0.0
    num_updates = 0
    preds_train, labels_train = [], []

    for batch_idx, (images, labels) in enumerate(dataloader):
        images, labels = (
            images.to(device),
            labels.to(device),
        )

        outputs = model(images).to(device)
            
        # Compute loss
        if criterion.__class__.__name__ == "OrdinalEncodingLoss":
            loss, preds = criterion(outputs, labels)
        elif criterion.__class__.__name__ == "WassersteinUnimodal_Wass":
            loss = criterion(outputs, labels)
            preds = criterion.to_classes(outputs)
            loss = loss.mean()
        elif criterion.__class__.__name__ == "UnimodalNet":
            loss = criterion(outputs, labels)
            preds = criterion.to_classes(outputs)
            loss = loss.mean()
        else:
            loss = criterion(outputs, labels)
            preds = torch.argmax(outputs, dim=1)
        if isinstance(loss, tuple):
            loss = loss[0]
        loss = loss / accumulation_steps
        loss.backward()

        # To evaluate the training set, Lena
        labels_train.append(labels)
        preds_train.append(preds)

        if ((batch_idx + 1) % accumulation_steps == 0) or (batch_idx + 1 == len(dataloader)):
            optimizer.step()
            optimizer.zero_grad()
            num_updates += 1

        running_loss += loss.item()

    epoch_loss = running_loss / num_updates

    # Stack evaluation results
    all_preds = torch.stack(preds_train)
    all_labels = torch.stack(labels_train)

    # Log loss for the current epoch
    epoch_message = f"---------EPOCH {epoch}---------"
    loss_message = f"/train_loss: {epoch_loss}"
    epoch_loss_message = f"/epoch: {epoch}"

    print(epoch_message)
    log_message_to_file(log_file_name, epoch_message)
    log_message_to_file(log_file_name, loss_message)
    log_message_to_file(log_file_name, epoch_loss_message)

    # Compute metrics
    amae = class_absolute_error(all_preds, all_labels)
    wilson_idx = wilson_index(all_preds, all_labels)
    tau = kendal_rank_correlation(all_preds, all_labels)

    # Flatten the stacked tensor to 1D
    flattened_labels = all_labels.view(-1).cpu()
    flattened_preds = all_preds.view(-1).cpu()
    bal_accuracy = balanced_accuracy_score(flattened_labels, flattened_preds)
    
    # confucsion_matrix
    conf_matrix = confusion_matrix(flattened_labels, flattened_preds)

    # Log results for the validation metrics
    train_metric_message = f"/train_amae: {amae}\n/train_wilson_idx: {wilson_idx}\n/train_kendal_tau: {tau}\n/train_bal_accuracy: {bal_accuracy}\n"
    log_message_to_file(log_file_name, train_metric_message)
    log_message_to_file(log_file_name, "Training Confusion Matrix:\n" + np.array2string(conf_matrix))

    print(train_metric_message)
    print(conf_matrix)
    
    return epoch_loss


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    device: str,
    criterion: nn.Module,
    epoch: int,
    log_file_name: Path,
):    
    model.eval()
    preds_eval, labels_eval = [], []
    loss_eval = 0.0

    with torch.no_grad():
        for images, labels in tqdm(dataloader):
            images, labels = (
                images.to(device),
                labels.to(device),
            )
            outputs = model(images)

            if (
                criterion.__class__.__name__ == "OrdinalEncodingLoss"
            ):  # Adjust for your loss function name
                loss, preds = criterion(outputs, labels)
            elif criterion.__class__.__name__ == "WassersteinUnimodal_Wass":
                loss = criterion(outputs, labels)
                preds = criterion.to_classes(outputs)
                loss = loss.mean()
            elif criterion.__class__.__name__ == "UnimodalNet":
                loss = criterion(outputs, labels)
                preds = criterion.to_classes(outputs)
                loss = loss.mean()
            else:
                loss = criterion(outputs, labels)
                preds = torch.argmax(outputs, dim=1)

            labels_eval.append(labels)
            preds_eval.append(preds)
            loss_eval += loss.item()

    # Stack evaluation results
    all_preds = torch.stack(preds_eval)
    all_labels = torch.stack(labels_eval)
    loss_avg = loss_eval / len(dataloader)

    # Compute metrics
    amae = class_absolute_error(all_preds, all_labels)
    wilson_idx = wilson_index(all_preds, all_labels)
    tau = kendal_rank_correlation(all_preds, all_labels)

    # Flatten the stacked tensor to 1D
    flattened_labels = all_labels.view(-1).cpu()
    flattened_preds = all_preds.view(-1).cpu()
    bal_accuracy = balanced_accuracy_score(flattened_labels, flattened_preds)
    
    # confucsion_matrix
    conf_matrix = confusion_matrix(flattened_labels, flattened_preds)

    # Log results for the validation metrics
    val_message = f"---------VALIDATION EPOCH {epoch}---------\n"
    val_loss_message = f"/val_loss: {loss_avg}\n/val_amae: {amae}\n/val_wilson_idx: {wilson_idx}\n/val_kendal_tau: {tau}\n/val_bal_accuracy: {bal_accuracy}\n"

    print(val_message)
    print(val_loss_message)
    print(conf_matrix)
    log_message_to_file(log_file_name, val_message)
    log_message_to_file(log_file_name, val_loss_message)
    log_message_to_file(log_file_name, "Validation Confusion Matrix:\n" + np.array2string(conf_matrix)) # Lena added the confusion matyrix

    return loss_avg, amae, wilson_idx


def train(
    config: dict,
    model_name: str,
    pretrained: bool,
    criterion_name: str,
    accumulation_steps: int,
    dataloader_train: DataLoader,
    dataloader_val: DataLoader,
    device: str,
    save_path: Path,
    name_of_run: str,
    fold: str,
    epochs: int,
    lr: float,
    lamda: float,
    lamda_2: float,
    seed: int,
    optuna = False,
):    
    # Get model
    model = get_model(model_name, pretrained, config)
    model = model.to(device)
    num_classes = get_num_classes(config)

    # Get the appropriate criterion on the criterion_name
    criterion = get_criterion(criterion_name, num_classes, lamda, lamda_2, device)
    criterion = criterion.to(device)
    
    # Define optimizer
    optimizer = torch.optim.Adam(params=model.parameters(), lr=lr)
    
    loss_per_epoch = torch.zeros(epochs)
    val_loss_per_epoch = torch.zeros(epochs)
    best_wilson_idx = float("inf")

    train_folder = save_path / "centralised" / name_of_run / fold / "train"
    plots_folder = train_folder / "plots"
    model_save_path = train_folder / "checkpoints" / f"best_wilson.ckpt"

    train_folder.mkdir(parents=True, exist_ok=True)
    plots_folder.mkdir(parents=True, exist_ok=True)
    model_save_path.parent.mkdir(parents=True, exist_ok=True)

    log_file_name = train_folder / "train_log.txt"
    plot_file = plots_folder / f"loss_plot_centralised.jpeg"
    val_plot_file = plots_folder / f"val_loss_plot_centralised.jpeg"
    
    if optuna:
        log_message_to_file(log_file_name, f'\nLAMBDA: {str(lamda)}\n')
        if lamda_2 != 0.0:
            log_message_to_file(log_file_name, f'\nLAMBDA_2: {str(lamda_2)}\n')

    for epoch in tqdm(range(epochs)):

        loss_per_epoch[epoch] = train_one_epoch(
            model=model,
            dataloader=dataloader_train,
            device=device,
            criterion=criterion,
            optimizer=optimizer,
            accumulation_steps=accumulation_steps,
            log_file_name=log_file_name,
            epoch=epoch,
        )

        val_loss, amae, wilson_idx = validate(
            model=model,
            dataloader=dataloader_val,
            device=device,
            criterion=criterion,
            epoch=epoch,
            log_file_name=log_file_name,
        )
        val_loss_per_epoch[epoch] = val_loss

        if wilson_idx < best_wilson_idx:
            best_wilson_idx = wilson_idx
            if not optuna:
                torch.save(model.state_dict(), model_save_path)
                print(f"Model saved at {model_save_path} due to improved Wilson index.")
            if optuna:
                print(f'During hyperparameter tuning the model is not saved. We choose the best hyperparameters from the last an not the best trial.\nBest wilson idx with {best_wilson_idx}')

        # Update the loss plot after each epoch
        loss_per_epoch_np = loss_per_epoch[: epoch + 1].cpu().numpy()  # Plot up to current epoch
        val_loss_per_epoch_np = val_loss_per_epoch[: epoch + 1].cpu().numpy()

        plot_loss_curve(plot_file, loss_per_epoch_np)  # Update the plot incrementally
        plot_loss_curve(val_plot_file, val_loss_per_epoch_np)

    return loss_per_epoch, val_loss_per_epoch, wilson_idx
