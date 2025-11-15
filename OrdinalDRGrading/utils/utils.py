import torch.nn as nn
import torchvision.models as models
from typing import Callable, Dict, List, Tuple
import torch
from dlordinal.losses import BinomialCrossEntropyLoss
from pathlib import Path
import matplotlib.pyplot as plt
import sys
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(project_root))
from OrdinalDRGrading.utils.losses import OrdinalEncodingLoss, UnimodalNet, WassersteinUnimodal_Wass, ExponentialCrossEntropyLoss, MVL, Expectation_based_MSE

def get_num_classes(config: dict):
    """
    Get the number of classes based on the loss function.
    """
    loss = config["client"]["loss"]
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

    return config["data"]["num_classes"] + class_modifiers.get(loss, 0)

def initialize_model(model_fn: Callable, num_classes: int, pretrained: bool, projector = False):
    """
    Initialize a model and modify its classifier based on the number of classes.
    """
    model = model_fn(weights="DEFAULT" if pretrained else None)
    
    if not projector:
        if isinstance(model, models.DenseNet):
            # For DenseNet variations
            num_features = model.classifier.in_features
            model.classifier = nn.Linear(num_features, num_classes)

        elif isinstance(model, models.VGG):
            # For VGG variations
            num_features = model.classifier[6].in_features
            model.classifier[6] = nn.Linear(num_features, num_classes)

        elif isinstance(model, models.ResNet):
            # For ResNet variations
            num_features = model.fc.in_features
            model.fc = nn.Linear(num_features, num_classes)
            return model
        return


def get_model(config: dict, local=True):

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
    if local:
        model_name = config["client"]["model_name"]
        pretrained = config["client"]["pretrained"]
        num_classes = get_num_classes(config)

        if model_name in model_mapping:
            model = initialize_model(model_mapping[model_name], num_classes, pretrained)
        else:
            raise NotImplementedError(
                f"Model {model_name} not implemented yet! Available models: {model_mapping.keys}"
            )

        return model, config["client"]["loss"], num_classes
    
    else:
        model_name = config["server"]["model_name"]
        pretrained = config["server"]["pretrained"]
        num_classes = get_num_classes(config)

        if model_name in model_mapping:
            model = initialize_model(model_mapping[model_name], num_classes, pretrained)
        else:
            raise NotImplementedError(
                f"Model {model_name} not implemented yet! Available models: {model_mapping.keys}"
            )

        return model, config["server"]["loss"], num_classes


def get_criterion(criterion_name: str, num_classes: int, lamda: float, lamda_2: float, device: torch.device):
    """
    Return the appropriate loss function based on criterion_name.
    """
    print(f"This experiment uses the {criterion_name} loss.")
    criterion_map = {
        "ce": nn.CrossEntropyLoss(),
        "ordinal_encoding": OrdinalEncodingLoss(num_classes=num_classes),
        "binomial": BinomialCrossEntropyLoss(num_classes=num_classes),
        "unimodalnet": UnimodalNet(num_classes),
        "wu_wass": WassersteinUnimodal_Wass(num_classes, lamda=lamda), 
        "Lp": ExponentialCrossEntropyLoss(num_classes=num_classes, p=lamda), 
        "mvl": MVL(num_classes=num_classes, alpha_1=lamda, alpha_2=lamda_2),
        "exp_MSE": Expectation_based_MSE(num_classes=num_classes, lamda=lamda),
    }

    if criterion_name not in criterion_map:
        raise ValueError(
            f"Unknown criterion: {criterion_name}. The available criterions are: {criterion_map.keys}"
        )

    return criterion_map[criterion_name]


def log_message_to_file(log_file_path: Path, message: str):
    """
    Log any message to a text file
    """
    with open(log_file_path, "a") as log_file:
        log_file.write(message + "\n")


def plot_loss_curve(plot_file_path: Path, loss_per_epoch):
    """
    Plot and save the loss curve.
    """
    plt.figure()
    plt.plot(range(1, len(loss_per_epoch) + 1), loss_per_epoch, marker="o")
    plt.title("Training Loss per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.savefig(plot_file_path)
    plt.close()


def plot_gradient_magnitude(gradient_magnitudes: Dict[int, List[float]], plot_filename: Path):
    """
    Plot and save gradient magnitudes.
    """
    plt.figure()
    for class_id, magnitudes in gradient_magnitudes.items():
        plt.plot(range(len(magnitudes)), magnitudes, label=f"Class {class_id}")
    plt.title("Gradient Magnitude per Class")
    plt.xlabel("Epoch")
    plt.ylabel("Gradient Magnitude (L2 Norm)")
    plt.legend()
    plt.grid(True)
    plt.savefig(plot_filename)
    plt.close()


def plot_gradient_paths(gradient_paths: Dict[int, List[List[Tuple[int, float]]]], plot_filename: Path):
    """
    Plot and save the gradient paths as vectors.
    """
    plt.figure()

    for class_id, paths in gradient_paths.items():
        for path in paths:
            plt.quiver(*zip(*path), scale=1, scale_units="xy", angles="xy", label=f"Class {class_id}")

    plt.title("Gradient Path Consistency")
    plt.xlabel("Parameter Index")
    plt.ylabel("Gradient Magnitude")
    plt.legend()
    plt.grid(True)
    plt.savefig(plot_filename)
    plt.close()