from pathlib import Path
from typing import Dict
import pandas as pd
import argparse
from torch.utils.data import DataLoader, Dataset
import torchvision.models as models
import torch.nn as nn
import torch
from tqdm import tqdm
import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_curve, roc_auc_score, confusion_matrix
import torch.nn.functional as F
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import re, os, sys
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from scipy.spatial.distance import pdist, squareform
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from PIL import Image
from collections import defaultdict
from scipy.stats import norm
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from OrdinalDRGrading.utils.misc import parse_yaml, seed_everything
from OrdinalDRGrading.utils.data import DR, get_transforms
from OrdinalDRGrading.utils.utils import get_criterion
from OrdinalDRGrading.utils.metrics import (
    class_absolute_error,
    wilson_index,
    kendal_rank_correlation,
)

import gc, psutil
import umap
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

class DR_with_path(Dataset):
    def __init__(self, data, data_dir, num_classes, transform):
        self.data_dir = data_dir
        self.data = data
        self.transform = transform
        self.num_classes = num_classes

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        image_path = str(self.data_dir / row["Filename"])

        # Load the image
        original_image = Image.open(image_path)

        # Process data
        training_data = {
            "image": original_image,
            "label": int(row["Label"]),
            "image_path": image_path,
        }

        # Apply transform to training data
        if self.transform:
            training_data["image"] = self.transform(training_data["image"])

        return (
            training_data["image"],
            training_data["label"],
            training_data["image_path"]
        )

    def __len__(self):
        return len(self.data)


class TestModels:
    def __init__(self, config: Dict, dataset: str) -> None:
        self.config = config
        self.patch_to_toc = Path(config[dataset]["csv_path"])
        self.data_dir = Path(config[dataset]["data_dir"])
        self.num_workers = config["Test"]["num_workers"]
        self.batch_size = config["Test"]["batch_size"]
        self.model_name = config["Test"]["model_name"]
        self.ckpt_path = config["Test"]["ckpt_path"]
        self.pretrained = config["Test"]["pretrained"]
        self.dataset = dataset

        self.device = self.get_device()

    def get_num_classes(self, config: Dict, loss: str):
        """
        Get the number of classes based on the loss function.
        """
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

        return config["Test"]["num_classes"] + class_modifiers.get(loss, 0)

    def initialize_model(self, model_fn: nn.Module, num_classes: int, pretrained: bool):
        """
        Initialize a mdoel and modify its classifier based on the number of classes.
        """
        model = model_fn(weights="DEFAULT" if pretrained else None)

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

    def get_model(self, model_name: str, pretrained: bool, config: dict, loss: str):
        num_classes = self.get_num_classes(config, loss)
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
            model = self.initialize_model(model_mapping[model_name], num_classes, pretrained)
        else:
            raise NotImplementedError(
                f"Model {model_name} not implemented yet! Available models: {model_mapping.keys}"
            )

        return model

    def read_toc(self, path_to_toc: Path) -> pd.DataFrame:
        """
        Load ToC (csv file) of test_set as a pandas dataframe.
        """
        return pd.read_csv(path_to_toc, sep=";")

    
    def label_conversion_rule(self, label: int, cardinality: int):
        return label

    def convert_labels(self, df: pd.DataFrame, cardinality: int):
        df_copy = df.copy()

        # Check the highest value in the "label" column
        # max_label = df_copy["Label"].max()

        # Check the minimum value in the "label" column
        min_label = df_copy["Label"].min()

        # # If the highest label value is less than or equal to the number of classes, no conversion needed
        # if max_label < cardinality:
        #     print("No conversion needed as the labels already fit the desired class cardinality.")
        #     return df_copy

        # Apply the conversion logic to the "label" column of the copy
        df_copy["Label"] = df_copy["Label"].apply(
            lambda label: self.label_conversion_rule(label, cardinality)
        )

        # Check if the minimum label is 1, and if so, convert the labels to label-1
        if min_label == 1:
            df_copy["Label"] = df_copy["Label"] - 1

        # Return the new DataFrame with updated labels
        return df_copy

    
    def load_dr_test(
        self, df: pd.DataFrame, data_dir: Path, num_classes: int, batch_size: int, num_workers: int
    ):
        # the transformations are used similary to the example here: https://github.com/Qinkaiyu/CLIP-DR/blob/main/default.yaml
        transforms_cfg = {"input_transforms": ["random_resized_crop", "random_hflip", "normalize"],
                      "input_resize": [256, 256],
                      "input_size": [224, 224],
                      "pixel_mean": [0.485, 0.456, 0.406],
                      "pixel_std": [0.229, 0.224, 0.225]
                      }
    
        _, test_augmentations = get_transforms(**transforms_cfg)

        test_dataset = DR_with_path(
            data=df, data_dir=data_dir, num_classes=num_classes, transform=test_augmentations
        )
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            drop_last=True,
            shuffle=False,
        )

        return test_dataloader, len(test_dataloader.dataset)

    def get_device(self):
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def extract_criterion_name(self, ckpt_path: Path):
        """Extract the criterion name based on the checkpoint path using a single regex."""
        # Regular expression to capture the criterion name after two floating points
        pattern = r"\d+\.\d+_\d+\.\d+_([a-zA-Z0-9_]+)/"
        lamda_pattern = r"\d+\.\d+_\d+\.\d+_([a-zA-Z0-9_]+).*_lamda_([0-9.]+)"

        # Search for the pattern in the checkpoint path
        lamda_match = re.search(lamda_pattern, ckpt_path)
        match = re.search(pattern, ckpt_path)
        
        # Return the captured criterion name if found
        if lamda_match:
            return lamda_match.group(1)
        if match:
            return match.group(1)

        return "No match found"  # Return No match found if the criterion name can't be found
    
    def extract_lambda(self, ckpt_path: Path):
        """Extract the criterion name based on the checkpoint path using a single regex."""
        # Regular expression to capture the criterion name after two floating points
        pattern = r"\d+\.\d+_\d+\.\d+_([a-zA-Z0-9_]+)/"
        lamda_pattern = r"\d+\.\d+_\d+\.\d+_([a-zA-Z0-9_]+).*_lamda_([0-9.]+)"
        lamda2_pattern = r"\d+\.\d+_\d+\.\d+_([a-zA-Z0-9_]+).*_lamda_([0-9.]+)_lamda2_([0-9.]+)"

        # Search for the pattern in the checkpoint path
        lamda2_match = re.search(lamda2_pattern, ckpt_path)
        lamda_match = re.search(lamda_pattern, ckpt_path)
        match = re.search(pattern, ckpt_path)
        
        # Return the captured criterion name if found
        if lamda2_match:
            # print("Lamda_2 is a match")
            return float(lamda2_match.group(2)), float(lamda2_match.group(3))
        elif lamda_match:
            # print("Lamda is a match")
            return float(lamda_match.group(2)), 0.0
        elif match:
            return 0.0, 0.0

        return "No match found"  # Return No match found if the criterion name can't be found


    @torch.no_grad()
    def get_metrics(self, preds: torch.Tensor, labels: torch.Tensor) -> str:
        amae = class_absolute_error(preds, labels)
        wilson_idx = wilson_index(preds, labels)
        tau = kendal_rank_correlation(preds, labels)
        # preds, labels = preds.cpu(), labels.cpu()
        bal_accuracy = balanced_accuracy_score(labels, preds)
        
        return (
            f"amae: {amae}, wilson_idx: {wilson_idx}, kendal_tau: {tau}, bal_accuracy: {bal_accuracy}"
        )

    def extract_model_id(self, ckpt_path: Path):
        """Extract the model id based on the checkpoint path."""
        if "clients" in ckpt_path:
            # Extract client ID for client models
            client_id = ckpt_path.split("/")[-1].split("_")[1]
            return f"client_{client_id}"
        else:
            # Default to "Server" for non-client models
            return "Server"

    def save_results_to_file(self, ckpt_path: Path, results_message: str):
        """Save the results to test_results.txt in the parent folder of the checkpoint folder."""
        ckpt_path = Path(ckpt_path)

        # Get the parent directory three levels above the checkpoint file
        parent_dir = ckpt_path.parents[2]

        # Create the test_results directory in the parent folder
        results_dir = parent_dir / "test_results"
        results_dir.mkdir(parents=True, exist_ok=True)

        # Path for the test_results.txt file
        results_file = results_dir / "test_results.txt"

        # Open the file in append mode and write the results
        with results_file.open("a") as f:
            f.write(results_message + "\n")

    def save_plot_in_model_folder(self, ckpt_path: Path, model_id: str, plot: plt, plot_filename: str):
        """Save a plot in a folder named after the model inside the test_results folder."""
        # Extract the parent directory three levels above the checkpoint file
        ckpt_path = Path(ckpt_path)
        parent_dir = ckpt_path.parents[2]

        # Create the test_results directory in the parent folder
        results_dir = parent_dir / "test_results"

        # Create the model_name directory inside the test_results directory
        model_dir = results_dir / model_id
        model_dir.mkdir(parents=True, exist_ok=True)

        # Save the plot as a PDF in the model_name directory
        plot_path = model_dir / f"{plot_filename}.pdf"  #.jpeg"
        plot.savefig(plot_path)
        print(f"Plot saved to: {plot_path}")
        

    def compute_tsne(self, representations: np.array, n_components=2, perplexity=30, random_state=42):
        tsne = TSNE(n_components=n_components, perplexity=perplexity, random_state=random_state)
        reduced_representations = tsne.fit_transform(representations)
        return reduced_representations

    def intra_class_distances(self, reduced_representations: np.array, labels_np: np.array):
        intra_class_dists = []

        # For each unique label, compute distances within the class
        for label in np.unique(labels_np):
            class_reps = reduced_representations[labels_np == label]
            dist_matrix = squareform(pdist(class_reps))  # Pairwise distance matrix
            intra_class_dists.append(np.mean(dist_matrix))  # Average intra-class distance

        return np.mean(intra_class_dists)

    def inter_class_distances(self, reduced_representations: np.array, labels_np: np.array):
        inter_class_dists = []
        unique_labels = np.unique(labels_np)

        # Compute distances between all pairs of classes
        for i, label_i in enumerate(unique_labels):
            class_reps_i = reduced_representations[labels_np == label_i]

            for j, label_j in enumerate(unique_labels):
                if i < j:  # Only compute between-class distances
                    class_reps_j = reduced_representations[labels_np == label_j]
                    dist_matrix = pdist(
                        np.vstack([class_reps_i, class_reps_j])
                    )  # Between-class distances
                    inter_class_dists.append(np.mean(dist_matrix))

        return np.mean(inter_class_dists)

    def visualize_tsne(
        self,
        reduced_representations: torch.Tensor,
        labels,
        ckpt_path,
        model_id,
        plot_name="tsne_visualization",
        title="t-SNE Visualization",
    ):
        plt.figure(figsize=(6, 4))
        sns.scatterplot(
            x=reduced_representations[:, 0],
            y=reduced_representations[:, 1],
            hue=labels.cpu(),  # Assuming labels are on the CPU
            # palette=sns.color_palette("Set2", len(torch.unique(labels))),
            palette=sns.color_palette("colorblind"), #sns.color_palette("cividis", len(torch.unique(labels))),
            # legend="full",
            s=100,
            # edgecolor='black',
            edgecolor='none',
        )
        # plt.title(title)
        plt.xticks(fontsize=25)
        plt.yticks(fontsize=25)
        legend = plt.legend(frameon=False, framealpha=1, loc=3, fontsize=25)
        self.export_legend(ckpt_path, model_id, legend,  f'{self.dataset}_legend_tsne')
        # plt.legend(fontsize=25)
        self.save_plot_in_model_folder(ckpt_path, model_id, plt, plot_name)
        
    def visualize_scatter_plot(self,
        reduced_representations: torch.Tensor,
        labels,
        ckpt_path,
        model_id,
        plot_name="visualization",
        title="Visualization",
    ):
        plt.figure(figsize=(6, 6))
        
        plot = sns.scatterplot(
            x=reduced_representations[:, 0],
            y=reduced_representations[:, 1],
            hue=labels.cpu(),
            palette=sns.color_palette("colorblind"),
            legend='full',  # enable legend here
            s=100,
            edgecolor='none',
        )

        # Adjust ticks every 20 steps symmetric around zero
        x_min, x_max = reduced_representations[:, 0].min().item(), reduced_representations[:, 0].max().item()
        y_min, y_max = reduced_representations[:, 1].min().item(), reduced_representations[:, 1].max().item()

        # Round ticks outward to nearest 20 multiple
        def round_down_20(x): return 20 * (x // 20)
        def round_up_20(x): return 20 * ((x + 19) // 20)

        plt.xticks(ticks=np.arange(round_down_20(x_min), round_up_20(x_max) + 1, 20), fontsize=25)
        plt.yticks(ticks=np.arange(round_down_20(y_min), round_up_20(y_max) + 1, 20), fontsize=25)

        plt.legend([], [], frameon=False)
        self.save_plot_in_model_folder(ckpt_path, model_id, plt, plot_name)
        handles, leg_labels = plot.get_legend_handles_labels()
        plt.close()  # close main plot
        fig_legend = plt.figure(figsize=(3, 2))
        legend = fig_legend.legend(handles, leg_labels, frameon=False, fontsize=25)
        self.export_legend(ckpt_path, model_id, legend, f"{self.dataset}_legend")
        plt.close(fig_legend)
        
    def save_distributions(self, dict, filename, ckpt_path, model_id):
        for true_class in dict.keys():
            # print(true_class)
            # print(dict[true_class])
            if torch.allclose(torch.sum(dict[true_class], dim=1), torch.ones(dict[true_class].size(0), device=dict[true_class].device)): # this way it is true also fro sum = 0.9999, which frequently happens for float values
                p = dict[true_class]
            else: 
                p = torch.softmax(dict[true_class], dim=1)
            if torch.allclose(torch.sum(p, dim=1), torch.ones(p.size(0), device=p.device)): 
                indices = torch.arange(dict[true_class].shape[1], device=dict[true_class].device, dtype=dict[true_class].dtype)
                mean = torch.sum(p * indices, dim=1)  # Compute mean per row
                var = torch.sum(p * (indices - mean.unsqueeze(1)) ** 2, dim=1)  # Compute variance per row
                print(f'Mean={mean}, Var={var}')

                p = p.detach().cpu().numpy()
                p = np.array(p).flatten().astype(float)
                plt.figure(figsize=(5, 4))
                # plt.bar(np.arange(len(p)), p, facecolor='#00204C', edgecolor='#00204C') #palette="Blues")
                plt.bar(np.arange(len(p)), p, facecolor='none', edgecolor='#00204C') #palette="Blues")
                plt.title(f"Label: {true_class} \n E[X]={mean.item() + 1:.2f}, Var[X]={var.item():.2f}", fontsize = 23)
                # plt.title(f"E[X]={mean.item() + 1:.2f}, Var[X]={var.item():.2f}", fontsize = 23)
                # plt.xticks([0,1,2,3,4], [1,2,3,4,5], fontsize=23)
                plt.xticks(fontsize=23)
                plt.yticks(fontsize=23)
                plt.xlabel("Class", fontsize=30)
                plt.ylabel("Output Probability", fontsize=23)
                plt.ylim(0,1)
                plt.tight_layout()
                self.save_plot_in_model_folder(ckpt_path, model_id, plt, f"{filename}_class_{true_class}")
                # plt.savefig(f"/projects/ordinal_fedlearn/Federated_ordinal_classification/results/results-ordinal-CL/class-distributions-october/{filename}_class_{true_class}.pdf")
                plt.close()
            else:
                print("Probability is not 1:", torch.sum(p,dim=1))
                break


        
    def run_representations_analysis(
        self, reduced_representations: np.array, labels_np: np.array
    ) -> str:
        sil_score = silhouette_score(reduced_representations, labels_np)
        dbi_score = davies_bouldin_score(reduced_representations, labels_np)
        ch_score = calinski_harabasz_score(reduced_representations, labels_np)
        intra_class_dist = self.intra_class_distances(reduced_representations, labels_np)
        inter_class_dist = self.inter_class_distances(reduced_representations, labels_np)

        return f"silhouette_score: {sil_score},\n davies_bouldin_score: {dbi_score},\n calinski_harabasz_score: {ch_score},\n Average Intra-Class Distance: {intra_class_dist},\n Average Inter-Class Distance: {inter_class_dist},\n Intra-Class vs Inter-Class ratio: {inter_class_dist / intra_class_dist}"
 
    def visualize_umap(
        self,
        embedding: torch.Tensor,
        labels,
        ckpt_path,
        model_id,
        plot_name="umap_visualization",
        title="UMAP Visualization",
    ):
        plt.figure(figsize=(6, 4))
        sns.scatterplot(
            x=embedding[:, 0],
            y=embedding[:, 1],
            hue=labels.cpu(),  # Assuming labels are on the CPU
            palette=sns.color_palette("colorblind"), 
            edgecolor='none',
            s=100,
        )
        # plt.title(title, fontsize=30)
        # plt.xticks(fontsize=18)
        # plt.yticks(fontsize=18)
        # plt.xlabel('UMAP 1', fontsize=23)
        # plt.xlabel('UMAP 2', fontsize=23)
        # plt.title(f"{self.dataset}", fontsize = 30)
        # plt.legend(fontsize=25)
        plt.xticks(fontsize=25)
        plt.yticks(fontsize=25)
        legend = plt.legend(frameon=False, framealpha=1, loc=3, fontsize=25)
        self.export_legend(ckpt_path, model_id, legend, f'{self.dataset}_legend_umap.pdf')
        self.save_plot_in_model_folder(ckpt_path, model_id, plt, plot_name)   
        
    def visualize_pca(
        self,
        embedding: torch.Tensor,
        labels,
        ckpt_path,
        model_id,
        plot_name="pca_visualization",
        title="PCA Visualization",
    ):
        plt.figure(figsize=(6, 4))
        sns.scatterplot(
            x=embedding[:, 0],
            y=embedding[:, 1],
            hue=labels.cpu(),  # Assuming labels are on the CPU
            palette=sns.color_palette("colorblind"), #sns.color_palette("cividis", len(torch.unique(labels))),
            edgecolor='none',
            s=100,   
        )
        plt.xticks(fontsize=25)
        plt.yticks(fontsize=25)
        # plt.title(f"{self.dataset}", fontsize = 30)
        legend = plt.legend(frameon=False, framealpha=1, fontsize=25)
        self.export_legend(ckpt_path, model_id, legend, f'{self.dataset}_legend_pca.pdf')
        self.save_plot_in_model_folder(ckpt_path, model_id, plt, plot_name)      
        
    def visualize_classwise_feature_means(
        self,
        projected: torch.Tensor,
        labels: np.array,
        ckpt_path,
        model_id,
        plot_name="classwise_feature_means_visualization",
        title="Mean Feature Vector Visualization",
    ) :
        plt.figure(figsize=(6, 6))
        unique_classes = np.unique(labels)
        custom_colors = sns.color_palette("colorblind")
        custom_colors = custom_colors[:len(unique_classes)]
        for i, (x, y) in enumerate(projected):
            plt.scatter(x, y, color=custom_colors[i], s=100, edgecolors='none')
        # # plt.text(x + 0.1, y + 0.1, str(unique_classes[i]), fontsize=25)
        # Adjust ticks every 20 steps symmetric around zero
        x_min, x_max = projected[:, 0].min().item(), projected[:, 0].max().item()
        y_min, y_max = projected[:, 1].min().item(), projected[:, 1].max().item()

        # Round ticks outward to nearest 20 multiple
        def round_down_20(x): return 20 * (x // 20)
        def round_up_20(x): return 20 * ((x + 19) // 20)

        plt.xticks(
            ticks=np.arange(round_down_20(x_min), round_up_20(x_max) + 1, 20),
            fontsize=25,
        )
        plt.yticks(
            ticks=np.arange(round_down_20(y_min), round_up_20(y_max) + 1, 20),
            fontsize=25,
        )
        self.save_plot_in_model_folder(ckpt_path, model_id, plt, plot_name)
        

    def compute_tsne(
        self, representations: torch.Tensor, n_components=2, perplexity=30, random_state=42
    ):
        tsne = TSNE(n_components=n_components, perplexity=perplexity, random_state=random_state)
        reduced_representations = tsne.fit_transform(representations)
        return reduced_representations
    
    def compute_umap(self, representations: np.array, num_classes: int, random_state=42):
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric='correlation')   # metric='cosine'    
        # Normalize and reduce
        if isinstance(representations, torch.Tensor):
            representations = representations.detach().cpu().numpy()
        scaled = StandardScaler().fit_transform(representations)
        embedding = reducer.fit_transform(scaled)
        return embedding
    
    def compute_pca(self, representations: np.array, num_classes: int, random_state=42):
        pca = PCA(n_components=2)   # metric='cosine'    
        # Normalize and reduce
        if isinstance(representations, torch.Tensor):
            representations = representations.detach().cpu().numpy()
        scaled = StandardScaler().fit_transform(representations)
        embedding = pca.fit_transform(scaled)
        return embedding

    def compute_classwise_feature_means(self, method: str, representations: np.array, labels: np.array, title="Class Mean Feature Map"):
        if isinstance(representations, torch.Tensor):
            representations = representations.detach().cpu().numpy()
        labels = np.array(labels)
        unique_classes = np.unique(labels)
        class_means = []
        for cls in unique_classes:
            cls_repr = representations[labels == cls]
            class_mean = np.mean(cls_repr, axis=0)
            class_means.append(class_mean)
        class_means = np.vstack(class_means)
        if method == 'PCA':
            pca = PCA(n_components=2)
            projected = pca.fit_transform(class_means)
        elif method == 'TSNE':
            projected = self.compute_tsne(class_means, perplexity=self.num_classes-1)
        else:
            ValueError(f'Dimension reduction method {method} is not implemented.')
        return projected  

 
    def plot_confusion_matrix(self, criterion_name, ckpt_path, model_id, matrix_str, lamda=None):
        """Parses and plots a normalized confusion matrix with larger text."""
        numbers = list(map(int, re.findall(r'\d+', matrix_str)))
        size = int(len(numbers) ** 0.5)  # Assuming square matrix
        matrix = np.array(numbers).reshape(size, size)
        
        # Normalize
        matrix_normalized = matrix.astype('float') / matrix.sum(axis=1, keepdims=True)
        
        # Plot heatmap
        colors = ["white", "#00204C"] # darkest color of cividis in matplotlib.cm
        custom_cmap = mcolors.LinearSegmentedColormap.from_list("cividis_blue", colors, N=100)
        plt.figure(figsize=(6, 6))  # Slightly bigger figure
        ax = sns.heatmap(matrix_normalized, annot=matrix, fmt='d', cmap=custom_cmap,  
                        cbar=False, square=True, linewidths=0.5, annot_kws={"size": 20})  
        ax.set_xticklabels(ax.get_xticklabels(), fontsize=25) 
        ax.set_yticklabels(ax.get_yticklabels(), fontsize=25, rotation=0)  
        plt.xlabel("Predicted Labels", fontsize=30, labelpad=10)  
        plt.ylabel("True Labels", fontsize=30, labelpad=10) 
        # plt.title(f"{self.dataset}", fontsize = 30)
        plt.tight_layout()
        if lamda:
            self.save_plot_in_model_folder(ckpt_path, model_id, plt, f"{self.dataset}_{criterion_name}_lamda_{lamda}_confusion_matrix")
        else:
            self.save_plot_in_model_folder(ckpt_path, model_id, plt, f"{self.dataset}_{criterion_name}_confusion_matrix")          
    
    def plot_class_distribution(self, all_labels, all_preds, model_id, criterion_name, lamda = None):
        preds = np.array(all_preds)
        labels = np.array(all_labels)
        correct_mask = preds == labels
        
        true_counts = np.bincount(labels, minlength=self.num_classes)
        pred_counts = np.bincount(preds, minlength=self.num_classes)
        correct_counts = np.bincount(np.array(preds[correct_mask], dtype=int), minlength=self.num_classes)
        incorrect_counts = pred_counts - correct_counts
        num_classes = max(len(true_counts), len(pred_counts), self.num_classes)

        x = np.arange(num_classes)
        bar_width = 0.3

        plt.figure(figsize=(8, 6))
        plt.bar(x - bar_width, true_counts, width=bar_width, color="#00204C", label='True distribution', alpha=0.3)
        plt.bar(x, correct_counts, width=bar_width, facecolor='none', edgecolor="#00204C", hatch = '//', label='Correct prediction')
        plt.bar(x, incorrect_counts, bottom=correct_counts, width=bar_width, facecolor='none', edgecolor="#00204C", hatch='.', label='Incorrect prediction')
        plt.xlabel("Class", fontsize=30)
        plt.ylabel("Number of Samples", fontsize=30)
        plt.xticks(fontsize=25)
        plt.yticks(fontsize=25)
        plt.tight_layout()
        if lamda:
            self.save_plot_in_model_folder(self.ckpt_path, model_id, plt, f"{self.dataset}_{criterion_name}_lamda_{lamda}_class_distribution")
        else:
            self.save_plot_in_model_folder(self.ckpt_path, model_id, plt, f"{self.dataset}_{criterion_name}_class_distribution")          
        handles, labels = plt.gca().get_legend_handles_labels()
        plt.close() 
        leg = plt.figure()
        legend = leg.legend(handles, labels, frameon=False, framealpha=1, fontsize=25)
        self.export_legend(self.ckpt_path, model_id, legend, f'{self.dataset}_legend_class_distribution')


    def plot_logit_histogram(self, logits_tensor, label, pred, index_type, idx, model_id, filename=None):
        p = torch.softmax(logits_tensor, dim=0)
        indices = torch.arange(logits_tensor.shape[0], device=logits_tensor.device, dtype=logits_tensor.dtype)
        mean = torch.sum(p * indices)
        var = torch.sum(p * (indices - mean) ** 2)

        p = p.detach().cpu().numpy()

        plt.figure(figsize=(6, 4))
        sns.barplot(x=np.arange(len(p)), y=p, palette="Blues")
        x = np.linspace(-0.5, 4.5, 500)
        gaussian = norm.pdf(x, mean.detach().cpu().numpy(), np.sqrt(var.detach().cpu().numpy()))
        plt.plot(x, gaussian, color='#00204C', lw=2, label="Gaussian Fit")
        plt.title(f"{index_type} | True: {label}, Pred: {pred} | mean={mean:.2f}, var={var:.2f}")
        plt.xlabel("Class", fontsize=25)
        plt.ylabel("Softmax Probability", fontsize=25)
        
        # print(filename)
        filename = Path(filename)
        folder_name = filename.parent.name           
        file_stem = filename.stem 
        dataset_name = filename.parent.parent.name                   
        clean_name = f"{folder_name}_{file_stem}"    

        name_part = clean_name if clean_name else f"example_{idx:04d}"
        fname = f"{self.dataset}_{index_type}_true{label}_pred{pred}_{name_part}"
        self.save_plot_in_model_folder(self.ckpt_path, model_id, plt, fname)
        plt.close()

    def analyze_and_plot_examples(self, all_labels, all_preds, all_logits, all_filenames, model_id):
        logits = all_logits
        preds = all_preds
        labels = all_labels
        filenames = all_filenames 

        correct = defaultdict(list)
        off_by_1 = defaultdict(list)
        off_by_2plus = defaultdict(list)

        for idx, (true, pred) in enumerate(zip(labels, preds)):
            # diff = abs(pred - true)
            true = int(true)  # ⬅ Convert to Python int
            pred = int(pred)  # ⬅ Convert to Python int
            diff = abs(pred - true)
            
            if pred == true:
                correct[true].append(idx)
            elif diff == 1:
                off_by_1[true].append(idx)
            elif diff >= 2:
                off_by_2plus[true].append(idx)

        def process_group(example_dict, label):
            for cls in range(self.num_classes):
                print(f'cls: {cls}')
                for idx in example_dict.get(cls, [])[:5]:
                    print('idx', idx)
                    self.plot_logit_histogram(
                        logits_tensor=logits[idx],
                        label=labels[idx],
                        pred=preds[idx],
                        index_type=label,
                        idx=idx,
                        model_id=model_id,
                        filename=filenames[idx]
                    )

        process_group(correct, "correct")
        process_group(off_by_1, "off_by_1")
        process_group(off_by_2plus, "off_by_2plus")

    def compute_misclassification_summary(self, all_labels, all_preds):
        preds = np.array(all_preds)
        labels = np.array(all_labels)
        misclass_counts = defaultdict(int)

        for true, pred in zip(labels, preds):
            if true != pred:
                misclass_counts[true] += 1

        representation_analysis = "Misclassification Analysis:\n"
        for cls in range(self.num_classes):
            count = misclass_counts.get(cls, 0)
            representation_analysis += f"Class {cls}: {count} misclassifications\n"

        self.save_results_to_file(ckpt_path=self.ckpt_path, results_message=representation_analysis)

    def export_legend(self, ckpt_path, model_id, legend, filename="legend.png"):
        fig  = legend.figure
        fig.canvas.draw()
        bbox  = legend.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        self.save_plot_in_model_folder(ckpt_path, model_id, plt, filename)
        # fig.savefig(Path("/projects/ordinal_fedlearn/OrdinalDRGrading/results/Plot-data/plots") / filename, dpi="figure", bbox_inches=bbox)  

    def run_test(self):
        df_test = self.read_toc(path_to_toc=self.patch_to_toc)
        seed_everything(42)
        criterion_name = self.extract_criterion_name(ckpt_path=self.ckpt_path)
        self.num_classes = self.get_num_classes(config=self.config, loss=criterion_name)
        df_converted = self.convert_labels(df=df_test, cardinality=self.num_classes)
        test_dataloader, num_examples = self.load_dr_test( 
            df=df_converted,
            data_dir=self.data_dir,
            num_classes=self.num_classes,
            batch_size= self.batch_size,
            num_workers=self.num_workers,
        )
        print(f"Test dataloader created! num_samples: {num_examples}")
        model = self.get_model(
            model_name=self.model_name,
            pretrained=self.pretrained,
            config=self.config,
            loss=criterion_name,
        )
        checkpoint = torch.load(f=self.ckpt_path)
        model.load_state_dict(checkpoint)
        model = model.to(self.device)
        model.eval()
        lamda, lamda2 = self.extract_lambda(ckpt_path=self.ckpt_path)
        criterion = get_criterion(
            criterion_name=criterion_name, num_classes=self.num_classes,lamda=lamda,lamda_2=lamda2, device=self.device
        )
        criterion = criterion.to(self.device)

        all_preds = []
        all_labels = []
        all_logits = []
        # all_gradients = []
        all_representations = []
        all_filenames = []
        all_predictions = {}
        
        best_exp_MSE, worst_exp_MSE = float('inf'), 0.0
        best_filename, worst_filename = None, None
        best_pred, best_out, best_logit, worst_pred, worst_out, worst_logit = None, None, None, None, None, None

        for i, data in enumerate(tqdm(test_dataloader)): 
            images, labels, image_path = data
            images, labels = images.to(self.device), labels.to(self.device) # Allocation to GPU (0.57 MB)
            images.requires_grad = True
            layer_of_interest = model.avgpool
            batch_representations = []
            all_filenames.extend(image_path) # [0]?

            """def hook_fn(
                module, input: torch.Tensor, output: torch.Tensor, batch_representations: torch.Tensor
            ):
                # Append the output of the layer to the representations list
                batch_representations.append(
                    output.cpu().view(output.size(0), -1)
                )  # Flatten the output"""
            
            def hook_fn(module, input: torch.Tensor, output: torch.Tensor, batch_representations: torch.Tensor):
                with torch.no_grad():
                    # Append the flattened output moved to CPU
                    batch_representations.append(output.cpu().view(output.size(0), -1))
                    del output

            # Register the hook on the avgpool layer to capture representations for the current batch
            hook = layer_of_interest.register_forward_hook(
                lambda module, input, output: hook_fn(module, input, output, batch_representations)
            )
            outputs = model(images) 
            all_logits.append(outputs)
            hook.remove()

            if (
                criterion.__class__.__name__ == "OrdinalEncodingLoss"
            ):  # Adjust for your loss function name
                loss, preds = criterion(outputs, labels)
                Phat = torch.sigmoid(outputs)
                outputs = torch.cat((1 - Phat[:, :1], Phat[:, :-1] - Phat[:, 1:], Phat[:, -1:]), 1)
            elif criterion.__class__.__name__ == "WassersteinUnimodal_Wass":
                loss = criterion(outputs, labels)
                preds = torch.argmax(outputs, dim=1)
                loss = loss.mean()
            elif criterion.__class__.__name__ == "UnimodalNet":
                loss = criterion(outputs, labels)
                preds = torch.argmax(outputs, dim=1)
                loss = loss.mean()
            elif criterion.__class__.__name__ == "Expectation_based_MSE":
                loss = criterion(outputs, labels)
                preds = torch.argmax(outputs, dim=1)
                
                if loss < best_exp_MSE:
                    best_exp_MSE = loss
                    best_filename = image_path
                    best_pred, best_out, best_logit = preds, labels, outputs
                if loss > worst_exp_MSE:
                    worst_exp_MSE = loss
                    worst_filename = image_path
                    worst_pred, worst_out, worst_logit = preds, labels, outputs
            else:
                loss = criterion(outputs, labels)
                preds = torch.argmax(outputs, dim=1)
            loss.backward()  
            
            # Register the hook on the avgpool layer of the ResNet34
            layer_of_interest = (
                model.avgpool
            )  # avgpool layer is right before the final fully connected layer

            # Collect gradients w.r.t input
            gradients = images.grad.view(
                images.size(0), -1
            )  # Flatten the gradients for similarity computation

            # all_gradients.append(gradients.clone().detach().cpu())
            all_preds.extend(preds.clone().detach().cpu())
            all_labels.extend(labels.clone().detach().cpu())
            
            batch_representations = torch.cat(batch_representations, dim=0) # Stack the representations captured by the hook for this batch
            all_representations.append(batch_representations) # Collect representations and labels
            
            # Accumulation
            for lbl, out in zip(labels, outputs):
                lbl = lbl.item()
                if lbl not in all_predictions:
                    all_predictions[lbl] = [out.detach().cpu()]
                else:
                    all_predictions[lbl].append(out.detach().cpu())                     

            
        # normalize
        normalized_predictions = {}
        for lbl, preds_list in all_predictions.items():
            preds_tensor = torch.stack(preds_list)  # shape (num_samples, num_classes)
            normalized_predictions[lbl] = preds_tensor.mean(dim=0, keepdim=True)  # still 2D
        
        
        # -------------- Save image path -----------------
        if best_filename is not None:
            worst_best_exp_MSE = f'\n-- Best Filename exp_MSE --\n  Filename: {best_filename}\n  Loss: {best_exp_MSE}\n  Logit:{best_logit}\n  True/Pred: {best_out}/{best_pred}\n\n-- Worst Filename exp_MSE --\n  Filename: {worst_filename}\n  Loss: {worst_exp_MSE}\n  Logit:{worst_logit}\n  True/Pred: {worst_out}/{worst_pred}'
            # print(worst_best_exp_MSE)
            self.save_results_to_file(ckpt_path=self.ckpt_path, results_message=worst_best_exp_MSE)
        # ------------------------------------------------
        
        ## --------------- Confusion matrix ------------------
        # Flatten the stacked tensor to 1D
        flattened_labels = np.array([t for t in all_labels]) 
        flattened_preds = np.array([t for t in all_preds]) 
        conf_matrix = confusion_matrix(flattened_labels, flattened_preds)
        ## ---------------------------------------------------

        preds_eval = torch.stack(all_preds)
        labels_eval = torch.stack(all_labels)
        
        # Stack all the collected gradients into a single tensor
        # all_gradients = torch.cat(all_gradients, dim=0)
        all_representations = torch.cat(all_representations, dim=0)
        all_logits = torch.cat(all_logits, dim=0)
        
        metrics = self.get_metrics(preds=preds_eval.numpy(), labels=labels_eval.numpy())
        model_id = self.extract_model_id(ckpt_path=self.ckpt_path)
        metrics_message = f"Model name: {model_id}\nMetrics: {metrics}\n"
        print(metrics_message)
        self.save_results_to_file(ckpt_path=self.ckpt_path, results_message=metrics_message)
        
        
        representations_np = all_representations.numpy()
        labels_np = labels_eval.numpy()
        reduced_representations = self.compute_tsne(representations_np)
        self.visualize_scatter_plot(
            reduced_representations=reduced_representations,
            labels=labels_eval,
            ckpt_path=self.ckpt_path,
            model_id=model_id,  
            plot_name=f"{self.dataset}_{criterion_name}_tsne_visualization",  
        )

        representation_analysis = self.run_representations_analysis(
            reduced_representations=reduced_representations, labels_np=labels_np
        )
        print(representation_analysis)
        self.save_results_to_file(ckpt_path=self.ckpt_path, results_message=representation_analysis)
        
        embedding_umap = self.compute_umap(representations = representations_np, num_classes = self.num_classes)
        self.visualize_scatter_plot(
            reduced_representations=embedding_umap,
            labels=labels_eval,
            ckpt_path=self.ckpt_path,
            model_id=model_id,  
            plot_name=f"{self.dataset}_{criterion_name}_umap_visualization",  
        )
        
        embedding_pca = self.compute_pca(representations = representations_np, num_classes = self.num_classes)
        self.visualize_scatter_plot(
            reduced_representations=embedding_pca,
            labels=labels_eval,
            ckpt_path=self.ckpt_path,
            model_id=model_id,  
            plot_name=f"{self.dataset}_{criterion_name}_pca_visualization",  
        )
        
        projected_pca = self.compute_classwise_feature_means(method = 'PCA', representations = representations_np, labels = labels_np)
        self.visualize_classwise_feature_means(
            projected = projected_pca,
            labels = labels_np,
            ckpt_path=self.ckpt_path,
            model_id=model_id,
            plot_name=f"{self.dataset}_{criterion_name}_PCA_means_visualization",
        )

        ## --------------- Confusion matrix ------------------
        print(f'\nConfusion matrix: \n{np.array2string(conf_matrix)}')
        self.plot_confusion_matrix(criterion_name, self.ckpt_path, model_id, np.array2string(conf_matrix))
        self.save_results_to_file(ckpt_path=self.ckpt_path, results_message="\nConfusion matrix:\n" +np.array2string(conf_matrix))
        ## ---------------------------------------------------
        
        self.plot_class_distribution(all_labels, all_preds, model_id, criterion_name)
        self.compute_misclassification_summary(all_labels, all_preds)
        
        dataset_name = Path(image_path[0]).parent.parent.name   
        self.save_distributions(normalized_predictions, filename=f'{dataset_name}_{criterion_name}_normalized_predictions', ckpt_path = self.ckpt_path, model_id = model_id)


def extract_lamda_value_from_path(base_path: str) -> float:
    """
    If base_path ends with 'lamda_{some value}' or 'lamda_{some value}_lamda2_{some value 2}', this function searches in the parent directory
    for files or folders starting with that base path and ending in a float (e.g. lamda_0.1).
    It returns the float(s) it finds after 'lamda_'/'lamda2_', else it returns None.
    """
    parent_dir = os.path.dirname(base_path)
    prefix = os.path.basename(base_path)
    print(parent_dir)
    print(base_path)

    # List entries in the same directory
    try:
        for entry in os.listdir(parent_dir):
            if entry.startswith(prefix):
                # match = re.search(r"lamda_([0-9]*\.?[0-9]+)", entry)
                # match2 = re.search(r"lamda_([0-9]*\.?[0-9]+)_lamda2_([0-9]*\.?[0-9]+)", entry)
                match2 = re.search(r"lamda_([0-9]+(?:\.[0-9]+)?)_lamda2_([0-9]+(?:\.[0-9]+)?)", entry)
                match = re.search(r"lamda_([0-9]+(?:\.[0-9]+)?)", entry)
                if match2:
                    # print(match2)
                    return float(match2.group(1)), float(match2.group(2))
                elif match:
                    # print(match)
                    return float(match.group(1)), None
    except FileNotFoundError:
        print(f"Directory does not exist: {parent_dir}")
    return None, None        

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, help="Name of dataset to use; available datasets: Aptos, IDRiD, DeepDr, RLDR or DDR")
    args = parser.parse_args()
    print(f"Running tests...")
    current_dir = Path(__file__).parent
    splitter_config_path = current_dir / "conf" / "test.yaml"
    
    for criterion_name in ['ce', 'binomial', 'ordinal_encoding', 'unimodalnet']: 
        for fold in [0,1,2,3,4]:
            config = parse_yaml(splitter_config_path)
            config["Test"]["ckpt_path"] = config["Test"]["ckpt_path"] + f"/centralised/{args.dataset}_10.0_0.99_{criterion_name}/{fold}/train/checkpoints/best_wilson.ckpt" 
            tester = TestModels(config=config, dataset=args.dataset)
            print(f"Running tests {args.dataset}_10.0_0.99_{criterion_name} ...")
            tester.run_test()
            
    for criterion_name in ['Lp', 'wu_wass', 'exp_MSE']:
        for fold in [0,1,2,3,4]:
            config = parse_yaml(splitter_config_path)
            lamda, _ = extract_lamda_value_from_path(config["Test"]["ckpt_path"] + f"/centralised/{args.dataset}_10.0_0.99_{criterion_name}_lamda_")
            config["Test"]["ckpt_path"] = config["Test"]["ckpt_path"] + f"/centralised/{args.dataset}_10.0_0.99_{criterion_name}_lamda_{lamda}/{fold}/train/checkpoints/best_wilson.ckpt"
            tester = TestModels(config=config, dataset=args.dataset)
            print(f"Running tests {args.dataset}_10.0_0.99_{criterion_name}_lamda_{lamda} ...")
            tester.run_test()
            
    for criterion_name in ['mvl']:
        for fold in [0,1,2,3,4]:
            config = parse_yaml(splitter_config_path)
            lamda, lamda2 = extract_lamda_value_from_path(config["Test"]["ckpt_path"] + f"/centralised/{args.dataset}_10.0_0.99_{criterion_name}_lamda_")
            config["Test"]["ckpt_path"] = config["Test"]["ckpt_path"] + f"/centralised/{args.dataset}_10.0_0.99_{criterion_name}_lamda_{lamda}_lamda2_{lamda2}/{fold}/train/checkpoints/best_wilson.ckpt"
            tester = TestModels(config=config, dataset=args.dataset)
            print(f"Running tests {args.dataset}_10.0_0.99_{criterion_name}_lamda_{lamda}_lamda2_{lamda2} ...")
            tester.run_test()

    print('---------------- END ----------------')


if __name__ == "__main__":
    main()