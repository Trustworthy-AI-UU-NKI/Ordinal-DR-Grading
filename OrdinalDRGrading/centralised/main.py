import argparse
import re
from pathlib import Path
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import torch
import sys
import os

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(project_root))
from OrdinalDRGrading.utils.misc import parse_yaml, seed_everything, seed_worker
from OrdinalDRGrading.utils.data import get_imageids_and_labels_per_centre, load_dr_federated
from OrdinalDRGrading.utils.centralised_learning import train
from OrdinalDRGrading.utils.utils import log_message_to_file

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, help="Name of dataset to use; available datasets: Aptos, IDRiD, DeepDR, RLDR or DDR")
    parser.add_argument("--cardinality", type=str, help="Cardinality of classes: classification_5_classes")
    parser.add_argument("--lamda", type=float, default=0.0)
    parser.add_argument("--lamda_2", type=float, default=0.0)
    args = parser.parse_args()
    num_classes = re.search(r"classification_(\d+)_classes", args.cardinality).group(1)
    current_dir = Path(__file__).parent
    centralised_config_path = current_dir.parent / "conf" / "centralised.yaml"
    config = parse_yaml(centralised_config_path)

    path_to_splits, seed, data_dir = (
        config[args.dataset][key] for key in ["path_to_splits", "seed", "data_dir"]
    )

    (
        alpha_p_combinations,
        num_folds,
        batch_size,
        num_workers,
        val_size,
        augmentations,
        criterion_name,
        model_name,
        pretrained,
        accumulation_steps,
        save_path,
        epochs,
        lr,
    ) = (
        config["train"][key]
        for key in [
            "alpha_p_combinations",
            "num_folds",
            "batch_size",
            "num_workers",
            "val_size",
            "augmentations",
            "loss",
            "model_name",
            "pretrained",
            "accumulation_steps",
            "save_path",
            "epochs",
            "lr",
        ]
    )

    data_dir = Path(data_dir)
    seed_everything(seed)
    
    # seed workers
    g = torch.Generator()
    g.manual_seed(seed)
    
    # Enforce deterministic behavior ; IMPORTANT FOR REPLICATION
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # must be before any torch op
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    classification_csv = pd.read_csv(Path(path_to_splits) / f"{args.cardinality}.csv")
    for alpha, p in alpha_p_combinations:
        print(f"\nProcessing experiments for Alpha: {alpha}, P: {p}")
        if args.lamda == 0.0:
            name_of_run = f"{args.dataset}_{alpha}_{p}_{criterion_name}"
        elif args.lamda != 0.0 and args.lamda_2 == 0.0:
            name_of_run = f"{args.dataset}_{alpha}_{p}_{criterion_name}_lamda_{args.lamda}"
        elif args.lamda != 0.0 and args.lamda_2 != 0.0:
            name_of_run = f"{args.dataset}_{alpha}_{p}_{criterion_name}_lamda_{args.lamda}_lamda2_{args.lamda_2}"
        else:
            print("Something with lambda went wrong.")

        for fold in range(num_folds):
            print(f"    Processing Fold: {fold}")
            image_ids_labels_per_centre = get_imageids_and_labels_per_centre(
                classification_csv, fold, alpha, p
            )
            data_collection: dict[int, tuple[dict[str, DataLoader | None], dict[str, int]]] = {}
            _val_dfs: list[pd.DataFrame] = []
            _train_dfs: list[pd.DataFrame] = []
            for centre, image_ids_labels in image_ids_labels_per_centre.items():
                df = pd.DataFrame(image_ids_labels, columns=["Filename", "Label"])
                print('Counts:', df['Label'].value_counts())
                train_df, val_df = train_test_split(
                    df, test_size=val_size, random_state=seed, stratify=df["Label"]
                )
                _val_dfs.append(val_df)
                _train_dfs.append(train_df)

            val_dfs = pd.concat(_val_dfs)
            train_dfs = pd.concat(_train_dfs)
            dataloaders, num_examples = load_dr_federated( 
                train_df=train_dfs,
                val_df=val_dfs,
                data_dir=data_dir,
                num_classes=num_classes,
                augmentations=augmentations,
                centre_number=centre,
                batch_size=batch_size, 
                num_workers=num_workers,
                worker_init_fn=seed_worker,
                generator=g,
            )

            print(f"Successfully created all dataloaders...\nnum_examples: {num_examples}")

            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

            print(f"MODEL NAME: {model_name}")
            print(f"PRETRAINED: {pretrained}")
            print(f"NUM_CLASSES: {num_classes}")

            train_loss, val_loss, _ = train(
                config=config,
                model_name=model_name,
                pretrained=pretrained,
                criterion_name=criterion_name,
                accumulation_steps=accumulation_steps,
                dataloader_train=dataloaders["train"],
                dataloader_val=dataloaders["validation"],
                device=device,
                save_path=Path(save_path),
                name_of_run=name_of_run,
                fold=str(fold),
                epochs=epochs,
                lr=lr, 
                lamda=args.lamda,
                lamda_2=args.lamda_2,
                seed=seed,                      
            )

    # log hyperparameters and important infos:
    log_file_name = save_path + f"/{args.dataset}_train_infos_and_hyperparameter.txt"
    log_message = f"--- Training information ---\n\nBatch size: {str(batch_size)}\nNum workers: {str(num_workers)}\nValid set size: {str(val_size)}\nLoss: {criterion_name}\nLambda:{str(args.lamda)}\nModel name: {str(model_name)}\nAccumulation steps: {str(accumulation_steps)}\nEpochs: {str(epochs)}\nLearning rate: {str(lr)}"
    log_message_to_file(log_file_name, log_message)