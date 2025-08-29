import pandas as pd
from torch.utils.data import DataLoader, Dataset
import pandas as pd
from pathlib import Path
from torchvision import transforms # for augmentations adapted from https://github.com/Qinkaiyu/CLIP-DR/blob/main/clipdr/runnerr/utils.py for DR data sets
from torchvision.transforms import v2
from PIL import Image

class DR(Dataset):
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
        }

        # Apply transform to training data
        if self.transform:
            training_data["image"] = self.transform(training_data["image"])

        return (
            training_data["image"], 
            training_data["label"],
        )

    def __len__(self):
        return len(self.data)
    

def get_imageids_and_labels_per_centre(df: pd.DataFrame, fold_num: int, alpha: float, p: float):
    """
    Retrieves imges IDs and their corresponding labels grouped by centre for a given fold, alpha, and p combination.
    """

    # Construct the column name based on the fold, alpha and p
    column_name = f"Fold_{fold_num}_Alpha_{alpha}_P_{p}"

    if column_name not in df.columns:
        raise ValueError(f"Column {column_name} not found in dataset.")

    # Group by centre (based on column_name) and retrieve filenames and labels
    image_ids_labels_per_centre = (
        df.groupby(column_name).apply(lambda x: list(zip(x["Filename"], x["Label"]))).to_dict()
    )

    return image_ids_labels_per_centre

def load_dr_federated(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    data_dir: Path,
    num_classes: int,
    augmentations: bool,
    centre_number: int,
    batch_size: int,
    num_workers: int,
    worker_init_fn: int,
    generator,
):
    """
    Split the list of (image_ids, labels) into training and validation sets.
    """
    # the transformations are used similary to the example here: https://github.com/Qinkaiyu/CLIP-DR/blob/main/default.yaml
    transforms_cfg = {"input_transforms": ["random_resized_crop", "random_hflip", "colorjittet", "random_vflip", "random_rotation", "normalize"], 
                      "input_resize": [256, 256],
                      "input_size": [224, 224],
                      "pixel_mean": [0.485, 0.456, 0.406],
                      "pixel_std": [0.229, 0.224, 0.225]
                      }
    
    train_transforms, eval_transforms = get_transforms(**transforms_cfg)

    train_dataset = (
        DR(
            train_df,
            data_dir,
            num_classes,
            transform=(train_transforms if augmentations else eval_transforms),
        )
        if centre_number is not None
        else []
    )
    val_dataset = DR(
        val_df,
        data_dir,
        num_classes,
        eval_transforms,
    )
    
    train_loader = (
        DataLoader(
            train_dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            worker_init_fn=worker_init_fn,
            generator=generator,
            drop_last=True,
            shuffle=True,
            persistent_workers=True,
        )
        if centre_number is not None
        else None
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        num_workers=num_workers,
        worker_init_fn=worker_init_fn,
        generator=generator,
        drop_last=True,
        shuffle=False,
        persistent_workers=True, 
    )
    
    num_examples = {"train": len(train_dataset), "validation": len(val_dataset)}

    return {"train": train_loader, "validation": val_loader}, num_examples


## adapted from: https://github.com/Qinkaiyu/CLIP-DR/blob/main/clipdr/runnerr/utils.py
def get_transforms(
    input_transforms,
    input_resize,
    input_size,
    pixel_mean,
    pixel_std,
):
    transform_train = []
    transform_test = []
    
    if "random_resized_crop" in input_transforms:
        transform_train.append(transforms.Resize(input_resize))
        transform_test.append(transforms.Resize(input_resize))

        transform_train.append(transforms.CenterCrop(input_size))
        transform_test.append(transforms.CenterCrop(input_size))

    if "random_hflip" in input_transforms:
        transform_train.append(transforms.RandomHorizontalFlip())

    transform_test.append(transforms.ToTensor())
    if "colorjittet" in input_transforms:
        transform_train.append(transforms.ColorJitter(0.3, 0.3, 0.3, 0.3))

    ## See https://link.springer.com/article/10.1007/s10462-023-10453-z/tables/4 what augmentations are typically used for DR
    if "random_vflip" in input_transforms:
        transform_train.append(transforms.RandomVerticalFlip()) 

    if "random_rotation" in input_transforms:
        transform_train.append(transforms.RandomRotation(degrees=90))
        
    if "gaussian_blur" in input_transforms:
        transform_train.append(transforms.GaussianBlur(kernel_size=(5,5))) 
    
    if "gaussian_noise" in input_transforms:
        transform_train.append(v2.GaussianNoise())
    
    if "random_cropping" in input_transforms: 
        transform_train.append(transforms.RandomCrop(128))
            
    if "random_affine" in input_transforms:
        transform_train.append(transforms.RandomAffine(degrees=25, translate=(0.15, 0.14), scale=(0.8, 1.2), shear=10))
        
    if "random_elastics" in input_transforms:
        transform_train.append(transforms.ElasticTransform())

    transform_train.append(transforms.ToTensor())

    if "normalize" in input_transforms:
        transform_train.append(transforms.Normalize(pixel_mean, pixel_std))
        transform_test.append(transforms.Normalize(pixel_mean, pixel_std))
    transform_train = transforms.Compose(transform_train)
    transform_test = transforms.Compose(transform_test)

    return transform_train, transform_test