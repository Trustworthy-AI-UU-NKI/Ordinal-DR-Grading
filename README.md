# Ordinal Diabetic Retinopathy (DR) grading 
GitHub repository for the Expectation Mean Squared Error (exp_MSE) loss for Diabetic Retinopathy (DR) grading in *Preserving Ordinality in Diabetic Retinopathy Grading through a Distribution-Based Loss Function*, submitted to NLDL (2026)

## Data
We used the preprocessed datasets Aptos, IDRiD, DeepDR, RLDR and DDR from [GDRBench](https://github.com/chehx/DGDR/tree/main/GDRBench) by [Che et al.](https://arxiv.org/abs/2307.04378) in *Towards generalizable diabetic retinopathy grading in unseen domains*.
- A description to access/download the datasets can be found [here](https://github.com/chehx/DGDR/tree/main/GDRBench), with a detailed description to pre-process the data.
- Train/test splits for all datasets are provided [here](https://github.com/chehx/DGDR/tree/main/GDRBench/splits), in our repository you can find them [here](https://github.com/lenastelter/Ordinal-DR-Grading/tree/main/data-splits).

## Code Structure
**1. Run [`data/Splitter.py`](https://github.com/lenastelter/Ordinal-DR-Grading/blob/main/OrdinalDRGrading/data/Splitter.py) to obtain data splits (thus, Federated Learning approaches can be applied)**
  - Data splits will be saved in folder [`data/splits`](https://github.com/lenastelter/Ordinal-DR-Grading/blob/main/OrdinalDRGrading/data/splits).
  - Change [`conf/split_data.yaml`](https://github.com/lenastelter/Ordinal-DR-Grading/blob/main/OrdinalDRGrading/conf/split_data.yaml) file to adjust split settings. For normal (centralized learning) use the $p$ and $alpha$ values in the code. For further information about this, we refer to [Corbetta et al.](https://openreview.net/pdf?id=44K3Ep53Ub).
  - Bubbleplots for the splits will be saved in `results/bubbleplots/DATASET`, which need to be created and included in [`conf/split_data.yaml`](https://github.com/lenastelter/Ordinal-DR-Grading/blob/main/OrdinalDRGrading/conf/split_data.yaml).

**2. For hyperparameter tuning run [`centralised/hyperparameter_tuning.py`](https://github.com/lenastelter/Ordinal-DR-Grading/blob/main/OrdinalDRGrading/centralised/hyperparameter_tuning.py)**
  - The intervals for which we optimized are given in the paper and in the script.
  - Adjust the optimization details in [`conf/centralised_hyperparameter_tuning.yaml`](https://github.com/lenastelter/Ordinal-DR-Grading/blob/main/OrdinalDRGrading/conf/centralised_hyperparameter_tuning.yaml).
  - Add `argparse` commands `--dataset` ("Aptos", "IDRID", "DEEPDR", "RLDR" or "DDR") and `--cardinality` ("classification_5_classes").
    
**3. For training run [`centralised/main.py`](https://github.com/lenastelter/Ordinal-DR-Grading/blob/main/OrdinalDRGrading/centralised/main.py)**
  - The training details are given in the paper.
  - Training details, such as the loss, can be changed in [`conf/centralised.yaml`](https://github.com/lenastelter/Ordinal-DR-Grading/blob/main/OrdinalDRGrading/conf/centralised.yaml).
  - Add `argparse`commands `--dataset` ("Aptos", "IDRID", "DEEPDR", "RLDR" or "DDR") and `--cardinality` ("classification_5_classes") and, if applicable, a hyperparameter `--lamda`.
    
**4. For testing run [`Test.py`](https://github.com/lenastelter/Ordinal-DR-Grading/blob/main/OrdinalDRGrading/Test.py)**
  - Adjust paths in [`conf/test.yaml`](https://github.com/lenastelter/Ordinal-DR-Grading/blob/main/OrdinalDRGrading/conf/test.yaml). The folder of the experiments is the checkpoint path, methods and split seeds to test can be changed in [`Test.py`](https://github.com/lenastelter/Ordinal-DR-Grading/blob/main/OrdinalDRGrading/Test.py).
  - Add `argparse`command `--dataset` ("Aptos", "IDRID", "DEEPDR", "RLDR" or "DDR").
  - Testing will include metrics, feature analysis, histograms and confusion matrices.

**5. Obtaining averaged test results by using [`averaged-test-results.ipynb`](https://github.com/lenastelter/Ordinal-DR-Grading/blob/main/OrdinalDRGrading/averaged-test-results.ipynb)**
  - Insert path to your results
  - The first cell will return the average over seeds 0-5, the second cell returns the overall average across all datasets.

## exp_MSE Loss
The exp_MSE implementation is available in [utils/losses.py](https://github.com/lenastelter/Ordinal-DR-Grading/blob/main/OrdinalDRGrading/utils/losses.py). It can be used like any other loss function and requires specifying the number of classes and the hyperparameter

## Ordinal Baselines
- Ordinal Encoding (OE) from [Frank et al.](https://www.researchgate.net/publication/226877154_A_Simple_Approach_to_Ordinal_Classification) in *A Simple Approach to Ordinal Classification*. We use the implementations by [Corbetta et al.](https://openreview.net/pdf?id=44K3Ep53Ub) in *Understanding the Impact of Client Heterogeneity on Ordinal Classification in Federated Medical Image Analysis*, available [here](https://github.com/Trustworthy-AI-UU-NKI/Federated_Ordinal_Learning).
- Binomial Cross Entropy (BCE) from  [Liu et al.](https://www.sciencedirect.com/science/article/pii/S0925231220300618?casa_token=OPW8c93RP64AAAAA:-FrcuSKPxKTkFSBUJWFE_S896VXe04-xgC8SITIH2Qem2KNU5vnj03pffqoleQZhEL9d6VvxKg) in *Unimodal regularized neuron stick-breaking for ordinal classification*. We use the implementations from the [`dlordinal`](https://github.com/ayrna/dlordinal) library by [Bérchez-Moreno et al.](https://arxiv.org/abs/2407.17163) in *dlordinal: A Python package for deep ordinal classification*.
- UnimodalNet (UN), Wasserstein-Unimodal-Wasserstein (WU-Wass) from [Cardoso et al.](https://arxiv.org/abs/2303.04547) in *Unimodal Distributions for Ordinal Regression*, the implementations are available [here](https://github.com/rpmcruz/unimodal-ordinal-regression/blob/main/losses.py).
- $L_p$ label smoothing from [Vargas et al.](https://doi.org/10.1016/j.asoc.2023.110191) in *Exponential loss regularisation for encouraging ordinal constraint to shotgun stocks quality assessment*, the implementation is available [here](https://github.com/victormvy/ur-exponential-loss/tree/main).
- Mean-Variance Loss (MVL) from [Pan et al.](https://openaccess.thecvf.com/content_cvpr_2018/papers/Pan_Mean-Variance_Loss_for_CVPR_2018_paper.pdf) in *Mean-Variance Loss for Deep Age Estimation from a Face*.

## Acknowledgements
We thank [Federated_Ordinal_Learning](https://github.com/Trustworthy-AI-UU-NKI/Federated_Ordinal_Learning) for the code base of this project.
