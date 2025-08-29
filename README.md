# Ordinal Diabetic Retinopathy (DR) grading 
GitHub repository for the Expectation Mean Squared Error (exp_MSE) loss for Diabetic Retinopathy (DR) grading in *Preserving Ordinality in Diabetic Retinopathy Grading through a Distribution-Based Loss Function*, submitted to NLDL (2025)


## Data
We used the preprocessed datasets Aptos, IDRiD, DeepDR, RLDR and DDR from [GDRBench](https://github.com/chehx/DGDR/tree/main/GDRBench) by [Che et al.](https://arxiv.org/abs/2307.04378) in *Towards generalizable diabetic retinopathy grading in unseen domains*.
- A description to access/download the datasets can be found [here](https://github.com/chehx/DGDR/tree/main/GDRBench), with a detailed description to pre-process the data.
- Train/test splits for all datasets are provided [here](https://github.com/chehx/DGDR/tree/main/GDRBench/splits).

## exp_MSE Loss
The exp_MSE implementation is available in [exp_MSE.py](https://github.com/lenastelter/Ordinal-DR-Grading/exp_MSE.py). It can be used like any other loss function and requires specifying the number of classes and the hyperparameter

## Ordinal Baselines
- Ordinal Encoding (OE) from [Frank et al.](https://www.researchgate.net/publication/226877154_A_Simple_Approach_to_Ordinal_Classification) in *A Simple Approach to Ordinal Classification*. We use the implementations by [Corbetta et al.](https://openreview.net/pdf?id=44K3Ep53Ub) in *Understanding the Impact of Client Heterogeneity on Ordinal Classification in Federated Medical Image Analysis*, available [here](https://github.com/Trustworthy-AI-UU-NKI/Federated_Ordinal_Learning).
- Binomial Cross Entropy (BCE) from  [Liu et al.](https://www.sciencedirect.com/science/article/pii/S0925231220300618?casa_token=OPW8c93RP64AAAAA:-FrcuSKPxKTkFSBUJWFE_S896VXe04-xgC8SITIH2Qem2KNU5vnj03pffqoleQZhEL9d6VvxKg) in *Unimodal regularized neuron stick-breaking for ordinal classification*. We use the implementations from the [`dlordinal`](https://github.com/ayrna/dlordinal) library by [Bérchez-Moreno et al.](https://arxiv.org/abs/2407.17163) in *dlordinal: A Python package for deep ordinal classification*.
- UnimodalNet (UN), Wasserstein-Unimodal_wasserstein (WU-Wass) from [Cardoso et al.](https://arxiv.org/abs/2303.04547) in *Unimodal Distributions for Ordinal Regression*, the implementations are available [here](https://github.com/rpmcruz/unimodal-ordinal-regression/blob/main/losses.py).
- L_p label smoothing (L_p) from [Vargas et al.](https://doi.org/10.1016/j.asoc.2023.110191) in *Exponential loss regularisation for encouraging ordinal constraint to shotgun stocks quality assessment*, the implementation is available [here](https://github.com/victormvy/ur-exponential-loss/tree/main).
