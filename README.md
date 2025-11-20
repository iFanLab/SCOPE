# SCOPE: Structural COmplementary hyPergraph dEfense

This repository provides the official implementation of **SCOPE**, a hypergraph defense framework introduced in our paper *"[Structural Complementary Hypergraph Defense Framework against Adversarial Attacks](https://www.sciencedirect.com/science/article/pii/S0950705125019355)"*. SCOPE integrates deep and shallow structural dependency branches to achieve high-order representation capacity and structural robustness.

## Key Contributions

1. **Deep and Shallow Structural Dependency Module**: The deep structural dependency branch captures high-order semantics, while the shallow structural dependency branch reduces sensitivity to structural perturbations.
2. **Prediction Smoothing Regularization Based on Structural Purification**: The structural purification strategy is introduced to filter unreliable connections. Then, the prediction smoothing regularization is employed on the purified graph to improve the reliability of model predictions.
3. **Extensive Validation**: We adapt five adversarial structural attacks from conventional graphs to the hypergraph setting and compare SCOPE with 17 baselines under poisoning and evasion attacks. The results demonstrate that SCOPE outperforms existing HGNNs, achieving superior high-order representational ability and robustness.

## Repository Structure

```bash
SCOPE/
├── data/           # Datasets
├── config.json     # Experimental hyperparameter configs
├── datasets.py     # Data loading and preprocessing module
├── encoder.py      # Deep and shallow structural dependency module
├── main.py         # Main script for training and evaluation
├── model.py        # SCOPE model
├── utils.py        # Robust clique expansion (WES) module and other utility functions
├── env.yaml        # Conda environment config
├── train.sh        # Script for running experiments and reproducing results
└── tune_hp.sh      # Script for hyperparameter tuning
```

## Installation

1. Clone the repository:
   ```bash
   git clone git@github.com:iFanLab/SCOPE.git
   cd SCOPE
   ```
2. Set up the environment:
    ```bash
    conda env create -f env.yaml
    ```

## Usage

To reproduce the results from our paper, simply execute:
```bash
bash train.sh
```

To run a hyperparameter tuning demo (adjusts the feature similarity threshold $\delta$ as an example):
```bash
bash tune_hp.sh
```

## Citation

If you find our work useful, please consider citing our paper:
```bibtex
@article{SCOPE2025,
title = {Structural complementary hypergraph defense framework against adversarial attacks},
journal = {Knowledge-Based Systems},
volume = {332},
pages = {114897},
year = {2025},
author = {Linlin Su and Zeming Gan and Jinyan Wang and Xianxian Li}
}
```
