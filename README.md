# Disentangled Explanations with Clustering Extensions 

This repository extends the DRSA demo code from the paper "Disentangled Explanations of Neural Network Predictions by Finding Relevant Subspaces" with clustering-based subspace discovery. Instead of relying only on random subspaces or PCA, this project compares three methods for identifying relevant disentangled concepts:

- **Random Basis** — Original baseline using randomly selected spatial points.  
- **Activation Clusters** — K-Means on feature activation maps (`act.npy`) to find representative visual concepts.  
- **Context Clusters** — K-Means on relevance gradients/context (`ctx.npy`) to group features by their contribution to predictions (supporting vs. opposing).

## New Features

- `ClusterBasisProducer` — Module (in `cxai/inspector/construction.py` or defined inline in notebooks) to generate inspection bases using K‑Means.  
- Comparative notebook workflow to visualize Random, Activation, and Context explanations side-by-side.  
- Enhanced "Red/Blue" heatmaps to distinguish Supporting (Red) and Opposing (Blue) evidence.

## Setup & Installation

We use Python version 3.8.6. Necessary dependencies can be installed via

#### Install dependencies :
```bash
pip install -r requirements.txt
```


## How to Run the Analysis

A Jupyter notebook runs the comparison experiments.

#### 1. From the project root, set `PYTHONPATH` so notebooks can import `cxai`:
```bash
PYTHONPATH=$(pwd) jupyter notebook
```
(Alternatively append `sys.path.append("..")` at the top of notebooks if running from `notebooks/`.)

#### 2. Open the notebook:
- `notebooks/clustering_analysis.ipynb` — clustering comparison workflow

#### 3. Run the comparison:
- Loads VGG-16
- Initializes Random, Activation, and Context inspectors
- Iterates images (configured in the notebook)
- Generates and saves comparison plots to `analysis_outputs/`

##### Example output files:
- `method_1_random.png` — baseline (random points)  
- `method_2_activation_clusters.png` — activation-based clusters  
- `method_3_context_clusters.png` — context-based clusters (supporting vs. opposing)

## Project Structure

- `cxai/` — core library (explainers, inspectors, producers)  
- `notebooks/` — analysis notebooks  
    - `disentangled-explanations.ipynb` — original demo  
    - `clustering_analysis.ipynb` — clustering comparison  
- `data/` — input images and precomputed activations  
- `notebooks/analysis_outputs/` — generated visualizations

## Citation
```
@ARTICLE{10497845,
    author={Chormai, Pattarawat and Herrmann, Jan and Müller, Klaus-Robert and Montavon, Grégoire},
    journal={IEEE Transactions on Pattern Analysis and Machine Intelligence}, 
    title={Disentangled Explanations of Neural Network Predictions by Finding Relevant Subspaces}, 
    year={2024},
    doi={10.1109/TPAMI.2024.3388275}
}
```
