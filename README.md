# Convolutional Transformer for 3D Marine Fields

**Simulating Mediterranean Sea biogeochemistry with a 3D hierarchical-attention Vision Transformer in PyTorch.**

This repository contains the code and results for my MSc thesis, *Dynamic Modeling of 3-Dimensional Marine Fields: Unleashing the Power of Convolutional Transformers for Advanced Environmental Analysis* (NOVA IMS, 2023).

![Phosphate: target vs. model output](results/N1P/Target%20VS.%20Output/profondity_level_3.png)

---

## Highlights

- **3D Vision Transformer:** extends HAT-Net's Hierarchical Multi-Head Self-Attention (H-MHSA) from 2D images to 3D volumes (latitude × longitude × depth).
- **Regression, not classification:** the original image-classification head is replaced with a convolutional encoder–decoder that outputs a full 3D field.
- **Hybrid architecture:** convolutional layers capture local spatial structure, while hierarchical attention combines local (grid-level) and global relationships at lower cost than standard self-attention.
- **Low error:** test MSE between **0.0026 and 0.047** across five variables. Phosphate performs best, at **0.0026**.
- **Model size:** about **30M parameters** for the 30×30×30 model, trained on a single NVIDIA Quadro GV100 GPU.

---

## The problem

Deterministic ocean models such as MedBFM cover the whole 3D sea but are expensive to run. Direct observations from floats and satellites are accurate but sparse. This project tests whether a deep learning model can learn the relationships between marine variables and reproduce the deterministic model's output much faster.

Ocean variables are treated like the channels of an image. Instead of red, green and blue, each "pixel" (a 3D grid cell) holds physical variables. The model learns to predict a biogeochemical variable from them.

| | Variables |
|---|---|
| **Inputs** (3 channels) | Temperature, Salinity, Oxygen |
| **Outputs** (one model per variable) | Chlorophyll-a (CHLA), Net Primary Production (NPP), Phosphate (N1P), Nitrate (N3N), Medium Particulate Carbon (R6C) |

---

## Model architecture

The model builds on **HAT-Net** ([Liu et al., 2022](https://arxiv.org/abs/2106.03180)), adapted to 3D data and regression:

1. **Convolutional stem:** two 3D convolutions increase the channels from 3 to 64.
2. **Transformer stages:** blocks of 3D H-MHSA plus an MBConv-style MLP (depthwise-separable 3D convolutions, SiLU activation), with 3D convolutional downsampling between stages.
3. **Decoder:** 3D transposed convolutions upsample back to the original grid and produce a single output channel.

**H-MHSA in 3D:** the volume is split into small 3D grids. Local attention is computed inside each grid, then the feature map is average-pooled so global attention can be computed efficiently across the whole volume. The local and global results are combined with a residual connection.

| Version | Input size | Parameters | File | Used in thesis |
|---|---|---|---|---|
| Small region | 30 × 30 × 30 | ~30M | `code/hmhsa_v2.py` | ✅ |
| Full western Mediterranean | 31 × 65 × 75 | ~50M | `code/hmhsa_v1.py` | Proposed (needs more compute) |

---

## Data

The data comes from **MedBFM**, the Mediterranean Sea biogeochemistry model run by OGS (Italy) for the [Copernicus Marine Service](https://marine.copernicus.eu/). **The dataset isn't included in this repository.**

| Setting | Value |
|---|---|
| Period | 2015, weekly snapshots (`dataset.py` skips four of them) |
| Region | Latitude 36°–39°, longitude 2°–5° (between North Africa and the Balearic Islands) |
| Depth | 0–590 m |
| Resolution | 12 km horizontal, 20 m vertical |
| Train / validation split | 80% / 20% (random) |

### Expected data layout

`SEADataset` (in `dataset.py`) reads one PyTorch tensor file per weekly snapshot. It looks for them **relative to the folder you run the script from**:

```
tensor/(12, 12, 20)/model2015/
├── datetime_2015.1.pt
├── datetime_2015.2.pt
└── ...
```

Each `.pt` file holds a tensor of shape `(1, 8, D, H, W)`. The 8 channels are, in order (0-indexed):

| Index | Variable | Role |
|---|---|---|
| 0 | Temperature | input |
| 1 | Salinity | input |
| 2 | Oxygen | input |
| 3 | Chlorophyll-a (CHLA) | target option |
| 4 | Net Primary Production (NPP) | target option |
| 5 | Phosphate (N1P) | target option |
| 6 | Nitrate (N3N) | target option |
| 7 | Medium Particulate Carbon (R6C) | target option |

**Preprocessing in `dataset.py`:** the last depth level is dropped, the edge columns are trimmed, each channel is normalised with its mean and standard deviation over all snapshots, and the volume is cropped to 30 × 30 × 30. The model input is channels 0–2 (`3 × 30 × 30 × 30`) and the target is one channel (`1 × 30 × 30 × 30`).

**Choosing the target variable:** set `target_variable` at the top of `dataset.py` (3 = CHLA, 4 = NPP, 5 = N1P, 6 = N3N, 7 = R6C). Train one model per variable.

---

## Getting started

```bash
git clone https://github.com/inesfrodrigues/Convolutional-Transformer.git
cd Convolutional-Transformer/code
pip install -r requirements.txt   # TODO: add requirements.txt (torch, timm, numpy, matplotlib)
```

Train a model (thesis settings):

```bash
# run from the folder that contains tensor/(12, 12, 20)/model2015/
python main.py \
  --epochs 2000 \
  --batch-size 5 \
  --output_dir ./output
```

> **Note:** `dataset.py` currently reads the data from `./tensor/(12, 12, 20)/model2015/` and ignores `--data-path`.

> **Note:** `main.py` rescales the learning rate by `batch_size / 512`. The thesis reports an effective starting learning rate of 1e-6. Check `--lr` before you try to reproduce the results.

### Repository structure

```
code/
├── main.py        # training & evaluation entry point
├── hmhsa_v2.py    # 3D HAT-Net for 30×30×30 input (used in thesis)
├── hmhsa_v1.py    # 3D HAT-Net for 31×65×75 input
├── dataset.py     # SEADataset loader
├── engine.py      # train / evaluate loops
├── samplers.py
├── mean_std_pixel.py   # per-channel mean / std for normalisation
├── plot_tensor.py
└── utils.py
results/           # figures and outputs
docs/              # thesis PDF
```

---

## Training setup

| Hyperparameter | Value |
|---|---|
| Epochs | 2000 |
| Optimizer | AdamW |
| Learning rate | 1e-6 |
| Batch size | 5 |
| Dropout | 0.1 |
| Loss | Mean Squared Error |
| Hardware | 1 × NVIDIA Quadro GV100, 512 GB RAM |
| Training time | ~25 hours per variable |

---

## Results

MSE after 2000 epochs:

| Variable | Train MSE | Test MSE |
|---|---|---|
| Chlorophyll-a (CHLA) | 0.0120 | 0.0407 |
| Net Primary Production (NPP) | 0.0358 | 0.0468 |
| **Phosphate (N1P)** | **0.0022** | **0.0026** |
| Nitrate (N3N) | 0.0026 | 0.0035 |
| Medium Particulate Carbon (R6C) | 0.0186 | 0.0451 |

**Key findings**
- **Phosphate and nitrate** are simulated accurately at all depths.
- **Chlorophyll-a, NPP and particulate carbon** are strong near the surface. Relative error increases at depth because the true values approach zero.
- Errors don't increase along land–sea borders.
- For CHLA, NPP and R6C, train and test loss diverge late in training. **Early stopping** would reduce overfitting and compute time.

Full colour maps, error maps and loss curves are in the [thesis](docs/) and the `results/` folder.

---

## Limitations and future work

- Trained on one year (2015) and one sub-region because of GPU memory limits.
- **Next steps:** cover the full western Mediterranean, either by tiling smaller regions or with the 31×65×75 model. Add early stopping, and train one multi-output model instead of one model per variable.

---

## Citation

```bibtex
@mastersthesis{rodrigues2023marine,
  author = {Ferreira Rodrigues, In{\^e}s},
  title  = {Dynamic Modeling of 3-Dimensional Marine Fields: Unleashing the Power of Convolutional Transformers for Advanced Environmental Analysis},
  school = {NOVA Information Management School, Universidade Nova de Lisboa},
  year   = {2023}
}
```

## Acknowledgements

- Supervised by **Mauro Castelli**, co-supervised by **Gloria Pietropolli** and **Luca Manzoni**.
- Architecture based on **HAT-Net**: Liu, Y. et al. (2022). *Vision Transformers with Hierarchical Attention.*
- Training script structure adapted from [timm](https://github.com/huggingface/pytorch-image-models) / DeiT.
- Data: MedBFM, OGS, via the Copernicus Marine Service.

## License

<!-- TODO: add a LICENSE file (e.g. MIT) and check compatibility with HAT-Net/timm licences -->

