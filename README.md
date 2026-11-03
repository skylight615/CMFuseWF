# CMFuseWF
The official repository of "Learning from Imperfect Multi-source Estimates: Day-Ahead Regional Wind Power Forecasting in Evolving Systems".

### Directory Structure
- `configs/`: Hyperparameter settings for the models
- `layers/`: Custom neural network layers (e.g., `CNNDecoder`, `ViTEncoder`, `MOE`, `HistoryAttention`).
- `models/`: Complete model architectures, including the core `CMFuseWF`, its event-aware variant `CMFuseWF-EAE` (class `CMFuseWF_EAE`), `EfficientSCI`, and baselines like `STFormer`.

## Data Availability Statement
Due to commercial copyright restrictions on Numerical Weather Prediction (NWP) data and regional power system operational datasets (including wind farm installed capacity, historical power generation records, etc.), we are unable to release the raw datasets used in this study via this repository.

## Repository Status
The model code is currently being organized. We promise to complete and polish this code repository after the paper is officially published.

