# Sinogram Alignment Based on Self-Attention Model

## 簡介 (Introduction)
本專案旨在解決電腦斷層掃描 (CT) 中常見的旋轉中心偏移問題。我們提出了一個基於 **Self-Attention** 架構的深度學習模型來執行 **sinogram alignment**。

核心訓練概念是透過混合 **simulated** (模擬) 與 **real** (真實) 的 sinogram 數據，並在資料前處理階段人為施加隨機的 **shift** (位移)。模型透過學習這些被施加的 shift，預測出每個 projection 應有的偏移量，進而將 sinogram 校正對齊 (align)。為了提升模型對真實數據的泛化能力，我們也在模擬數據中加入了 detector unevenness (感測器不均勻性) 與 Poisson noise。

## 環境安裝 (Installation)
建議使用 `conda` 建立虛擬環境，並安裝所需的套件：

```bash
# 安裝依賴套件 (請依據您的 CUDA 版本安裝對應的 PyTorch)
pip install torch torchvision torchaudio
pip install numpy opencv-python pyyaml matplotlib tqdm pillow
```

## 專案架構 (Project Structure)
- `main.py`: 模型的訓練腳本 (Training script)。
- `inference.py`: 模型的推論腳本 (Inference script)，支援迭代式 (iterative) 的 shift 預測與修正。
- `model.py`: 定義基於 Self-Attention 與 Relative Positional Encoding (RPE) 的 Transformer 模型架構。
- `preprocess.py`: 負責 Dataset 的建構與 Data Augmentation，包含隨機生成 shift curve、加入 detector unevenness 以及隨機 mask 部分 projections。
- `configs/`: 存放 YAML 格式的設定檔，用於控制模型參數與訓練超參數 (例如 `alignment_self_att_v3.yml`)。

## 模型與訓練細節 (Model & Training Details)
- **Model Architecture**: 採用 Transformer Encoder 架構，並引入 **Relative Positional Encoding (RPE)** 來更好地捕捉不同 projection angle 之間的相對關係。
- **Loss Function**: 使用 `HuberLoss` 來計算預測 shift 與 ground truth shift 之間的誤差 (實測效果優於 MSE)。
- **Optimizer & Scheduler**: 使用 `AdamW` 優化器，並搭配 Cosine Annealing Learning Rate Scheduler (含 Warmup 機制) 來穩定訓練過程。
- **Data Augmentation**: 
  - 隨機生成平滑的 shift curve 並套用至 sinogram。
  - 針對 simulated data 加入 detector unevenness 與 Poisson noise。
  - 隨機 mask 掉尾端的部分 projections，模擬不完整的掃描角度 (例如少於 181 度)。

## 使用方式 (Usage)

### 訓練 (Training)
您可以透過修改 `configs/alignment_self_att_v3.yml` 來調整超參數 (如 `batch_size`, `lr`, `max_shift` 等)，然後執行以下指令開始訓練：

```bash
python main.py --configs configs/alignment_self_att_v3.yml
```

### 推論 (Inference)
在 `inference.py` 中提供了 `inference_alignment` 函數，可以讀取訓練好的 checkpoint 並對未知的 sinogram 進行 alignment。推論過程支援設定 `n_iter` 進行多次迭代修正，以達到更精確的 alignment 效果。

```python
from inference import inference_alignment

# 執行推論並預測 shift
inference_alignment(
    model_path='checkpoints/alignment_ep500.pt', 
    data_path='temp/sino_0294.tif',
    max_shift=50, 
    n_iter=5
)
```