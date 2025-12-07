#  VLM 기반의 작업현장 모니터링 모델 개발

<br>

```
본 리포지토리는 개인보호장비(Personal Protective Equipment, PPE) 감지 연구를 위한 워크스페이스입니다. 이 중에서도 (A) 모듈을 중심으로 구성되어 있습니다.
```
<img src="images/architecture2.png" width="1000">

# Source


## Dataset

<br>

|Dataset|Reference|Count|Year|Source|noise|
|:---:|:---:|:---:|:---:|:---:|:---:|
|~~Safety Detection~~|[Vision language model for interpretable and fine-grained detection of safety compliance in diverse workplaces](https://www.sciencedirect.com/science/article/pii/S0957417424026368#b55)|2,634|2023|[Roboflow](https://universe.roboflow.com/roboflow-ngkro/safety-detection-ge25h)||
|~~CPPE-5~~|[CPPE-5: Medical Personal Protective Equipment Dataset](https://link.springer.com/article/10.1007/s42979-023-01748-7)|None|2021|[Github](https://github.com/Rishit-dagli/CPPE-Dataset)||
|PPE|[Vision language model for interpretable and fine-grained detection of safety compliance in diverse workplaces](https://www.sciencedirect.com/science/article/pii/S0957417424026368#b55)|24,924|2022|[Roboflow](https://universe.roboflow.com/personal-protective-equipment/ppes-kaxsi)|[noise](https://blog.roboflow.com/handling-unbalanced-classes/)|
|SH17|[SH17: A Dataset for Human Safety and Personal Protective Equipment Detection in Manufacturing Industry](https://arxiv.org/abs/2407.04590)|8,099|2024|[Github](https://github.com/ahmadmughees/sh17dataset)||
|PPE-Detection-Pose|[Pose-guided anchoring for detecting proper use of personal protective equipment](https://www.sciencedirect.com/science/article/pii/S092658052100279X)|932|2021|[Github](https://github.com/ruoxinx/PPE-Detection-Pose?tab=readme-ov-file#CPPE-Dataset)||

<br>

# Experiment

## 1. Pose Estimation Model 

### Baseline Evaluation (COCO 2017 Keypoint)

This experiment measures the **general keypoint detection performance** of YOLOv8-Pose on the COCO 2017 Keypoint (val2017) dataset.

**Dataset structure**
```
datasets/
│
├─ val2017/ 
│ ├─ 000000000139.jpg
│ ├─ 000000000285.jpg
│ └─ ...
│
└─ annotations/
└─ person_keypoints_val2017.json 
```

**Evaluation results**
| Metric  | Value   |
|---------|---------|
| AP      | 0.4850  |
| AP(L)   | 0.6205  |
| AP(M)   | 0.3828  |
| AP50    | 0.7559  |
| AP75    | 0.5257  |
| AR      | 0.5458  |
| AR(L)   | 0.6878  |
| AR(M)   | 0.4436  |
| AR50    | 0.7916  |
| AR75    | 0.5908  |

**Notes**
- `AP` = Average Precision (0.5:0.95 IoU)  
- `AR` = Average Recall (0.5:0.95 IoU)  
- `(M)` and `(L)` indicate medium and large objects respectively
  
---

### Custom Evaluation (CPPE Dataset with Derived Bounding Boxes)

This experiment evaluates YOLOv8-Pose **in a PPE detection scenario** using the **Construction Personal Protective Equipment (CPPE) Dataset**.  
> Bounding boxes were initially generated using a [formula-based method](https://github.com/ruoxinx/PPE-Detection-Pose?tab=readme-ov-file#CPPE-Dataset) on the CPPE dataset for baseline evaluation.

**Dataset structure**
```
datasets/
│
├─ Annotations/      
│   ├─ 000001.xml
│   ├─ 000002.xml
│   └─ ...
│
├─ JPEGImages/      
│   ├─ 000001.jpg
│   ├─ 000002.jpg
│   └─ ...
```

**Evaluation results**
| Metric            | Score |
|-------------------|-------|
| Overall Mean IoU | 0.455 |
| Hardhat Mean IoU | 0.475 |
| Vest Mean IoU    | 0.462 |

**Notes**
- `IoU (Intersection over Union)` measures the overlap between predicted bounding boxes and ground-truth boxes

---

### Custom Evaluation (CPPE Dataset with OKS-based Pose Matching) 

This experiment evaluates YOLOv8-Pose in a PPE detection scenario using the CPPE dataset and OpenPose ground-truth keypoints.

```
datasets/
│
├─ json/      
│   ├─ 000001_kepoints.json
│   ├─ 000002_kepoints.json
│   └─ ...
│
├─ pose/      
│   ├─ 000001_rendered.png
│   ├─ 000001_rendered.png
│   └─ ...
```

## **Evaluation Results**

| Metric | Value |
|:---------------------------|:-------:|
| TP (count) | 3333 |
| FP (count) | 162 |
| FN (count) | 133|
| Precision | 0.954 |
| Recall | 0.962 |
| Average OKS | 0.9572 |
| Match Rate | 92.61% |
| Miss Rate | 2.89% |
| Miss (Low OKS) | 0.81% |
| False Positive Rate | 3.70% |

---

### Custom Evaluation (Bounding Box Cropping Method Comparison – Vest Class Only)

This experiment evaluates **keypoint-based bounding box cropping strategies** for the **vest class** on the **CPPE dataset**, comparing **Rotated, Axis, PCA, and Axis-Improved** modes derived from OpenPose keypoints.
> This experiment follows the [formula-based bounding box study](https://github.com/ruoxinx/PPE-Detection-Pose?tab=readme-ov-file#CPPE-Dataset), extending it to keypoint-derived boxes.

**IoU Summary (Vest Class Only)**  
| Mode | Mean IoU | Notes |
|:------|:---------:|:------|
| Rotated | 0.570 | Rotation-based bounding box |
| Axis | 0.603 | Axis-aligned box (no rotation) |
| PCA | 0.561 | Principal Component–based orientation |
| Axis (Improved) | 0.708 | After bbox post-processing (aspect-ratio correction & height clamp) |

---

# One-Stage Multi-Task Fine-Tuning
This project fine-tunes a one-stage multi-task model based on YOLOv8-Pose to perform PPE detection (8 classes) and 17-keypoint human pose estimation simultaneously. 

### 1. Dataset Structure
```
datasets/
 ├─ train/
 │   ├─ images/
 │   └─ labels/
 └─ val/
     ├─ images/
     └─ labels/
```

- Train/Val split: 70% / 30%
- Label format: class cx cy w h + (17 × keypoints x, y, v)

### 2. Class Remapping

Original PPE class indices were inconsistent; therefore, all detection classes were remapped to a unified 0–7 range.

Final detection classes: 8
Keypoints: 17 COCO-format keypoints (unchanged)

---
## Results
### 1. Inference Performance

Average inference time: 59.91 ms per image
(approximately 0.06 seconds per frame)
FPS: 16.69
(processes about 16–17 frames per second, close to real-time CCTV performance)

### 2. Training and Validation Loss Trends

| Metric            | Epoch 1 | Epoch 100 |
|-------------------|---------|-----------|
| Train Box Loss    | 1.03    | 0.46      |
| Train Pose Loss   | 3.18    | 2.24      |
| Train Cls Loss    | 1.42    | 0.29      |
| Train DFL Loss    | 1.32    | 0.89      |
| Train Obj Loss    | 0.35    | 0.18      |
| Val Box Loss      | 1.23    | 0.90      |
| Val Pose Loss     | 3.80    | 2.24      |
| Val Cls Loss      | 1.48    | 0.29      |

- Box, Cls, and Obj losses show stable improvement.
- Pose loss decreases but with a smaller improvement margin.

### 3. Detection (Bounding Box) Performance

| Metric        | Epoch 1 | Epoch 100 |
|---------------|---------|-----------|
| Precision(B)  | 0.48    | 0.71–0.80 |
| Recall(B)     | 0.33    | 0.55–0.57 |
| mAP50(B)      | 0.31    | 0.60–0.61 |
| mAP50-95(B)   | 0.17    | 0.38–0.39 |

- Detection performance shows clear improvements across all metrics.

### 4. Keypoint Performance

| Metric        | Epoch 1 | Epoch 100 |
|---------------|---------|-----------|
| Precision(P)  | 0.336   | 0.094     |
| Recall(P)     | 0.067   | 0.077     |
| mAP50(P)      | 0.065   | 0.074     |
| mAP50-95(P)   | 0.028   | 0.053     |


- Overall keypoint performance remains low.
- Minor improvements observed, but performance is limited due to dataset characteristics (PPE-focused distribution and limited keypoint annotations).

---
# Qualitative Results

<p float="left"> <img src="images/1_base.png" width="45%" /> <img src="images/1_result.png" width="45%" /> </p>
<p float="left"> <img src="images/2_base.png" width="45%" /> <img src="images/2_result.png" width="45%" /> </p>

---
# Future Work

- Improve the performance of the One-Stage model through architectural refinement and targeted optimization strategies.
- Integrate modules (B) and (C) within the One-Stage framework to evaluate the overall system performance in a unified pipeline.

---
# Achievements & Awards
- **2025 개척학기제 최우수상** 🏆 
