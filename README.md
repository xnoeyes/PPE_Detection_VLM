#  VLM 기반의 작업현장 모니터링 모델 개발

<br>

```
이 리포지토리는 개인보호장비(Personal Protective Equipment, PPE) 감지 연구를 위한 WorkSpace 입니다
```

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
> Bounding boxes were initially generated **using a [formula-based method](https://github.com/ruoxinx/PPE-Detection-Pose?tab=readme-ov-file#CPPE-Dataset)** on the CPPE dataset for baseline evaluation.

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
| **TP (count)** | **3333** |
| **FP (count)** | **162** |
| **FN (count)** | **133** |
| **Precision** | **0.954** |
| **Recall** | **0.962** |
| **Average OKS** | **0.9572** |
| **Match Rate** | **92.61%** |
| **Miss Rate** | **2.89%** |
| **Miss (Low OKS)** | **0.81%** |
| **False Positive Rate** | **3.70%** |

---

### Custom Evaluation (Bounding Box Cropping Method Comparison – Vest Class Only)

This experiment evaluates **keypoint-based bounding box cropping strategies** for the **vest class** on the **CPPE dataset**, comparing **Rotated, Axis, PCA, and Axis-Improved** modes derived from OpenPose keypoints.
> This experiment follows the [formula-based bounding box study](https://github.com/ruoxinx/PPE-Detection-Pose?tab=readme-ov-file#CPPE-Dataset), extending it to keypoint-derived boxes.

**IoU Summary (Vest Class Only)**  
| Mode | Mean IoU | Notes |
|:------|:---------:|:------|
| **Rotated** | 0.570 | Rotation-based bounding box |
| **Axis** | 0.603 | Axis-aligned box (no rotation) |
| **PCA** | 0.561 | Principal Component–based orientation |
| **Axis (Improved)** | **0.708** | After bbox post-processing (aspect-ratio correction & height clamp) |



