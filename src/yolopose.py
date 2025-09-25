import os
import json
import csv
import numpy as np
from collections import defaultdict
from ultralytics import YOLO
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

def main():
    val_img_dir = r"C:\Users\sen\Desktop\yolopose\val2017"
    ann_file = r"C:\Users\sen\Desktop\yolopose\annotations\person_keypoints_val2017.json"

    model = YOLO("yolov8n-pose.pt")

    # YOLO 추론 실행
    results = model.predict(
        source=val_img_dir,
        imgsz=640,
        batch=8,
        device=0,
        workers=0,
        save=False
    )

    # 결과를 COCO 포맷으로 변환
    coco_results = []
    for r in results:
        img_id = int(os.path.splitext(os.path.basename(r.path))[0])
        if r.keypoints is None:
            continue
        kpts = r.keypoints.xy.cpu().numpy()
        confs = r.keypoints.conf.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()

        for pid in range(len(r.boxes)):
            keypoints = []
            for kid in range(17):
                x, y = kpts[pid, kid]
                v = 2 if confs[pid, kid] > 0.5 else 1
                keypoints += [float(x), float(y), v]

            coco_results.append({
                "image_id": img_id,
                "category_id": 1,
                "keypoints": keypoints,
                "score": float(scores[pid])
            })

    save_dir = "runs/pose/coco_eval"
    os.makedirs(save_dir, exist_ok=True)
    pred_json = os.path.join(save_dir, "predictions.json")
    with open(pred_json, "w") as f:
        json.dump(coco_results, f)

    print(f"[INFO] predictions.json saved to {pred_json}")

    # COCOeval (AP/AR)
    cocoGt = COCO(ann_file)
    cocoDt = cocoGt.loadRes(pred_json)
    cocoEval = COCOeval(cocoGt, cocoDt, "keypoints")
    cocoEval.evaluate()
    cocoEval.accumulate()
    cocoEval.summarize()

    aps = cocoEval.stats
    print("\n===== COCO Keypoint Evaluation Metrics =====")
    print(f"AP (0.5:0.95): {aps[0]:.6f}")
    print(f"AP50:          {aps[1]:.6f}")
    print(f"AP75:          {aps[2]:.6f}")
    print(f"AP Medium:     {aps[3]:.6f}")
    print(f"AP Large:      {aps[4]:.6f}")
    print(f"AR (0.5:0.95): {aps[5]:.6f}")
    print(f"AR50:          {aps[6]:.6f}")
    print(f"AR75:          {aps[7]:.6f}")
    print(f"AR Medium:     {aps[8]:.6f}")
    print(f"AR Large:      {aps[9]:.6f}")

    # Per-Keypoint PCK 통계
    keypoint_names = [
        "nose","left_eye","right_eye","left_ear","right_ear",
        "left_shoulder","right_shoulder","left_elbow","right_elbow",
        "left_wrist","right_wrist","left_hip","right_hip",
        "left_knee","right_knee","left_ankle","right_ankle"
    ]

    # GT 로드
    coco = COCO(ann_file)
    imgIds = coco.getImgIds()

    kp_stats = {k: {"labeled": 0, "matched": 0, "errors": []} for k in keypoint_names}
    alpha = 0.1  # PCK@0.1 기준

    for ann_id in coco.getAnnIds(imgIds=imgIds, catIds=[1], iscrowd=None):
        ann = coco.loadAnns([ann_id])[0]
        img_id = ann["image_id"]
        file_name = coco.loadImgs([img_id])[0]["file_name"]
        gt_kpts = np.array(ann["keypoints"]).reshape(-1, 3)

        # 예측에서 해당 이미지 찾기
        preds = [p for p in coco_results if p["image_id"] == img_id]
        if len(preds) == 0:
            continue

        # 최고 score 예측만 사용 
        pred = max(preds, key=lambda x: x["score"])
        pred_kpts = np.array(pred["keypoints"]).reshape(-1, 3)

        # 사람 scale (GT bbox area의 sqrt 대체)
        area = ann["area"]
        scale = np.sqrt(area)

        for kid, name in enumerate(keypoint_names):
            if gt_kpts[kid, 2] > 0:  
                kp_stats[name]["labeled"] += 1
                px_dist = np.linalg.norm(gt_kpts[kid, :2] - pred_kpts[kid, :2])
                kp_stats[name]["errors"].append(px_dist)
                if px_dist <= alpha * scale:
                    kp_stats[name]["matched"] += 1

    # CSV 저장
    kp_csv = os.path.join(save_dir, "per_keypoint_stats.csv")
    with open(kp_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["keypoint", "labeled_count", "valid_pred_count", "coverage", "PCK@0.10", "mean_err_px", "median_err_px"])
        for name, stats in kp_stats.items():
            labeled = stats["labeled"]
            matched = stats["matched"]
            valid = len(stats["errors"])
            coverage = valid / labeled if labeled > 0 else 0
            pck = matched / labeled if labeled > 0 else 0
            mean_err = np.mean(stats["errors"]) if stats["errors"] else 0
            median_err = np.median(stats["errors"]) if stats["errors"] else 0
            writer.writerow([name, labeled, valid, coverage, pck, mean_err, median_err])

    print(f"[INFO] Per-keypoint stats CSV saved to {kp_csv}")

if __name__ == "__main__":
    main()
