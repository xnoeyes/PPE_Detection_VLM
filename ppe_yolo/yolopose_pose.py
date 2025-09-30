import os
import json
import cv2
import numpy as np
import csv
from ultralytics import YOLO
from scipy.optimize import linear_sum_assignment

# OpenPose → YOLO keypoint index mapping
openpose_to_yolo = {
    0: 0,   # Nose
    2: 6,   # RShoulder
    3: 8,   # RElbow
    4: 10,  # RWrist
    5: 5,   # LShoulder
    6: 7,   # LElbow
    7: 9,   # LWrist
    8: 12,  # RHip
    9: 14,  # RKnee
    10: 16, # RAnkle
    11: 11, # LHip
    12: 13, # LKnee
    13: 15, # LAnkle
    14: 2,  # REye
    15: 1,  # LEye
    16: 4,  # REar
    17: 3   # LEar
}

# OKS calculation
def compute_oks(gt_kpts, pred_kpts, scale, sigmas=None):
    if sigmas is None:
        sigmas = np.array([
            0.26, 0.25, 0.25, 0.35, 0.35,
            0.79, 0.79, 0.72, 0.72,
            0.62, 0.62, 1.07, 1.07,
            0.87, 0.87, 0.89, 0.89
        ]) / 10.0  # COCO σ
    vars = (sigmas * 2) ** 2

    dx = pred_kpts[:, 0] - gt_kpts[:, 0]
    dy = pred_kpts[:, 1] - gt_kpts[:, 1]
    e = (dx ** 2 + dy ** 2) / vars / (scale + np.spacing(1)) / 2

    v = gt_kpts[:, 2] > 0
    oks = np.sum(np.exp(-e[v])) / np.sum(v) if np.sum(v) > 0 else 0.0
    return oks

# keypoint visualization
def draw_keypoints(img, kpts, color=(0, 0, 0)):
    for x, y, conf in kpts:
        if conf > 0.3:
            cv2.circle(img, (int(x), int(y)), 3, color, -1)
    return img


if __name__ == "__main__":
    img_dir = "vocdatasets/JPEGImages"
    json_dir = "posedatasets/json"
    pose_dir = "posedatasets/pose"
    save_dir = "results_pose_compare"
    os.makedirs(save_dir, exist_ok=True)

    model = YOLO("yolov8s-pose.pt")

    thr = 0.5  # OKS threshold for TP
    total_TP, total_FP, total_FN = 0, 0, 0

    csv_path = os.path.join(save_dir, "oks_results.csv")
    with open(csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "gt_id", "pred_id", "OKS", "status"])

        for img_file in os.listdir(img_dir):
            if not img_file.endswith(".jpg"):
                continue

            base_name = os.path.splitext(img_file)[0]
            json_path = os.path.join(json_dir, f"{base_name}_keypoints.json")
            pose_img_path = os.path.join(pose_dir, f"{base_name}_rendered.png")

            if not os.path.exists(json_path) or not os.path.exists(pose_img_path):
                print(f"[SKIP] {base_name} → GT나 Pose 이미지 없음")
                continue

            # Load GT
            with open(json_path, "r") as f_json:
                data = json.load(f_json)
            people = data.get("people", [])
            if len(people) == 0:
                continue

            gt_list = []
            for p in people:
                gt_kpts_all = np.array(p["pose_keypoints_2d"]).reshape(-1, 3)
                mapped_gt = [gt_kpts_all[op_idx] for op_idx in openpose_to_yolo.keys()]
                gt_list.append(np.array(mapped_gt))

            # YOLO Pred
            img_path = os.path.join(img_dir, img_file)
            results = model(img_path)
            if results[0].keypoints is None:
                continue

            pred_list = []
            for kp_xy, kp_conf in zip(results[0].keypoints.xy, results[0].keypoints.conf):
                pred_kpts_all = np.concatenate([kp_xy.cpu().numpy(), kp_conf.cpu().numpy()[:, None]], axis=1)
                mapped_pred = [pred_kpts_all[yolo_idx] for yolo_idx in openpose_to_yolo.values()]
                pred_list.append(np.array(mapped_pred))

            img_pose = cv2.imread(pose_img_path)

            # cost matrix (-OKS)
            cost_matrix = np.zeros((len(gt_list), len(pred_list)))
            for i, gt in enumerate(gt_list):
                x_min, y_min = np.min(gt[:, :2], axis=0)
                x_max, y_max = np.max(gt[:, :2], axis=0)
                scale = (x_max - x_min) * (y_max - y_min)
                for j, pred in enumerate(pred_list):
                    oks = compute_oks(gt, pred, scale)
                    cost_matrix[i, j] = -oks

            matched_gt, matched_pred = set(), set()
            TP, FP, FN = 0, 0, 0

            if len(gt_list) > 0 and len(pred_list) > 0:
                row_idx, col_idx = linear_sum_assignment(cost_matrix)
                for r, c in zip(row_idx, col_idx):
                    oks = -cost_matrix[r, c]
                    if oks >= thr:
                        writer.writerow([base_name, r, c, round(oks, 4), "MATCH"])
                        TP += 1
                    else:
                        writer.writerow([base_name, r, c, round(oks, 4), "MISS_LOW_OKS"])
                        FP += 1
                        FN += 1
                    matched_gt.add(r)
                    matched_pred.add(c)

            # Unmatched GT → FN
            for i in range(len(gt_list)):
                if i not in matched_gt:
                    writer.writerow([base_name, i, None, 0.0, "MISS"])
                    FN += 1

            # Unmatched Pred → FP
            for j in range(len(pred_list)):
                if j not in matched_pred:
                    writer.writerow([base_name, None, j, None, "FP"])
                    FP += 1

            for pid, pred in enumerate(pred_list):
                img_pose = draw_keypoints(img_pose, pred, color=(0, 0, 0))

            save_path = os.path.join(save_dir, f"{base_name}.jpg")
            cv2.imwrite(save_path, img_pose)

            total_TP += TP
            total_FP += FP
            total_FN += FN

            prec = TP / (TP + FP) if (TP + FP) > 0 else 0
            rec = TP / (TP + FN) if (TP + FN) > 0 else 0
            print(f"[{base_name}] TP={TP}, FP={FP}, FN={FN}, Precision={prec:.3f}, Recall={rec:.3f}")

    overall_prec = total_TP / (total_TP + total_FP) if (total_TP + total_FP) > 0 else 0
    overall_rec = total_TP / (total_TP + total_FN) if (total_TP + total_FN) > 0 else 0
    print("\n===== Overall Results =====")
    print(f"TP={total_TP}, FP={total_FP}, FN={total_FN}")
    print(f"Precision={overall_prec:.3f}, Recall={overall_rec:.3f}")
