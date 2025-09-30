import os
import json
import cv2
import numpy as np
import csv
from ultralytics import YOLO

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

# OKS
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

    csv_path = os.path.join(save_dir, "oks_results.csv")
    with open(csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "OKS"]) 

        for img_file in os.listdir(img_dir):
            if not img_file.endswith(".jpg"):
                continue

            base_name = os.path.splitext(img_file)[0]
            json_path = os.path.join(json_dir, f"{base_name}_keypoints.json")
            pose_img_path = os.path.join(pose_dir, f"{base_name}_rendered.png")

            if not os.path.exists(json_path) or not os.path.exists(pose_img_path):
                print(f"[SKIP] {base_name} → GT나 Pose 이미지 없음")
                continue

            # GT keypoints load
            with open(json_path, "r") as f_json:
                data = json.load(f_json)
            people = data.get("people", [])
            if len(people) == 0:
                continue
            gt_kpts_all = np.array(people[0]["pose_keypoints_2d"]).reshape(-1, 3)

            # YOLOv8 Pose inference
            img_path = os.path.join(img_dir, img_file)
            results = model(img_path)
            if results[0].keypoints is None:
                continue
            pred_xy = results[0].keypoints.xy[0].cpu().numpy()
            pred_conf = results[0].keypoints.conf[0].cpu().numpy()
            pred_kpts_all = np.concatenate([pred_xy, pred_conf[:, None]], axis=1)

            mapped_gt, mapped_pred = [], []
            for op_idx, yolo_idx in openpose_to_yolo.items():
                mapped_gt.append(gt_kpts_all[op_idx])
                mapped_pred.append(pred_kpts_all[yolo_idx])
            mapped_gt = np.array(mapped_gt)
            mapped_pred = np.array(mapped_pred)

            # scale
            x_min, y_min = np.min(mapped_gt[:, :2], axis=0)
            x_max, y_max = np.max(mapped_gt[:, :2], axis=0)
            scale = (x_max - x_min) * (y_max - y_min)

            # OKS 
            oks_score = compute_oks(mapped_gt, mapped_pred, scale)

            img_pose = cv2.imread(pose_img_path)
            img_pose = draw_keypoints(img_pose, mapped_pred, color=(0, 0, 0))  # YOLO 검정색
            save_path = os.path.join(save_dir, f"{base_name}.jpg")
            cv2.imwrite(save_path, img_pose)

            writer.writerow([base_name, round(oks_score, 4)])
            print(f"[{base_name}] OKS={oks_score:.3f} → saved {save_path}")


