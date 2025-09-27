import os, glob
import xml.etree.ElementTree as ET
from ultralytics import YOLO
import numpy as np
import cv2

from src.head import get_head_box
from src.upbody import get_upbody_box
from src.iou import iou_rotate


# VOC GT load
def parse_voc_xml(xml_path, classes=["hardhat","vest"]):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    boxes = []
    for obj in root.findall("object"):
        cls = obj.find("name").text.lower()
        if cls not in classes:
            continue
        bndbox = obj.find("bndbox")
        xmin = int(bndbox.find("xmin").text)
        ymin = int(bndbox.find("ymin").text)
        xmax = int(bndbox.find("xmax").text)
        ymax = int(bndbox.find("ymax").text)

        # [xmin,ymin,xmax,ymax] → (cx,cy,w,h,theta=0)
        cx = (xmin + xmax) / 2
        cy = (ymin + ymax) / 2
        w = xmax - xmin
        h = ymax - ymin
        theta = 0.0

        boxes.append({"cls":cls, "bbox":[cx, cy, w, h, theta]})
    return boxes


# Draw rotated rect (for GT and pred)
def draw_rotated_box(img, box, color, label=None):
    cx, cy, w, h, theta = box
    rect = ((cx, cy), (w, h), theta)
    pts = cv2.boxPoints(rect).astype(int)
    cv2.drawContours(img, [pts], 0, color, 2)
    if label:
        cv2.putText(img, label, (int(cx), int(cy)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


# Eval + visualization
def evaluate_dataset(ann_dir, img_dir, model, vis_dir="vis_results"):
    os.makedirs(vis_dir, exist_ok=True)
    all_ious = {"hardhat": [], "vest": []}

    for xml_file in glob.glob(f"{ann_dir}/*.xml"):
        gt_boxes = parse_voc_xml(xml_file)
        if not gt_boxes:
            continue

        img_file = os.path.join(img_dir, os.path.basename(xml_file).replace(".xml",".jpg"))
        results = model(img_file)

        img = cv2.imread(img_file)

        pred_boxes = []
        for r in results:
            if r.keypoints is None:
                continue
            kpts = r.keypoints.xy.cpu().numpy()
            confs = r.keypoints.conf.cpu().numpy()

            for pid in range(len(kpts)):
                kpts_full = np.concatenate([kpts[pid], confs[pid][:,None]], axis=1)

                head_box = get_head_box(kpts_full)
                if head_box is not None:
                    pred_boxes.append({"cls":"hardhat","bbox":head_box})

                upbody_box = get_upbody_box(kpts_full)
                if upbody_box is not None:
                    pred_boxes.append({"cls":"vest","bbox":upbody_box})

        # Draw GT (red) and Pred (blue)
        for gt in gt_boxes:
            draw_rotated_box(img, gt["bbox"], (0,0,255), f"GT {gt['cls']}")
        for pb in pred_boxes:
            draw_rotated_box(img, pb["bbox"], (255,0,0), f"Pred {pb['cls']}")

        # Save visualization
        out_path = os.path.join(vis_dir, os.path.basename(img_file))
        cv2.imwrite(out_path, img)

        # IoU calculation
        for pb in pred_boxes:
            for gt in gt_boxes:
                if gt["cls"] != pb["cls"]:
                    continue
                iou = iou_rotate(pb["bbox"], gt["bbox"])
                all_ious[pb["cls"]].append(iou)

    # Print IoU results
    for cls in all_ious:
        if all_ious[cls]:
            mean_iou = np.mean(all_ious[cls])
            print(f"{cls} Mean IoU = {mean_iou:.3f}")
        else:
            print(f"{cls} No valid IoU matches found.")

    merged = all_ious["hardhat"] + all_ious["vest"]
    if merged:
        print(f"Overall Mean IoU = {np.mean(merged):.3f}")
    else:
        print("No valid IoU matches found.")


if __name__ == "__main__":
    ann_dir = "vocdatasets/Annotations"
    img_dir = "vocdatasets/JPEGImages"
    model = YOLO("yolov8s-pose.pt")
    evaluate_dataset(ann_dir, img_dir, model)
