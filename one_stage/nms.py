# nms.py
import torch
import math

def bbox_iou(box1, box2):
    """
    box: [x1, y1, x2, y2]
    IoU for single pair.
    """
    b1_x1, b1_y1, b1_x2, b1_y2 = box1
    b2_x1, b2_y1, b2_x2, b2_y2 = box2

    inter_x1 = max(b1_x1, b2_x1)
    inter_y1 = max(b1_y1, b2_y1)
    inter_x2 = min(b1_x2, b2_x2)
    inter_y2 = min(b1_y2, b2_y2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area1 = max(0.0, b1_x2 - b1_x1) * max(0.0, b1_y2 - b1_y1)
    area2 = max(0.0, b2_x2 - b2_x1) * max(0.0, b2_y2 - b2_y1)

    union = area1 + area2 - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def keypoint_similarity(kp1, kp2, sigma=0.1):
    # kp1, kp2 shape: (K, 3)
    valid = (kp1[:, 2] > 0) & (kp2[:, 2] > 0)
    if valid.sum() == 0:
        return 0.0

    d = ((kp1[:, :2] - kp2[:, :2]) ** 2).sum(dim=1).sqrt()   # distance
    d = d[valid]

    # OKS formula: exp( -d^2 / (2*s^2) )
    s = sigma
    oks = torch.exp(-(d ** 2) / (2 * (s**2)))

    return oks.mean().item()


def pose_nms(preds, iou_thres=0.45, pose_thres=0.2):
    """
    preds: Tensor (N, 6 + nkpt*3)
           [x1,y1,x2,y2,score,cls, kpts_flat...]
    return: kept predictions
    """
    if preds.numel() == 0:
        return preds

    # sort by conf
    preds = preds[preds[:, 4].argsort(descending=True)]

    keep = []
    while preds.size(0):
        best = preds[0]
        keep.append(best.unsqueeze(0))

        if preds.size(0) == 1:
            break

        rest = preds[1:]

        # IoU
        ious = torch.tensor([
            bbox_iou(best[:4], b[:4]) for b in rest
        ])

        # Keypoint similarity
        nkpt = (preds.size(1) - 6) // 3
        best_kp = best[6:].view(nkpt, 3)
        rest_kp = rest[:, 6:].view(-1, nkpt, 3)

        pose_sims = torch.tensor([
            keypoint_similarity(best_kp, r_kp) for r_kp in rest_kp
        ])

        # Suppress if (IoU high AND pose similarity high)
        mask = ~((ious > iou_thres) & (pose_sims > pose_thres))

        preds = rest[mask]

    return torch.cat(keep, dim=0)
