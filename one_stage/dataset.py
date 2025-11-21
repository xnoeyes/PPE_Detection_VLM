import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np


class YoloPoseDataset(Dataset):
    """
    YOLO-Pose style dataset:
    cls cx cy w h kpt1_x kpt1_y v1 ...
    missing keypoint → (x,y) = -1, v = 0
    """

    def __init__(self, img_dir, lbl_dir, img_size=640, nkpt=3):
        self.img_dir = img_dir
        self.lbl_dir = lbl_dir
        self.img_files = sorted([
            f for f in os.listdir(img_dir)
            if f.lower().endswith((".jpg", ".png"))
        ])
        self.img_size = img_size
        self.nkpt = nkpt

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        name = self.img_files[idx]
        img_path = os.path.join(self.img_dir, name)
        lbl_path = os.path.join(self.lbl_dir,
                                name.rsplit(".", 1)[0] + ".txt")

        # image load
        img = Image.open(img_path).convert("RGB")
        img = img.resize((self.img_size, self.img_size))
        img = np.array(img).transpose(2, 0, 1) / 255.0
        img = torch.tensor(img, dtype=torch.float32)

        # label load
        targets = []
        if os.path.exists(lbl_path):
            with open(lbl_path) as f:
                for line in f.readlines():
                    vals = list(map(float, line.split()))
                    cls = int(vals[0])
                    bbox = vals[1:5]

                    raw_kpts = vals[5:]
                    need = self.nkpt * 3
                    if len(raw_kpts) < need:
                        raw_kpts += [0] * (need - len(raw_kpts))

                    kpts = []
                    for i in range(self.nkpt):
                        x = raw_kpts[3 * i]
                        y = raw_kpts[3 * i + 1]
                        v = raw_kpts[3 * i + 2]

                        if v == 0:  # missing
                            kpts += [-1.0, -1.0, 0.0]
                        else:
                            kpts += [x, y, v]

                    targets.append([cls] + bbox + kpts)

        targets = torch.tensor(targets, dtype=torch.float32) \
            if len(targets) > 0 else \
            torch.zeros((0, 5 + self.nkpt * 3), dtype=torch.float32)

        return img, targets


def collate_fn(batch):
    imgs = []
    targets_out = []

    for b_idx, (img, targets) in enumerate(batch):
        imgs.append(img)
        if targets.size(0) > 0:
            batch_col = torch.full((targets.size(0), 1), b_idx)
            targets_out.append(torch.cat([batch_col, targets], dim=1))

    imgs = torch.stack(imgs)

    if len(targets_out) > 0:
        targets_out = torch.cat(targets_out, dim=0)
    else:
        # just create an empty target with correct shape
        num_cols = 1 + (5 + batch[0][1].size(1) - 5)
        targets_out = torch.zeros((0, 1 + batch[0][1].size(1)))

    return imgs, targets_out
