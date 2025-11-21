# train.py
import torch
from torch.utils.data import DataLoader
from dataset import YoloPoseDataset, collate_fn
from models import OneStageModel
from loss import YOLOPoseLoss
import pandas as pd
import matplotlib.pyplot as plt
import os

device = "cuda:3" if torch.cuda.is_available() else "cpu"


def train():

    # Load Train Dataset
    train_dataset = YoloPoseDataset(
        img_dir="datasets/train/images",
        lbl_dir="datasets/train/labels",
        img_size=640,
        nkpt=3
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )

    # Load Validation Dataset
    val_dataset = YoloPoseDataset(
        img_dir="datasets/val/images",
        lbl_dir="datasets/val/labels",
        img_size=640,
        nkpt=3
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=8,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )

    # Model + Loss + Optimizer
    model = OneStageModel(nc=3, nkpt=3).to(device)
    strides = [8, 16, 32]

    criterion = YOLOPoseLoss(
        anchors=[None, None, None],
        strides=strides,
        nc=3,
        nkpt=3,
        img_size=640
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    epochs = 50

    os.makedirs("weights", exist_ok=True)
    log_list = []
    best_val_loss = float('inf')

    # Training Loop
    for ep in range(epochs):
        # TRAIN
        model.train()
        train_loss_sum = 0

        train_detail_accum = {"cls": 0.0, "box": 0.0, "obj": 0.0, "kpt": 0.0}
        train_steps = 0

        for imgs, targets in train_loader:
            imgs = imgs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            p3_raw, p4_raw, p5_raw = model(imgs)
            preds_raw = [p3_raw, p4_raw, p5_raw]

            loss, detail = criterion(preds_raw, targets)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item()

            train_detail_accum["cls"] += detail["cls_loss"]
            train_detail_accum["box"] += detail["box_loss"]
            train_detail_accum["obj"] += detail["obj_loss"]
            train_detail_accum["kpt"] += detail["kpt_loss"]
            train_steps += 1

        # TRAIN AVERAGE LOSS
        train_loss_avg = train_loss_sum / train_steps

        train_detail_avg = {
            "cls": train_detail_accum["cls"] / train_steps,
            "box": train_detail_accum["box"] / train_steps,
            "obj": train_detail_accum["obj"] / train_steps,
            "kpt": train_detail_accum["kpt"] / train_steps,
        }

        # VALID
        model.eval()
        val_loss_sum = 0

        val_detail_accum = {"cls": 0.0, "box": 0.0, "obj": 0.0, "kpt": 0.0}
        val_steps = 0

        with torch.no_grad():
            for imgs, targets in val_loader:
                imgs = imgs.to(device)
                targets = targets.to(device)

                p3_raw, p4_raw, p5_raw = model(imgs)
                preds_raw = [p3_raw, p4_raw, p5_raw]

                loss, detail = criterion(preds_raw, targets)

                val_loss_sum += loss.item()

                val_detail_accum["cls"] += detail["cls_loss"]
                val_detail_accum["box"] += detail["box_loss"]
                val_detail_accum["obj"] += detail["obj_loss"]
                val_detail_accum["kpt"] += detail["kpt_loss"]
                val_steps += 1

        # VAL AVERAGE LOSS
        val_loss_avg = val_loss_sum / val_steps

        val_detail_avg = {
            "cls": val_detail_accum["cls"] / val_steps,
            "box": val_detail_accum["box"] / val_steps,
            "obj": val_detail_accum["obj"] / val_steps,
            "kpt": val_detail_accum["kpt"] / val_steps,
        }

        # SAVE LOG
        log_list.append({
            "epoch": ep + 1,
            "train_total": train_loss_avg,
            "val_total": val_loss_avg,
            "train_cls": train_detail_avg["cls"],
            "train_box": train_detail_avg["box"],
            "train_obj": train_detail_avg["obj"],
            "train_kpt": train_detail_avg["kpt"],
            "val_cls": val_detail_avg["cls"],
            "val_box": val_detail_avg["box"],
            "val_obj": val_detail_avg["obj"],
            "val_kpt": val_detail_avg["kpt"],
        })


        # SAVE MODEL 
        print(
            f"\n[{ep+1}/{epochs}] "
            f"TrainLoss={train_loss_avg:.4f} | "
            f"ValLoss={val_loss_avg:.4f}"
        )
        print("Train Detail:", train_detail_avg)
        print("Val Detail:", val_detail_avg)

        # BEST SAVE
        if val_loss_avg < best_val_loss:
            best_val_loss = val_loss_avg
            torch.save(model.state_dict(), "weights/best.pth")
            print("[BEST SAVED] weights/best.pth")

        # LAST CHECKPOINT SAVE
        torch.save(model.state_dict(), "weights/last.pth")

    # SAVE CSV
    df = pd.DataFrame(log_list)
    df.to_csv("training_log.csv", index=False)
    print("\nSaved: training_log.csv")

    # LOSS PLOT
    plt.figure(figsize=(10,6))
    plt.plot(df["epoch"], df["train_total"], label="Train Loss")
    plt.plot(df["epoch"], df["val_total"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training & Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig("loss_curve.png")
    print("Saved: loss_curve.png")



if __name__ == "__main__":
    train()
