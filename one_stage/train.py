from ultralytics import YOLO
#from reconfigure_pose_head import reconfigure_pose_head

PRETRAIN = "yolov8m-pose.pt"
DATA = "ppe_pose.yaml"
NC = 8
NKPT = 17

model = YOLO(PRETRAIN)

# custom head
#model.model = reconfigure_pose_head(model.model, nc=NC, nkpt=NKPT)

model.train(
    data=DATA,
    imgsz=640,
    batch=16,
    epochs=100,
    device=2,
    lr0=1e-3,
    pretrained=False,
    workers=8,
    project="runs_ppe",
    name="ppe_pose_exp1",
)
