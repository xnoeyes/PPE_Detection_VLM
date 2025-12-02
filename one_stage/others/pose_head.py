# Used in previous studies when utilizing 3 keypoints
import torch
import torch.nn as nn

def reconfigure_pose_head(model, nc=8, nkpt=17):
    head = model.model[-1]

    head.nc = nc
    head.nkpt = nkpt
    head.kpt_dim = 3                     
    head.kpt_shape = (nkpt, 3)
    head.no = nc + 4 + nkpt * 3         

    new_out = head.no

    for i in range(len(head.cv4)):
        seq = head.cv4[i]
        last_conv = seq[-1]             
        in_ch = last_conv.in_channels
        seq[-1] = nn.Conv2d(in_ch, new_out, kernel_size=1)

    print(f"[INFO] Pose head reconfigured → nc={nc}, nkpt={nkpt}, output_channels={new_out}")
    return model
