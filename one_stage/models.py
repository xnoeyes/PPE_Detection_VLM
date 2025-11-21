# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

# Basic Conv + BN + SiLU
class Conv(nn.Module):
    def __init__(self, c_in, c_out, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, s, p, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


# Backbone 
class Backbone(nn.Module):
    def __init__(self):
        super().__init__()

        self.layer1 = nn.Sequential(
            Conv(3, 64, 3, 2),
            Conv(64, 64, 3, 1),
            Conv(64, 64, 3, 1),
        )

        self.layer2 = nn.Sequential(
            Conv(64, 128, 3, 2),
            Conv(128, 128, 3, 1),
            Conv(128, 128, 3, 1),
        )

        self.layer3 = nn.Sequential(
            Conv(128, 256, 3, 2),
            Conv(256, 256, 3, 1),
            Conv(256, 256, 3, 1),
        )

    def forward(self, x):
        x1 = self.layer1(x)   # 320x320
        x2 = self.layer2(x1)  # 160x160
        x3 = self.layer3(x2)  # 80x80
        return x1, x2, x3


class C2f(nn.Module):
    def __init__(self, c_in, c_out, n=1):
        super().__init__()
        hidden = c_out // 2

        self.cv1 = Conv(c_in, hidden, k=1, s=1, p=0)
        self.cv2 = Conv(c_in, hidden, k=1, s=1, p=0)
        self.m = nn.ModuleList([Conv(hidden, hidden) for _ in range(n)])
        self.cv3 = Conv(hidden * 2, c_out, k=1, s=1, p=0)

    def forward(self, x):
        y1 = self.cv1(x)
        y2 = self.cv2(x)

        for block in self.m:
            y2 = block(y2)

        return self.cv3(torch.cat((y1, y2), dim=1))


class PANFPN(nn.Module):
    def __init__(self):
        super().__init__()

        self.up_c3 = Conv(256, 128, 1, 1)
        self.fuse_c3c2 = C2f(128 + 128, 128)

        self.up_c2 = Conv(128, 64, 1, 1)
        self.fuse_c2c1 = C2f(64 + 64, 64)

        self.down_p1 = Conv(64, 64, 3, 2)
        self.fuse_p1p2 = C2f(64 + 128, 128)

        self.down_p2 = Conv(128, 128, 3, 2)
        self.fuse_p2p3 = C2f(128 + 256, 256)

    def forward(self, x1, x2, x3):
        p3_up = F.interpolate(self.up_c3(x3), size=x2.shape[2:], mode="nearest")
        p2 = self.fuse_c3c2(torch.cat([p3_up, x2], dim=1))

        p2_up = F.interpolate(self.up_c2(p2), size=x1.shape[2:], mode="nearest")
        p1 = self.fuse_c2c1(torch.cat([p2_up, x1], dim=1))

        p1_dn = self.down_p1(p1)
        p2_out = self.fuse_p1p2(torch.cat([p1_dn, p2], dim=1))

        p2_dn = self.down_p2(p2_out)
        p3_out = self.fuse_p2p3(torch.cat([p2_dn, x3], dim=1))

        return p1, p2_out, p3_out

class YOLOHead(nn.Module):
    def __init__(self, nc=3, nkpt=3):
        super().__init__()
        self.nc = nc
        self.nkpt = nkpt
        self.no = 5 + nc + nkpt * 3   # cx,cy,w,h,obj + classes + keypoints

        self.stem1 = Conv(64, 64)
        self.stem2 = Conv(128, 128)
        self.stem3 = Conv(256, 256)

        # regression + objectness
        self.reg1 = nn.Conv2d(64, 4, 1)
        self.obj1 = nn.Conv2d(64, 1, 1)

        self.reg2 = nn.Conv2d(128, 4, 1)
        self.obj2 = nn.Conv2d(128, 1, 1)

        self.reg3 = nn.Conv2d(256, 4, 1)
        self.obj3 = nn.Conv2d(256, 1, 1)

        # classification
        self.cls1 = nn.Conv2d(64, nc, 1)
        self.cls2 = nn.Conv2d(128, nc, 1)
        self.cls3 = nn.Conv2d(256, nc, 1)

        # keypoints
        self.kpt1 = nn.Conv2d(64, nkpt * 3, 1)
        self.kpt2 = nn.Conv2d(128, nkpt * 3, 1)
        self.kpt3 = nn.Conv2d(256, nkpt * 3, 1)
        self._init_bias()

    def _init_bias(self):
        obj_bias = -2.0
        cls_bias = -2.5

        for obj_layer in [self.obj1, self.obj2, self.obj3]:
            obj_layer.bias.data.fill_(obj_bias)

        for cls_layer in [self.cls1, self.cls2, self.cls3]:
            cls_layer.bias.data.fill_(cls_bias)

        for reg_layer in [self.reg1, self.reg2, self.reg3]:
            nn.init.constant_(reg_layer.bias[2], 2.0)  # width
            nn.init.constant_(reg_layer.bias[3], 2.0)  # height

        for kpt_layer in [self.kpt1, self.kpt2, self.kpt3]:
            # kpt head의 bias shape = (nkpt*3,)
            b = kpt_layer.bias.data
            b[0::3] = 0.0   # x
            b[1::3] = 0.0   # y
            b[2::3] = -2.0  # visibility


    def forward(self, p1, p2, p3):
        # feature process
        p1 = self.stem1(p1)
        p2 = self.stem2(p2)
        p3 = self.stem3(p3)

        # final outputs
        out1 = torch.cat([
            self.reg1(p1),         # 4 channels
            self.obj1(p1),         # 1
            self.cls1(p1),         # nc
            self.kpt1(p1)          # nkpt*3
        ], dim=1)

        out2 = torch.cat([
            self.reg2(p2),
            self.obj2(p2),
            self.cls2(p2),
            self.kpt2(p2)
        ], dim=1)

        out3 = torch.cat([
            self.reg3(p3),
            self.obj3(p3),
            self.cls3(p3),
            self.kpt3(p3)
        ], dim=1)

        return out1, out2, out3


class OneStageModel(nn.Module):
    def __init__(self, nc=3, nkpt=3):
        super().__init__()
        self.backbone = Backbone()
        self.fpn = PANFPN()
        self.head = YOLOHead(nc=nc, nkpt=nkpt)

    def forward(self, x):
        x1, x2, x3 = self.backbone(x)
        p1, p2, p3 = self.fpn(x1, x2, x3)
        preds = self.head(p1, p2, p3)
        return preds
