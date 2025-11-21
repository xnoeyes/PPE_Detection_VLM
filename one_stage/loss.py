# loss.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils_iou import bbox_iou   

class YOLOPoseLoss(nn.Module):
    def __init__(self, anchors, strides, nc=3, nkpt=3, img_size=640):
        super().__init__()
        
        self.nc = nc
        self.nkpt = nkpt
        self.no = 5 + nc + nkpt * 3     # output channels
        self.img_size = img_size

        self.strides = strides          # [8, 16, 32]
        self.nl = len(anchors)          # number of feature maps (3)

        self.bce = nn.BCEWithLogitsLoss(reduction='mean')
        self.l1 = nn.L1Loss(reduction='mean')

    def forward(self, preds_raw, targets):
        tcls, tbox, tobj, tkpt, indices = self.build_targets(preds_raw, targets)
        lcls, lbox, lobj, lkpt = self.compute_loss(preds_raw, tcls, tbox, tobj, tkpt, indices)

        total_loss = lcls + lbox + lobj + lkpt

        return total_loss, {
            "cls_loss": lcls.item(),
            "box_loss": lbox.item(),
            "obj_loss": lobj.item(),
            "kpt_loss": lkpt.item(),
        }


    def decode(self, preds_raw, debug=False):
        """
        YOLOv8-safe anchor-free decode + 디버깅
        """
        decoded = []
        device = preds_raw[0].device

        for scale_i, p in enumerate(preds_raw):
            bs, no, h, w = p.shape
            stride = self.strides[scale_i]

            # (B, no, H, W) -> (B, H, W, no)
            p = p.permute(0, 2, 3, 1).contiguous()

            # grid 생성
            gy, gx = torch.meshgrid(
                torch.arange(h, device=device),
                torch.arange(w, device=device),
                indexing="ij"
            )

            # --- RAW ---
            px = p[..., 0].sigmoid()
            py = p[..., 1].sigmoid()
            pw = p[..., 2].sigmoid()
            ph = p[..., 3].sigmoid()

            # --- YOLOv8-safe decode ---
            cx = (px + gx) * stride
            cy = (py + gy) * stride
            w_box = (pw * 2) ** 2 * stride
            h_box = (ph * 2) ** 2 * stride

            obj = p[..., 4]
            cls = p[..., 5:5+self.nc]

            kp_raw = p[..., 5+self.nc:].view(bs, h, w, self.nkpt, 3)
            kp_x = (kp_raw[..., 0].sigmoid() + gx.unsqueeze(-1)) * stride
            kp_y = (kp_raw[..., 1].sigmoid() + gy.unsqueeze(-1)) * stride
            kp_v = kp_raw[..., 2].sigmoid()

            out = torch.cat([
                cx.unsqueeze(-1),
                cy.unsqueeze(-1),
                w_box.unsqueeze(-1),
                h_box.unsqueeze(-1),
                obj.unsqueeze(-1),
                cls,
                kp_x,
                kp_y,
                kp_v
            ], dim=-1)

            decoded.append(out)

            if False:
                print(f"\n========== [DECODE DEBUG] Scale {scale_i}, Stride={stride} ==========")
                print(f"Feature map size: {h} x {w}")
                print(f"Output shape: {out.shape}")   # (B, H, W, no)

                # center
                print(f"cx range: {cx.min().item():.3f} → {cx.max().item():.3f}")
                print(f"cy range: {cy.min().item():.3f} → {cy.max().item():.3f}")

                # width / height
                print(f"w_box range: {w_box.min().item():.3f} → {w_box.max().item():.3f}")
                print(f"h_box range: {h_box.min().item():.3f} → {h_box.max().item():.3f}")

                # objectness
                print(f"obj mean: {obj.mean().item():.4f}, obj max: {obj.max().item():.4f}")

                # class
                print(f"cls mean: {cls.mean().item():.4f}, cls max: {cls.max().item():.4f}")

                # keypoints
                print(f"kpt_x range: {kp_x.min().item():.3f} → {kp_x.max().item():.3f}")
                print(f"kpt_y range: {kp_y.min().item():.3f} → {kp_y.max().item():.3f}")
                print(f"kpt_v mean: {kp_v.mean().item():.4f}")

        return decoded

    def build_targets(self, preds, targets):
        """
        preds: list of 3 tensors
            each: (B, H, W, no)
        targets: (N, 1+5+nkpt*3)
            [img_idx, cls, cx, cy, w, h, kpt...]
            (cx,cy,w,h,kpts are normalized)
        """

        device = preds[0].device

        nl = self.nl          # 3 scales
        nkpt = self.nkpt
        nc = self.nc

        tcls, tbox, tobj, tkpt, indices = [], [], [], [], []

        nt = targets.shape[0]    # GT 개수

        if nt == 0:
            for i in range(nl):
                B, H, W, _ = preds[i].shape
                tcls.append(torch.zeros((0,), device=device))
                tbox.append(torch.zeros((0,4), device=device))
                tkpt.append(torch.zeros((0, nkpt, 3), device=device))
                tobj.append(torch.zeros((B, H, W), device=device))
                indices.append((None, None, None))
            return tcls, tbox, tobj, tkpt, indices

        g_img  = targets[:, 0].long()
        g_cls  = targets[:, 1].long()
        g_box  = targets[:, 2:6] * self.img_size        # (cx,cy,w,h)
        g_kpt  = targets[:, 6:].view(-1, nkpt, 3) * self.img_size

        # scale assignment 
        # object size = max(w, h)
        sizes = torch.max(g_box[:, 2], g_box[:, 3])     # (N)

        # stride=8 / 16 / 32 기준으로 나눔
        mask_s8  = sizes < 64
        mask_s16 = (sizes >= 64) & (sizes < 128)
        mask_s32 = sizes >= 128

        scale_masks = [mask_s8, mask_s16, mask_s32]

        # scale별 target 생성
        for i in range(nl):
            stride = self.strides[i]
            B, _, H, W = preds[i].shape

            mask = scale_masks[i]

            # positive GT가 없음
            if mask.sum() == 0:
                tcls.append(torch.zeros((0,), device=device))
                tbox.append(torch.zeros((0,4), device=device))
                tkpt.append(torch.zeros((0, nkpt, 3), device=device))
                tobj.append(torch.zeros((B, H, W), device=device))
                indices.append((None, None, None))
                continue

            g_img_i = g_img[mask]
            g_cls_i = g_cls[mask]
            g_box_i = g_box[mask]
            g_kpt_i = g_kpt[mask]

            # grid coords
            t_xywh = g_box_i / stride
            t_kpts = g_kpt_i / stride

            gx = t_xywh[:, 0]
            gy = t_xywh[:, 1]

            gi = gx.long().clamp(0, W-1)
            gj = gy.long().clamp(0, H-1)

            indices.append((g_img_i, gj, gi))
            tcls.append(g_cls_i)
            tbox.append(t_xywh)
            tkpt.append(t_kpts)

            # objectness map
            obj_map = torch.zeros((B, H, W), device=device)
            obj_map[g_img_i, gj, gi] = 1.0
            tobj.append(obj_map)

            if False:
                print(f"[BUILD TARGETS DEBUG] -- Scale {i}, stride={stride}")
                print("mask sum:", mask.sum())
                print("gi/gj:", gi[:5], gj[:5])
                print("t_xywh first:", t_xywh[0])

        return tcls, tbox, tobj, tkpt, indices


    def compute_loss(self, preds_raw, tcls, tbox, tobj, tkpt, indices):
        """
        preds_raw: list of 3 raw outputs (B, no, H, W)
        tcls[i]: (n_pos,)
        tbox[i]: (n_pos,4)     (x,y,w,h) normalized to grid scale
        tobj[i]: (B,H,W)
        tkpt[i]: (n_pos, nkpt, 3)
        indices[i]: (b_idx, gj, gi)
        """

        device = preds_raw[0].device

        lbox = torch.zeros(1, device=device)
        lobj = torch.zeros(1, device=device)
        lcls = torch.zeros(1, device=device)
        lkpt = torch.zeros(1, device=device)

        B = preds_raw[0].shape[0]

        # OBJECTNESS LOSS (scale avg)
        for i, pi_raw in enumerate(preds_raw):
            obj_pred = pi_raw[:, 4, :, :]               # (B,H,W)
            obj_target = tobj[i]                        # (B,H,W)
            lobj += self.bce(obj_pred, obj_target)

        # POSITIVE SAMPLE COUNT
        num_pos = 0
        for i in range(len(tcls)):
            if tcls[i] is not None:
                num_pos += tcls[i].shape[0]

        num_pos = max(num_pos, 1)      # avoid divide by zero

        # POSITIVE LOSSES
        for i, pi_raw in enumerate(preds_raw):

            b_idx, gj, gi = indices[i]
            if b_idx is None or b_idx.numel() == 0:
                continue

            stride = self.strides[i]       
            B_i, no, H, W = pi_raw.shape

            # Raw pred for positive spot
            # shape: (n_pos, no)
            p_pos_raw = pi_raw[b_idx, :, gj, gi].permute(0, 1)  

            # BOX LOSS 
            t_box = tbox[i]                          # (n_pos,4)
            gi_f = gi.float()
            gj_f = gj.float()

            px = p_pos_raw[:, 0].sigmoid()
            py = p_pos_raw[:, 1].sigmoid()
            pw = p_pos_raw[:, 2].sigmoid()
            ph = p_pos_raw[:, 3].sigmoid()

            bx = px + gi_f
            by = py + gj_f
            bw = (pw * 2) ** 2
            bh = (ph * 2) ** 2

            p_box = torch.stack([bx, by, bw, bh], dim=1)   

            iou = bbox_iou(p_box, t_box, xywh=True)
            lbox += (1.0 - iou).mean()

            # CLS LOSS
            p_cls_raw = p_pos_raw[:, 5 : 5 + self.nc]
            t_cls = F.one_hot(tcls[i], self.nc).float()
            lcls += self.bce(p_cls_raw, t_cls)

            # KPT LOSS
            kp_start = 5 + self.nc
            nk = self.nkpt

            kp_raw = p_pos_raw[:, kp_start:]               # (n_pos, nkpt*3)
            kpx_raw = kp_raw[:, :nk].sigmoid()
            kpy_raw = kp_raw[:, nk:2*nk].sigmoid()

            kpx = kpx_raw + gi_f.unsqueeze(1)
            kpy = kpy_raw + gj_f.unsqueeze(1)

            kp_pred_xy = torch.stack([kpx, kpy], dim=-1)       # (n_pos, nkpt, 2)
            kp_true_xy = tkpt[i][..., :2]                      # (n_pos, nkpt, 2)

            vis = tkpt[i][..., 2] > 0

            if vis.any():
                kp_pred_flat = kp_pred_xy.view(-1, 2)
                kp_true_flat = kp_true_xy.view(-1, 2)
                vis_flat = vis.view(-1)

                lkpt += F.smooth_l1_loss(
                    kp_pred_flat[vis_flat],
                    kp_true_flat[vis_flat],
                    reduction='mean'
                )

        # objectness는 batch size로 normalize
        lobj = lobj / B

        # kpt weight (optional)
        lkpt = lkpt * 0.05

        total_loss = lbox + lcls + lobj + lkpt

        return lcls, lbox, lobj, lkpt
