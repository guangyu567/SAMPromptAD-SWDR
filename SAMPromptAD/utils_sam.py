"""
SAM (Official Meta AI) wrapper + Region Pooling + (A) Salient Region Filtering + (C) Hard Negative Mining
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

# Try import Official SAM
try:
    from segment_anything import sam_model_registry, SamPredictor
    SAM_AVAILABLE = True
    print("[utils_sam] Official Segment Anything (SAM) import succeeded.")
except Exception as e:
    SAM_AVAILABLE = False
    print("[utils_sam] SAM not available, using Fake SAM. Error:", e)

# Wrapper
if SAM_AVAILABLE:
    class OfficialSAMWrapper:
        def __init__(self, checkpoint_path, device='cuda', model_type="vit_b"):
            """
            checkpoint_path: official SAM checkpoint path (.pth)
            model_type: one of ["vit_h", "vit_l", "vit_b"]
            """
            self.device = device
            self.model = sam_model_registry[model_type](checkpoint=checkpoint_path)
            self.model.to(device).eval()
            self.predictor = SamPredictor(self.model)

        @torch.no_grad()
        def generate_masks(self, image_np):
            """
            Input: image_np — numpy array (H,W,3), RGB uint8
            Return: torch tensor [R, H, W] float, same as your original version
            """
            if image_np is None:
                return None

            # Ensure RGB uint8
            if image_np.dtype != np.uint8:
                image_np = image_np.astype(np.uint8)

            # Set image
            try:
                self.predictor.set_image(image_np)

                # SAM official API:
                # masks: [N,H,W], bool or uint8
                # scores: [N]
                # logits: [N,H/4,W/4] (low-res)
                masks, scores, logits = self.predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=None,
                    multimask_output=True  # 让 SAM 输出多个 mask
                )

                if masks is None or len(masks) == 0:
                    return None

                # Convert to torch float directly
                masks = np.asarray(masks).astype(np.float32)
                return torch.from_numpy(masks)

            except Exception as e:
                print("[utils_sam] Official SAM error:", e)
                return None

else:
    # Fake SAM fallback (same as your previous logic)
    class OfficialSAMWrapper:
        def __init__(self, checkpoint_path=None, device='cuda'):
            self.device = device
            print("[utils_sam] FakeSAMWrapper initialized.")

        @torch.no_grad()
        def generate_masks(self, image_np):
            if image_np is None:
                return None
            h, w, _ = image_np.shape
            m1 = np.zeros((h, w), dtype=np.float32)
            m2 = np.zeros((h, w), dtype=np.float32)
            m3 = np.zeros((h, w), dtype=np.float32)
            m1[h//6:h//2, w//6:w//2] = 1
            m2[h//5:h*3//5, w//2:w*9//10] = 1
            m3[h//2:h*9//10, w//3:w*2//3] = 1
            return torch.from_numpy(np.stack([m1, m2, m3], axis=0)).float()


# A. masks_to_region_features + Salient Region Filtering (Top-K=2)
def masks_to_region_features(masks, feat_map, normal_anchor, topk=2):
    """
    masks: [R, H_img, W_img]
    feat_map: [1, C, Hf, Wf]
    normal_anchor: [C] vector (normalized)
    topk: keep the top-K most abnormal-looking regions.
    """

    if masks is None:
        return None

    if not isinstance(masks, torch.Tensor):
        masks = torch.from_numpy(np.asarray(masks))

    masks = masks.float().unsqueeze(1)  # [R,1,H,W]
    B, C, Hf, Wf = feat_map.shape

    # Resize masks to feature map size
    masks_resized = F.interpolate(
        masks, size=(Hf, Wf), mode='bilinear', align_corners=False
    )

    raw_feats = []

    for m in masks_resized:   # m: [1,Hf,Wf]
        weight = m
        denom = weight.sum() + 1e-6
        pooled = (feat_map * weight).sum(dim=(2, 3)) / denom  # [1,C]
        pooled = pooled.squeeze(0)  # [C]
        raw_feats.append(pooled)

    if len(raw_feats) == 0:
        return None

    raw_feats = torch.stack(raw_feats, dim=0)  # [R,C]
    raw_feats = F.normalize(raw_feats, dim=1)

    # dtype fix
    normal_anchor = normal_anchor.to(raw_feats.dtype).to(raw_feats.device)

    # Abnormality score = 1 - cos(region, normal)
    normal_anchor = F.normalize(normal_anchor, dim=0)
    cos_sim = (raw_feats @ normal_anchor)  # [R]
    abnormal_score = 1 - cos_sim

    # Top-K
    K = min(topk, raw_feats.size(0))
    _, idx = torch.topk(abnormal_score, k=K, largest=True)
    selected = raw_feats[idx]

    return selected  # [K,C]

# C. Region Contrastive Loss (with Hard Negative Mining)
def region_contrastive_loss(region_feats, text_normal_anchor, text_abnormal_all, temperature=0.07):
    """
    region_feats: [K,C]
    text_normal_anchor: [C]
    text_abnormal_all: [M,C]
    """

    if region_feats is None or region_feats.size(0) == 0:
        return torch.tensor(0.0, device=text_normal_anchor.device)

    # dtype fix
    text_normal_anchor = text_normal_anchor.to(region_feats.dtype)
    text_abnormal_all = text_abnormal_all.to(region_feats.dtype)

    region_feats = F.normalize(region_feats, dim=1)
    text_normal_anchor = F.normalize(text_normal_anchor, dim=0)
    text_abnormal_all = F.normalize(text_abnormal_all, dim=1)

    # Hard negative: abnormal most similar to normal
    sim = text_abnormal_all @ text_normal_anchor  # [M]
    hard_idx = torch.argmax(sim).item()
    text_hard_negative = text_abnormal_all[hard_idx].unsqueeze(0)  # [1,C]

    # Text bank = [normal, hard-negative]
    text_bank = torch.cat([
        text_normal_anchor.unsqueeze(0),  # [1,C]
        text_hard_negative               # [1,C]
    ], dim=0)  # [2,C]

    logits = region_feats @ text_bank.t() / temperature  # [K,2]
    labels = torch.zeros(region_feats.size(0), dtype=torch.long,
                         device=logits.device)

    loss = torch.nn.CrossEntropyLoss()(logits, labels)
    return loss
