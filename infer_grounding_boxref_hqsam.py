#!/usr/bin/env python3
"""
终极方案: Grounding DINO + Box Refinement + HQ-SAM
目标: mIoU > 90.52%
"""

import sys
from pathlib import Path

_project_root = Path(__file__).resolve().parents[3]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import torch
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm
import argparse
from typing import List

# Grounding DINO
from groundingdino.models import build_model
from groundingdino.util import box_ops
from groundingdino.util.inference import predict
from groundingdino.util.slconfig import SLConfig
from groundingdino.util.utils import clean_state_dict
from huggingface_hub import hf_hub_download
import groundingdino.datasets.transforms as T

# HQ-SAM
try:
    from segment_anything_hq import sam_model_registry, SamPredictor
except:
    from segment_anything import sam_model_registry, SamPredictor

# Box Refinement
sys.path.insert(0, str(Path("D:/search/fungi/26_2/26")))
from modules.box_refinement import BoxRefinementModule


class GroundingDINO_BoxRef_HQSAM:
    """Grounding DINO + Box Refinement + HQ-SAM 管道"""
    
    def __init__(
        self,
        hqsam_checkpoint: str,
        box_refiner_checkpoint: str,
        text_prompt: str = "mushroom",
        dino_version: str = "B",
        device: str = "cuda"
    ):
        self.device = device
        self.text_prompt = text_prompt
        
        print("🚀 初始化 Grounding DINO + Box Refinement + HQ-SAM")
        print(f"📍 设备: {device}")
        
        # 1. 加载 Grounding DINO
        print(f"📦 从 Hugging Face 加载 GroundingDINO-{dino_version}...")
        
        repo_id = "ShilongLiu/GroundingDINO"
        ckpt_filename = (
            "groundingdino_swinb_cogcoor.pth" if dino_version == "B" 
            else "groundingdino_swint_ogc.pth"
        )
        ckpt_cfg = (
            "GroundingDINO_SwinB.cfg.py" if dino_version == "B" 
            else "GroundingDINO_SwinT_OGC.py"
        )
        
        # 下载配置文件
        config_file = hf_hub_download(repo_id=repo_id, filename=ckpt_cfg)
        args = SLConfig.fromfile(config_file)
        args.device = device
        
        # 构建模型
        model = build_model(args)
        
        # 下载权重
        cache_file = hf_hub_download(repo_id=repo_id, filename=ckpt_filename)
        checkpoint = torch.load(cache_file, map_location=device)
        model.load_state_dict(clean_state_dict(checkpoint['model']), strict=False)
        model.eval()
        
        self.grounding_dino = model
        print("✅ Grounding DINO 加载成功")
        
        # 2. 加载 HQ-SAM
        print(f"📦 加载 HQ-SAM: {hqsam_checkpoint}")
        sam = sam_model_registry["vit_h"](checkpoint=hqsam_checkpoint)
        sam.to(device)
        self.sam_predictor = SamPredictor(sam)
        print("✅ HQ-SAM 加载成功")
        
        # 3. 加载 Box Refinement
        print(f"📦 加载 Box Refinement: {box_refiner_checkpoint}")
        self.box_refiner = BoxRefinementModule(hidden_dim=256, num_heads=8, max_offset=0.1)
        checkpoint = torch.load(box_refiner_checkpoint, map_location=device)
        
        # 处理不同的checkpoint格式
        if 'model_state_dict' in checkpoint:
            self.box_refiner.load_state_dict(checkpoint['model_state_dict'])
        elif 'state_dict' in checkpoint:
            self.box_refiner.load_state_dict(checkpoint['state_dict'])
        else:
            self.box_refiner.load_state_dict(checkpoint)
        
        self.box_refiner.to(device)
        self.box_refiner.eval()
        print("✅ Box Refinement 加载成功")
        
        # 4. 保存SAM模型用于特征提取
        self.sam_model = sam
        
        # Grounding DINO transform
        self.dino_transform = T.Compose([
            T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        
        print("✅ 模型初始化完成！\n")
    
    def detect_grounding_dino(
        self,
        image_pil: Image.Image,
        box_threshold: float = 0.3,
        text_threshold: float = 0.25
    ) -> List[List[float]]:
        """Grounding DINO 检测"""
        image_trans, _ = self.dino_transform(image_pil, None)
        
        with torch.no_grad():
            boxes, logits, phrases = predict(
                model=self.grounding_dino,
                image=image_trans,
                caption=self.text_prompt,
                box_threshold=box_threshold,
                text_threshold=text_threshold,
                device=self.device
            )
        
        if len(boxes) == 0:
            return []
        
        W, H = image_pil.size
        boxes = box_ops.box_cxcywh_to_xyxy(boxes) * torch.Tensor([W, H, W, H])
        
        boxes_xyxy = []
        for box, conf in zip(boxes, logits):
            x1, y1, x2, y2 = box.cpu().numpy()
            boxes_xyxy.append([float(x1), float(y1), float(x2), float(y2), float(conf)])
        
        return boxes_xyxy
    
    def refine_boxes(
        self,
        image_rgb: np.ndarray,
        boxes: List[List[float]],
        max_iter: int = 3
    ) -> np.ndarray:
        """使用Box Refinement精炼检测框"""
        if len(boxes) == 0:
            return np.array([])
        
        # 提取HQ-SAM图像特征
        with torch.no_grad():
            # 使用SAM的image encoder提取特征
            self.sam_predictor.set_image(image_rgb)
            # 获取图像embedding (1, 256, 64, 64)
            image_embedding = self.sam_predictor.get_image_embedding()
        
        H, W = image_rgb.shape[:2]
        
        # 逐个精炼每个检测框
        refined_boxes_list = []
        with torch.no_grad():
            for box in boxes:
                # 单个框 (1, 4)
                box_tensor = torch.tensor([[box[0], box[1], box[2], box[3]]], 
                                         dtype=torch.float32, device=self.device)
                
                # 迭代精炼
                refined_box, _ = self.box_refiner.iterative_refine(
                    image_embedding=image_embedding,
                    initial_bbox=box_tensor,
                    img_shape=(H, W),
                    max_iter=max_iter,
                    stop_threshold=1e-3
                )
                
                refined_boxes_list.append(refined_box.cpu().numpy()[0])
        
        return np.array(refined_boxes_list)
    
    def segment_with_hqsam(
        self,
        image_rgb: np.ndarray,
        boxes: np.ndarray
    ) -> np.ndarray:
        """使用HQ-SAM生成掩码"""
        H, W = image_rgb.shape[:2]
        
        if len(boxes) == 0:
            return np.zeros((H, W), dtype=np.uint8)
        
        self.sam_predictor.set_image(image_rgb)
        
        combined_mask = np.zeros((H, W), dtype=np.uint8)
        
        for box in boxes:
            x1, y1, x2, y2 = box[:4]
            input_box = np.array([x1, y1, x2, y2])
            
            masks, scores, _ = self.sam_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=input_box[None, :],
                multimask_output=False,
                hq_token_only=True
            )
            
            if len(masks) > 0:
                mask = masks[0]
                combined_mask = np.logical_or(combined_mask, mask).astype(np.uint8)
        
        return (combined_mask * 255).astype(np.uint8)
    
    def _masks_postprocess(
        self,
        mask: np.ndarray,
        min_area_ratio: float = 0.001
    ) -> np.ndarray:
        """后处理：移除小连通域"""
        if mask.max() == 0:
            return mask
        
        binary_mask = (mask > 127).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
        
        total_area = mask.shape[0] * mask.shape[1]
        min_area = int(total_area * min_area_ratio)
        
        cleaned_mask = np.zeros_like(binary_mask)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= min_area:
                cleaned_mask[labels == i] = 1
        
        return (cleaned_mask * 255).astype(np.uint8)
    
    def predict(
        self,
        image_path: Path,
        dino_box_thr: float = 0.3,
        dino_text_thr: float = 0.25,
        refine_iter: int = 3
    ):
        """完整推理流程"""
        # 读取图像
        image_bgr = cv2.imread(str(image_path))
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image_rgb)
        
        # 1. Grounding DINO检测
        dino_boxes = self.detect_grounding_dino(
            image_pil,
            box_threshold=dino_box_thr,
            text_threshold=dino_text_thr
        )
        
        # 2. Box Refinement精炼
        if len(dino_boxes) > 0:
            refined_boxes = self.refine_boxes(image_rgb, dino_boxes, max_iter=refine_iter)
        else:
            refined_boxes = np.array([])
        
        # 3. HQ-SAM分割
        mask = self.segment_with_hqsam(image_rgb, refined_boxes)
        
        # 4. 后处理
        mask = self._masks_postprocess(mask)
        
        info = {
            "n_dino": len(dino_boxes),
            "n_refined": len(refined_boxes)
        }
        
        return mask, info


def main():
    parser = argparse.ArgumentParser(description="Grounding DINO + Box Refinement + HQ-SAM")
    parser.add_argument(
        "--hqsam_checkpoint",
        type=str,
        default="D:/search/fungi/26/data/models/fungitastic_ckpts/sam_hq_vit_h.pth",
        help="HQ-SAM checkpoint"
    )
    parser.add_argument(
        "--box_refiner_checkpoint",
        type=str,
        default="D:/search/fungi/26_2/26/checkpoints/box_refinement/best_model.pth",
        help="Box Refinement checkpoint"
    )
    parser.add_argument(
        "--images_root",
        type=str,
        default="D:/search/fungi/26/data/FungiTastic-Mini/val/300p",
        help="图像目录"
    )
    parser.add_argument(
        "--out_masks",
        type=str,
        default="D:/search/fungi/26/FungiTastic/duibiout/grounding_boxref_masks",
        help="输出掩码目录"
    )
    parser.add_argument("--text_prompt", type=str, default="mushroom", help="文本提示")
    parser.add_argument("--dino_box_thr", type=float, default=0.3, help="DINO检测框阈值")
    parser.add_argument("--dino_text_thr", type=float, default=0.25, help="DINO文本阈值")
    parser.add_argument("--refine_iter", type=int, default=3, help="Box Refinement迭代次数")
    parser.add_argument("--device", type=str, default="cuda", help="设备")
    
    args = parser.parse_args()
    
    # 初始化检测器
    detector = GroundingDINO_BoxRef_HQSAM(
        hqsam_checkpoint=args.hqsam_checkpoint,
        box_refiner_checkpoint=args.box_refiner_checkpoint,
        text_prompt=args.text_prompt,
        device=args.device
    )
    
    # 获取图像列表
    images_root = Path(args.images_root)
    image_files = sorted(list(images_root.glob("*.JPG")) + list(images_root.glob("*.jpg")))
    
    # 创建输出目录
    out_masks = Path(args.out_masks)
    out_masks.mkdir(parents=True, exist_ok=True)
    
    print(f"{'='*70}")
    print(f"📊 开始推理")
    print(f"📁 图像目录: {images_root}")
    print(f"📁 输出目录: {out_masks}")
    print(f"🖼️  图像数量: {len(image_files)}")
    print(f"{'='*70}\n")
    
    # 批量推理
    stats = {"n_dino": [], "n_refined": []}
    no_detection = 0
    
    for img_path in tqdm(image_files, desc="🔍 推理中"):
        try:
            mask, info = detector.predict(
                img_path,
                dino_box_thr=args.dino_box_thr,
                dino_text_thr=args.dino_text_thr,
                refine_iter=args.refine_iter
            )
            
            # 保存掩码
            output_path = out_masks / f"{img_path.stem}.png"
            Image.fromarray(mask).save(output_path)
            
            # 统计
            stats["n_dino"].append(info["n_dino"])
            stats["n_refined"].append(info["n_refined"])
            
            if info["n_dino"] == 0:
                no_detection += 1
        
        except Exception as e:
            print(f"\n❌ {img_path.name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # 打印统计
    print(f"\n{'='*70}")
    print(f"✅ 推理完成！")
    print(f"📁 输出目录: {out_masks}")
    print(f"📊 总图像: {len(image_files)}")
    print(f"⚠️  未检测到目标: {no_detection}")
    print(f"📈 平均检测框:")
    print(f"   Grounding DINO: {np.mean(stats['n_dino']):.2f}")
    print(f"   精炼后: {np.mean(stats['n_refined']):.2f}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
