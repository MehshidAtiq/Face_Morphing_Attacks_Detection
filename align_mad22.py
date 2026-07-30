"""
Align MAD22 (SYN-MAD-2022) images to match the diffusion model's training
distribution: MTCNN 5-point landmarks -> norm_crop to 112x112 (same reference
template as the repo's own training-data alignment, createEvalDB=False)
-> resize to 128x128 (the DM's input size, cf. DM_CASIA_cpd25 train config).

Input : MAD22/original_sorted/<Type>/*.{jpg,png}
Output: MAD22/aligned_128/<Type>/<name>.png

Usage:  python align_mad22.py [--in_root MAD22/original_sorted] [--out_root MAD22/aligned_128]
"""
import argparse
import os
from os.path import join as ojoin

import cv2
import numpy as np
import torch
from tqdm import tqdm
from facenet_pytorch import MTCNN

from utils.align_trans import norm_crop

IMG_EXTS = (".jpg", ".jpeg", ".png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_root", default=ojoin("MAD22", "original_sorted"))
    ap.add_argument("--out_root", default=ojoin("MAD22", "aligned_128"))
    ap.add_argument("--image_size", type=int, default=128)
    ap.add_argument("--eval_db", action="store_true",
                    help="use the +8px-shifted eval reference template instead of the training one")
    args = ap.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    mtcnn = MTCNN(select_largest=True, min_face_size=60, post_process=False, device=device)

    failed = {}
    for type_dir in sorted(os.listdir(args.in_root)):
        in_dir = ojoin(args.in_root, type_dir)
        if not os.path.isdir(in_dir):
            continue
        out_dir = ojoin(args.out_root, type_dir)
        os.makedirs(out_dir, exist_ok=True)
        failed[type_dir] = []

        names = sorted(f for f in os.listdir(in_dir) if f.lower().endswith(IMG_EXTS))
        for name in tqdm(names, desc=type_dir):
            out_path = ojoin(out_dir, os.path.splitext(name)[0] + ".png")
            if os.path.isfile(out_path):
                continue

            img_bgr = cv2.imread(ojoin(in_dir, name))
            if img_bgr is None:
                failed[type_dir].append(name)
                continue

            # detect on RGB (what MTCNN was trained on)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            _, _, landmarks = mtcnn.detect(img_rgb, landmarks=True)
            if landmarks is None or len(landmarks) == 0:
                failed[type_dir].append(name)
                continue

            pts = np.array(landmarks[0], dtype=np.float64)
            warped = norm_crop(img_bgr, landmark=pts, image_size=112, createEvalDB=args.eval_db)
            warped = cv2.resize(warped, (args.image_size, args.image_size), interpolation=cv2.INTER_LINEAR)
            cv2.imwrite(out_path, warped)

    print("\n=== alignment summary ===")
    for type_dir, misses in failed.items():
        n_out = len(os.listdir(ojoin(args.out_root, type_dir)))
        print(f"{type_dir:12s} aligned={n_out:5d}  failed={len(misses)}")
        for m in misses:
            print(f"    no face: {m}")


if __name__ == "__main__":
    main()
