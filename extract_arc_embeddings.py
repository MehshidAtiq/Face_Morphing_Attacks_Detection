"""
Extract ElasticFace-Arc identity embeddings for MAD22 images, to be used as the
diffusion model's identity condition (the vector IDiff-Face conditions on).

Pipeline per image (mirrors the repo's own FR pipeline in
face_recognition_training/distribution.py):
  original image -> MTCNN 5-pt landmarks -> norm_crop to 112x112 (ArcFace template,
  createEvalDB=False, same as align_mad22.py) -> RGB, /255, Normalize(0.5,0.5)
  -> iresnet100 (ElasticFace-Arc weights) -> 512-d -> L2-normalize.

Output: a dict {relpath: float32[512]} saved with torch.save, keyed EXACTLY as
mad_detect.list_images keys images: "<Type>/<stem>.png". So the embedding for
MAD22/original_sorted/FaceMorpher/foo.jpg is stored under "FaceMorpher/foo.png",
matching MAD22/aligned_128/FaceMorpher/foo.png used by the detector.

Usage (in the `nfd` env):
  python extract_arc_embeddings.py --weights /path/to/ElasticFaceArc.pth
"""
import argparse
import os
import sys
from os.path import join as ojoin

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from facenet_pytorch import MTCNN

REPO = os.path.dirname(os.path.abspath(__file__))
# face_recognition_training first so `import utils` resolves to ITS utils package
# (iresnet.py needs utils.countFLOPS). The repo-root `utils` is a DIFFERENT package
# with the same name, so we load norm_crop from it by explicit file path below.
sys.path.insert(0, ojoin(REPO, "face_recognition_training"))
from backbones.iresnet import iresnet100          # noqa: E402

import importlib.util                              # noqa: E402
_spec = importlib.util.spec_from_file_location(
    "align_trans_repo", ojoin(REPO, "utils", "align_trans.py"))
_align = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_align)
norm_crop = _align.norm_crop

IMG_EXTS = (".jpg", ".jpeg", ".png")


def preprocess(warped_bgr):
    """112x112 BGR crop -> normalized RGB tensor [3,112,112] in [-1,1]."""
    rgb = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    return (t - 0.5) / 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_root", default=ojoin("MAD22", "original_sorted"))
    ap.add_argument("--weights", required=True,
                    help="ElasticFace-Arc iresnet100 state_dict (.pth)")
    ap.add_argument("--out", default=ojoin("MAD22", "arc_embeddings.pt"))
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = args.device
    mtcnn = MTCNN(select_largest=True, min_face_size=60, post_process=False, device=device)

    model = iresnet100(num_features=512, dropout=0.0)
    state = torch.load(args.weights, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"[load_state_dict] missing={len(missing)} unexpected={len(unexpected)}")
        print(f"  e.g. missing={missing[:4]} unexpected={unexpected[:4]}")
    model = model.to(device).eval()

    emb = {}
    n_fail = 0
    for type_dir in sorted(os.listdir(args.in_root)):
        in_dir = ojoin(args.in_root, type_dir)
        if not os.path.isdir(in_dir):
            continue
        names = sorted(f for f in os.listdir(in_dir) if f.lower().endswith(IMG_EXTS))

        batch, keys = [], []

        def flush():
            nonlocal batch, keys
            if not batch:
                return
            x = torch.stack(batch).to(device)
            with torch.no_grad():
                feats = F.normalize(model(x)).cpu().numpy().astype(np.float32)
            for k, v in zip(keys, feats):
                emb[k] = v
            batch, keys = [], []

        for name in tqdm(names, desc=type_dir):
            relpath = ojoin(type_dir, os.path.splitext(name)[0] + ".png")
            img_bgr = cv2.imread(ojoin(in_dir, name))
            if img_bgr is None:
                n_fail += 1
                continue
            _, _, landmarks = mtcnn.detect(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), landmarks=True)
            if landmarks is None or len(landmarks) == 0:
                # fallback: whole-image resize so no image is left without an embedding
                warped = cv2.resize(img_bgr, (112, 112), interpolation=cv2.INTER_AREA)
                n_fail += 1
            else:
                pts = np.array(landmarks[0], dtype=np.float64)
                warped = norm_crop(img_bgr, landmark=pts, image_size=112, createEvalDB=False)
            batch.append(preprocess(warped))
            keys.append(relpath)
            if len(batch) >= args.batch:
                flush()
        flush()

    torch.save(emb, args.out)
    print(f"\nwrote {len(emb)} embeddings to {args.out}  (detection fallbacks: {n_fail})")
    # sanity: norms should all be ~1.0
    sample = np.stack(list(emb.values())[:512])
    print(f"embedding dim={sample.shape[1]}  mean L2 norm={np.linalg.norm(sample, axis=1).mean():.4f}")


if __name__ == "__main__":
    main()
