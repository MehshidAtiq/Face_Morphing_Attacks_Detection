"""
Diffusion-based Morphing Attack Detection on MAD22 (SYN-MAD-2022).

Method (cf. Ivanovska & Struc, "Face Morphing Attack Detection with Denoising
Diffusion Probabilistic Models", 2023): the diffusion model DM_CASIA_cpd25 was
trained on bona fide faces only (CASIA-WebFace). A test image is VQ-encoded,
noised to timestep t*, DDIM-denoised back to t=0 with an ElasticFace-Arc identity embedding as context, and scored by reconstruction error. Morphs are
expected to behave as out-of-distribution -> larger error.

Pipeline per image:
  aligned 128x128 -> [-1,1] -> VQ-encode z (3x32x32)
  -> z_t = sqrt(a_bar[t*]) z + sqrt(1-a_bar[t*]) eps      (shared fixed eps)
  -> DDIM denoise t* -> 0 (repo's exact update rule, identity context)
  -> z0_hat -> scores:
       latent_mse = ||z0_hat - z||^2 / numel
       pixel_mse  = ||decode(z0_hat) - x||^2 / numel
  (phase 1 also stores ae_mse = ||decode(z) - x||^2 / numel, a pure-AE baseline)

Outputs one CSV per t* under --out_dir:
  scores_t{t}.csv: relpath,folder,latent_mse,pixel_mse
plus ae_scores.csv: relpath,folder,ae_mse

Usage:
  python mad_detect_identity.py --t_stars 50 --batch 1   # small test
  python mad_detect_identity.py                         # full sweep
"""
import argparse
import csv
import os
from os.path import join as ojoin

import numpy as np
import torch
import torch.nn.functional as F
import omegaconf
from hydra.utils import instantiate
from tqdm import tqdm

from models.autoencoder.vqgan import VQEncoderInterface, VQDecoderInterface
from utils.iresnet import iresnet100

REPO = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- loading

def load_diffusion_model(ckpt_dir, device):
    train_cfg = omegaconf.OmegaConf.load(ojoin(ckpt_dir, ".hydra", "config.yaml"))
    model = instantiate(train_cfg.diffusion)
    state = torch.load(ojoin(ckpt_dir, "checkpoints", "ema_averaged_model.ckpt"),
                       map_location="cpu")
    model.load_state_dict(state)
    return model.to(device).eval()


def load_autoencoder(device):
    cfg = ojoin(REPO, "models", "autoencoder", "first_stage_config.yaml")
    enc = VQEncoderInterface(
        first_stage_config_path=cfg,
        encoder_state_dict_path=ojoin(REPO, "models", "autoencoder",
                                      "first_stage_encoder_state_dict.pt"))
    dec = VQDecoderInterface(
        first_stage_config_path=cfg,
        decoder_state_dict_path=ojoin(REPO, "models", "autoencoder",
                                      "first_stage_decoder_state_dict.pt"))
    return enc.to(device).eval(), dec.to(device).eval()



def load_elasticface(weights_path, device):
    """Load the ElasticFace-Arc IResNet-100 identity encoder."""
    model = iresnet100(num_features=512)
    state = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state)
    return model.to(device).eval()


def list_images(root):
    """-> list of (relpath, folder) for all pngs under root/<folder>/"""
    items = []
    for folder in sorted(os.listdir(root)):
        d = ojoin(root, folder)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if name.lower().endswith(".png"):
                items.append((ojoin(folder, name), folder))
    return items


def load_batch(root, relpaths, device):
    """pngs -> float tensor [B,3,128,128] in [-1,1] (RGB)"""
    import cv2
    imgs = []
    for rp in relpaths:
        bgr = cv2.imread(ojoin(root, rp))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        imgs.append(torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0)
    x = torch.stack(imgs).to(device)
    return x * 2 - 1

def load_batch(root, relpaths, device):
    """PNGs -> float tensor [B,3,128,128] in [-1,1] (RGB)."""
    import cv2

    imgs = []

    for rp in relpaths:
        image_path = ojoin(root, rp)
        bgr = cv2.imread(image_path)

        if bgr is None:
            raise RuntimeError(
                f"OpenCV could not read image: {image_path}"
            )

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        imgs.append(
            torch.from_numpy(rgb)
            .permute(2, 0, 1)
            .float()
            / 255.0
        )

    x = torch.stack(imgs).to(device)
    return x * 2 - 1


# ---------------------------------------------------------------- diffusion ops

@torch.no_grad()
def ddim_denoise_from(model, z_t, identity_context, t_star, skip):
    """DDIM denoise z_{t*} -> z0_hat using ElasticFace identity context."""
    x_t = z_t
    n = x_t.shape[0]
    for i in reversed(range(0, t_star + 1, skip)):
        t = torch.full((n,), i, device=x_t.device, dtype=torch.long)
        model_output = model.eps_model(x_t, t, identity_context, None)

        prev_timestep = i - skip
        alpha_prod_t = model.alpha_bars[i].item()
        alpha_prod_t_prev = model.alphas_prev[prev_timestep].item() if prev_timestep >= 0 else 1.0
        beta_prod_t = 1 - alpha_prod_t

        pred_original_sample = (x_t - beta_prod_t ** 0.5 * model_output) / alpha_prod_t ** 0.5
        model_output = (x_t - alpha_prod_t ** 0.5 * pred_original_sample) / beta_prod_t ** 0.5
        pred_sample_direction = (1 - alpha_prod_t_prev) ** 0.5 * model_output
        x_t = alpha_prod_t_prev ** 0.5 * pred_original_sample + pred_sample_direction
    return x_t


def per_image_mse(a, b):
    return ((a - b) ** 2).flatten(1).mean(dim=1)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aligned_root", default=ojoin("MAD22", "aligned_128"))
    ap.add_argument("--ckpt_dir", default=ojoin(REPO, "DM_CASIA_cpd25"))
    ap.add_argument("--out_dir", default=ojoin("MAD22", "mad_scores_identity"))
    ap.add_argument("--elasticface_weights",
                    default=ojoin(REPO, "utils", "295672backbone.pth"))
    ap.add_argument("--t_stars", default="50,100,150,250,400,600",
                    help="comma-separated noise depths (0..999)")
    ap.add_argument("--ddim_step", type=int, default=200,
                    help="DDIM steps for full schedule; skip = T // ddim_step")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_ae", action="store_true",
                    help="skip the AE-baseline scores (when another parallel worker writes them)")
    args = ap.parse_args()

    if torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print(f"Using device: {device}")
    os.makedirs(args.out_dir, exist_ok=True)

    model = load_diffusion_model(args.ckpt_dir, device)
    enc, dec = load_autoencoder(device)
    id_model = load_elasticface(args.elasticface_weights, device)
    skip = model.T // args.ddim_step
    # snap requested t* to the DDIM grid
    t_stars = sorted({(int(t) // skip) * skip for t in args.t_stars.split(",")})
    print(f"T={model.T} skip={skip} t*={t_stars}")

    items = list_images(args.aligned_root)
    print(f"{len(items)} images under {args.aligned_root}")

    # shared fixed noise -> identical corruption for every image
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    eps_single = torch.randn(1, 3, 32, 32, generator=g).to(device)

    # ---- phase 1: encode everything once, cache latents; AE-baseline scores
    latents = torch.empty(len(items), 3, 32, 32)
    identity_contexts = torch.empty(len(items), 512)
    ae_rows = []
    with torch.no_grad():
        for s in tqdm(range(0, len(items), args.batch), desc="encode"):
            chunk = items[s:s + args.batch]
            x = load_batch(args.aligned_root, [rp for rp, _ in chunk], device)
            z = enc(x)

            # ElasticFace expects 112x112 RGB tensors in [-1, 1].
            id_input = F.interpolate(
                x, size=(112, 112), mode="bilinear", align_corners=False
            )
            identity_context = id_model(id_input)
            identity_context = F.normalize(identity_context, p=2, dim=1)

            latents[s:s + len(chunk)] = z.cpu()
            identity_contexts[s:s + len(chunk)] = identity_context.cpu()
            if not args.no_ae:
                ae_mse = per_image_mse(dec(z), x).cpu().numpy()
                ae_rows += [(rp, fold, float(m)) for (rp, fold), m in zip(chunk, ae_mse)]

    if not args.no_ae:
        with open(ojoin(args.out_dir, "ae_scores.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["relpath", "folder", "ae_mse"])
            w.writerows(ae_rows)

    # ---- phase 2: per t*, noise -> DDIM denoise -> scores
    for t_star in t_stars:
        sa = model.sqrt_alpha_bars[t_star].item()
        s1a = model.sqrt_one_minus_alpha_bars[t_star].item()
        rows = []
        with torch.no_grad():
            for s in tqdm(range(0, len(items), args.batch), desc=f"t*={t_star}"):
                chunk = items[s:s + args.batch]
                z = latents[s:s + len(chunk)].to(device)
                identity_context = identity_contexts[s:s + len(chunk)].to(device)
                x = load_batch(args.aligned_root, [rp for rp, _ in chunk], device)

                eps = eps_single.expand(z.shape[0], -1, -1, -1)
                z_t = sa * z + s1a * eps
                z0_hat = ddim_denoise_from(
                    model, z_t, identity_context, t_star, skip
                )

                lat_mse = per_image_mse(z0_hat, z).cpu().numpy()
                pix_mse = per_image_mse(dec(z0_hat), x).cpu().numpy()
                rows += [(rp, fold, float(l), float(p))
                         for (rp, fold), l, p in zip(chunk, lat_mse, pix_mse)]

        out_csv = ojoin(args.out_dir, f"scores_t{t_star}.csv")
        with open(out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["relpath", "folder", "latent_mse", "pixel_mse"])
            w.writerows(rows)
        print(f"wrote {out_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
