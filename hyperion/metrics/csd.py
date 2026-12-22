"""
Hyperion Metric: Contrastive Style Descriptor (CSD)
===================================================
Wrapper for the Contrastive Style Descriptor (Somepalli et al., 2024)
used as the primary quantitative style fidelity metric in:
"Bridging the Training Gap with Hyperion: A Training-Free Style Transfer Method on Diffusion Transformers" (IEEE TPAMI)
"""

import importlib.util
from pathlib import Path
from typing import Any, Optional, Union
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

# Standard CLIP normalization constants used by CSD
_CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
_CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


def preprocess_for_csd(
    img_or_path: Union[str, Image.Image, torch.Tensor],
    device: str = "cuda",
) -> torch.Tensor:
    """
    Preprocesses an input image to CSD normalized tensor [1, 3, 224, 224].
    """
    mean = torch.tensor(_CLIP_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(_CLIP_STD, device=device).view(1, 3, 1, 1)

    if isinstance(img_or_path, torch.Tensor):
        t = img_or_path.to(device)
        if t.dim() == 3:
            t = t.unsqueeze(0)
        t = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)
        return (t - mean.to(t.dtype)) / std.to(t.dtype)

    if isinstance(img_or_path, str):
        pil_img = Image.open(img_or_path).convert("RGB")
    elif isinstance(img_or_path, Image.Image):
        pil_img = img_or_path.convert("RGB")
    else:
        raise TypeError(f"Unsupported image type: {type(img_or_path)}")

    pil_img = pil_img.resize((224, 224), Image.Resampling.BILINEAR)
    t = transforms.ToTensor()(pil_img).unsqueeze(0).to(device)
    return (t - mean) / std


def load_csd_model(
    checkpoint_or_model: Union[str, torch.nn.Module, Any],
    device: str = "cuda",
) -> torch.nn.Module:
    """
    Loads and prepares a CSD model for evaluation from module or checkpoint path.
    """
    if isinstance(checkpoint_or_model, torch.nn.Module):
        return checkpoint_or_model.to(device).eval()
    if isinstance(checkpoint_or_model, dict):
        ck = checkpoint_or_model
    elif isinstance(checkpoint_or_model, (str, bytes)) or hasattr(checkpoint_or_model, "__fspath__"):
        ck = torch.load(checkpoint_or_model, map_location=device, weights_only=False)
    else:
        ck = checkpoint_or_model

    if isinstance(ck, torch.nn.Module):
        return ck.to(device).eval()
    if isinstance(ck, dict) and "model" in ck and isinstance(ck["model"], torch.nn.Module):
        return ck["model"].to(device).eval()

    raise TypeError(
        f"Unsupported CSD checkpoint structure ({type(ck)}). "
        "Expected torch.nn.Module or dict containing 'model'."
    )


def load_csd_from_repo(
    repo_dir: Union[str, Path],
    checkpoint_path: Optional[Union[str, Path]] = None,
    clip_weights: Optional[Union[str, Path]] = None,
    device: str = "cuda",
) -> torch.nn.Module:
    """
    Loads the CSD-CLIP checkpoint released at https://github.com/haofanwang/CSD_Score.

    The released checkpoint stores ``{"model_state_dict": ...}`` instead of a ready
    ``torch.nn.Module``, so the repository's ``CSD_CLIP`` definition is imported from
    its own ``model.py``. Download ``ViT-L-14.pt`` and ``checkpoint.pth`` into
    ``<repo_dir>/models/`` as described in that repository's README.

    Args:
        repo_dir: Checkout of haofanwang/CSD_Score.
        checkpoint_path: Path to ``checkpoint.pth``
            (default: ``<repo_dir>/models/checkpoint.pth``).
        clip_weights: Path to ``ViT-L-14.pt``
            (default: ``<repo_dir>/models/ViT-L-14.pt``).
        device: Device for the returned model.

    Returns:
        CSD_CLIP model in eval mode on ``device``.
    """
    repo = Path(repo_dir)
    model_file = repo / "model.py"
    if not model_file.exists():
        raise FileNotFoundError(f"CSD_Score model.py not found under {repo}")

    checkpoint = Path(checkpoint_path) if checkpoint_path else repo / "models" / "checkpoint.pth"
    weights = Path(clip_weights) if clip_weights else repo / "models" / "ViT-L-14.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"CSD checkpoint not found: {checkpoint}")
    if not weights.exists():
        raise FileNotFoundError(f"CLIP ViT-L-14 weights not found: {weights}")

    spec = importlib.util.spec_from_file_location("hyperion_csd_score_model", model_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import CSD_Score model from {model_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    checkpoint_data = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    if isinstance(checkpoint_data, dict) and isinstance(checkpoint_data.get("model"), torch.nn.Module):
        return checkpoint_data["model"].to(device).eval()

    model = module.CSD_CLIP("vit_large", "default", model_path=str(weights))
    if isinstance(checkpoint_data, dict) and "model_state_dict" in checkpoint_data:
        state_dict = module.convert_state_dict(checkpoint_data["model_state_dict"])
    else:
        state_dict = module.convert_state_dict(checkpoint_data)
    model.load_state_dict(state_dict, strict=False)
    return model.to(device).eval()



def compute_csd_similarity(
    csd_model: torch.nn.Module,
    output_image: Union[str, Image.Image, torch.Tensor],
    style_image: Union[str, Image.Image, torch.Tensor],
    device: Optional[str] = None,
) -> float:
    """
    Computes CSD style embedding cosine similarity between output and style reference.

    Args:
        csd_model: Loaded CSD_CLIP model.
        output_image: Generated image (path, PIL Image, or tensor).
        style_image: Style reference image.
        device: Device to run evaluation on (defaults to csd_model device).

    Returns:
        CSD cosine similarity score (float in [-1, 1]). Higher is better.
    """
    if device is None:
        device = next(csd_model.parameters()).device

    t_out = preprocess_for_csd(output_image, device=device)
    t_sty = preprocess_for_csd(style_image, device=device)

    with torch.no_grad():
        # CSD model forward returns (content_feat, _, style_feat)
        _, _, s_out = csd_model(t_out.float())
        _, _, s_sty = csd_model(t_sty.float())

        s_out_norm = F.normalize(s_out, dim=-1)
        s_sty_norm = F.normalize(s_sty, dim=-1)
        score = (s_out_norm * s_sty_norm).sum(dim=-1).item()

    return float(score)
