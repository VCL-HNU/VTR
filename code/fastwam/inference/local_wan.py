"""Load the original Wan sidecars bundled with the released LIBERO checkpoint."""

from pathlib import Path

import torch
from safetensors.torch import load_file

from fastwam.models.wan22.wan_video_text_encoder import (
    HuggingfaceTokenizer,
    WanTextEncoder as OriginalWanTextEncoder,
)
from fastwam.models.wan22.wan_video_vae import WanVideoVAE38 as OriginalWanVAE


CHECKPOINT = Path("/mnt/disk/TaoKeyu/fastwam_inference/checkpoint")


def _load_original(
    module_cls, weight_path: Path, prefix: str = "", *, meta_init: bool = True
) -> torch.nn.Module:
    if meta_init:
        with torch.device("meta"):
            module = module_cls()
    else:
        # WanVideoVAE38 has two non-persistent normalization buffers that are
        # absent from its safetensors file. Its constructor must create them.
        module = module_cls()
    state = load_file(str(weight_path), device="cpu")
    if prefix:
        state = {prefix + key: value for key, value in state.items()}
    module.load_state_dict(state, strict=True, assign=True)
    return module.eval().requires_grad_(False)


class LocalWanVAE(torch.nn.Module):
    upsampling_factor = 16
    temporal_downsample_factor = 4
    z_dim = 48

    def __init__(self, *, dtype: torch.dtype, device: str) -> None:
        super().__init__()
        self.original = _load_original(
            OriginalWanVAE,
            CHECKPOINT / "Wan2.2_VAE.safetensors",
            prefix="model.",
            meta_init=False,
        ).to(device=device, dtype=dtype)

    def encode(self, videos, device=None, tiled=False, tile_size=None, tile_stride=None):
        if tiled:
            raise NotImplementedError("Tiled VAE encoding is not supported by the local Wan adapter")
        if isinstance(videos, (list, tuple)):
            videos = torch.stack(list(videos))
        param = next(self.original.parameters())
        return self.original.model.encode(
            videos.to(device=param.device, dtype=param.dtype), self.original.scale
        )

    def decode(self, latents, device=None, tiled=False, tile_size=None, tile_stride=None):
        if tiled:
            raise NotImplementedError("Tiled VAE decoding is not supported by the local Wan adapter")
        param = next(self.original.parameters())
        return self.original.model.decode(
            latents.to(device=param.device, dtype=param.dtype), self.original.scale
        )


def load_local_vae(*, torch_dtype: torch.dtype, device: str) -> LocalWanVAE:
    return LocalWanVAE(dtype=torch_dtype, device=device)


def load_local_text_encoder(*, model_id: str, torch_dtype: torch.dtype, device: str):
    del model_id, device
    # Keep the frozen 11 GB UMT5 encoder on CPU. The evaluation adapter caches
    # one prompt embedding per task and moves only that small embedding to GPU.
    return _load_original(
        OriginalWanTextEncoder, CHECKPOINT / "models_t5_umt5-xxl-enc-bf16.safetensors"
    ).to(device="cpu", dtype=torch_dtype)


def build_local_tokenizer(*, model_id: str, tokenizer_max_len: int):
    del model_id
    return HuggingfaceTokenizer(
        name=str(CHECKPOINT / "google" / "umt5-xxl"),
        seq_len=tokenizer_max_len,
        clean="whitespace",
    )
