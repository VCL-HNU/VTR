"""Run LeRobot eval with the checkpoint's bundled original Wan components."""

import torch
from safetensors.torch import load_model

from lerobot.policies.fastwam import modeling_fastwam
from lerobot.policies.fastwam.wan.modular import FastWAM
from lerobot.policies.utils import log_model_loading_keys

from local_wan import build_local_tokenizer, load_local_text_encoder, load_local_vae

modeling_fastwam.load_pretrained_wan_vae = load_local_vae
modeling_fastwam.load_pretrained_wan_text_encoder = load_local_text_encoder
modeling_fastwam.build_wan_tokenizer = build_local_tokenizer


def _apply_with_cpu_text(self, fn, *args, **kwargs):
    # The VAE follows the policy to GPU; the unregistered, frozen text encoder
    # stays on CPU so the model fits alongside other users of physical GPU 3.
    torch.nn.Module._apply(self, fn, *args, **kwargs)
    self.vae._apply(fn)
    return self


@torch.no_grad()
def _encode_prompt_with_cpu_text(self, prompt):
    if self.text_encoder is None or self.tokenizer is None:
        raise ValueError("FastWAM text encoder and tokenizer are required for this checkpoint")
    prompts = (prompt,) if isinstance(prompt, str) else tuple(prompt)
    cache = self.__dict__.setdefault("_local_prompt_cache", {})
    if prompts not in cache:
        ids, mask = self.tokenizer(prompts, return_mask=True, add_special_tokens=True)
        mask = mask.to(dtype=torch.bool)
        embeddings = self.text_encoder(ids, mask)
        seq_lens = mask.sum(dim=1)
        for index, length in enumerate(seq_lens):
            embeddings[index, int(length) :] = 0
        # FastWAM attends over the fixed-length, zero-padded context.
        cache[prompts] = (
            embeddings.to(device=self.device),
            torch.ones_like(mask, device=self.device),
        )
    return cache[prompts]


@classmethod
def _load_weights_from_cpu(cls, model, model_file, map_location, strict):
    del cls, map_location
    # The regular LeRobot loader stages the entire 12 GB checkpoint on CUDA,
    # doubling peak memory. load_model copies CPU tensors into GPU parameters.
    missing, unexpected = load_model(model, model_file, strict=strict, device="cpu")
    log_model_loading_keys(missing, unexpected)
    return model


FastWAM._apply = _apply_with_cpu_text
FastWAM.encode_prompt = _encode_prompt_with_cpu_text
modeling_fastwam.FastWAMPolicy._load_as_safetensor = _load_weights_from_cpu

from lerobot.scripts.lerobot_eval import eval_main  # noqa: E402

if __name__ == "__main__":
    eval_main()
