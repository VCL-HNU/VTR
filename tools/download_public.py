#!/usr/bin/env python3
"""Download a pinned public model/dataset explicitly; never invoked by evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
ASSETS = {
    'libero_hdf5': ('dataset', 'yifengzhu-hf/LIBERO-datasets', 'f13aa24a3da8c43c7225569f28c562979fa0e35a', 'datasets/libero_hdf5'),
    'pi0_libero': ('model', 'lerobot/pi0_libero_finetuned_v044', '45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f', 'weights/pi0_libero'),
    'pi0_base': ('model', 'lerobot/pi0_base', '6e245399ad403ccf02b8112b73cfdc2633068f38', 'weights/pi0_base'),
    'pi0_libero_parent': ('model', 'pepijn223/pi0_libero_finetuned_extra', '20a76275c928421b26d3af9621e1a797e0f6a1f0', 'weights/pi0_libero_parent'),
    'fastwam': ('model', 'ZibinDong/fastwam_libero_uncond_2cam224', 'a784645f9ce367ba6953dd20a7a7f0310c85747c', 'weights/fastwam'),
    'tokenizer': ('model', 'google/paligemma-3b-pt-224', 'main', 'weights/paligemma_tokenizer'),
    'libero': ('dataset', 'HuggingFaceVLA/libero', '86958911c0f959db2bbbdb107eb3e17c5f9c798e', 'datasets/libero_lerobot'),
    'metaworld': ('dataset', 'lerobot/metaworld_mt50', 'b46a1c185a2368660650a82ac5a5083a56722f48', 'datasets/metaworld'),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('asset', choices=ASSETS)
    p.add_argument('--output', type=Path)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    kind, repo, revision, default = ASSETS[args.asset]
    output = (args.output or ROOT/default).resolve()
    print(json.dumps({'repo_type': kind, 'repo_id': repo, 'revision': revision,
                      'output': str(output)}, indent=2))
    if args.dry_run:
        return
    from huggingface_hub import snapshot_download
    # No full PaliGemma VLM download is needed for its tokenizer.
    allow = ['tokenizer*', 'special_tokens_map.json', '*.model'] if args.asset == 'tokenizer' else None
    if args.asset == 'libero_hdf5':
        allow = ['libero_spatial/**', 'libero_object/**', 'libero_goal/**', 'libero_10/**']
    snapshot_download(repo_id=repo, repo_type=kind, revision=revision, local_dir=output, allow_patterns=allow)
    metadata = ROOT/'configs/pretrained'/args.asset
    if metadata.is_dir():
        # Keep archived interface/processor metadata with unchanged public tensors.
        # MetaWorld's 4D interface comes from its training/adapter config; the base stays padded to 32D.
        for file in metadata.glob('*.json'):
            shutil.copy2(file, output/file.name)
    # JSON paths/format may differ from the archived metadata; verify tensor bytes independently.
    if args.asset in {'pi0_libero', 'pi0_base', 'fastwam'}:
        prefix = 'weights/'+args.asset+'/'
        for line in (ROOT/'WEIGHTS.sha256').read_text().splitlines():
            expected, name = line.split('  ', 1)
            if not name.startswith(prefix) or not name.endswith('.safetensors'):
                continue
            file = output/name[len(prefix):]
            digest = hashlib.sha256()
            with file.open('rb') as f:
                for block in iter(lambda: f.read(8*1024*1024), b''):
                    digest.update(block)
            if digest.hexdigest() != expected:
                raise ValueError('Downloaded tensor differs from original experiment: '+str(file))
            print('SHA-256 verified:', file.name, flush=True)
    print('Downloaded:', output)


if __name__ == '__main__':
    main()
