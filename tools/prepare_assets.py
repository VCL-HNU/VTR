#!/usr/bin/env python3
"""Create run-local paths/config copies; reference existing weights without altering them."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def prepare(paths_file, required_models=()):
    (ROOT/'runtime').mkdir(parents=True,exist_ok=True)
    with (ROOT/'runtime/prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _prepare(paths_file, required_models)


def _prepare(paths_file, required_models=()):
    paths = json.loads(Path(paths_file).read_text())
    for key in ['pi0_base','pi0_tokenizer','pi0_libero_checkpoint','pi0_metaworld_checkpoint',
                'dp_libero_checkpoint','dp_metaworld_checkpoint','fastwam_checkpoint']:
        if not Path(paths[key]).is_absolute():
            paths[key]=str((Path(paths_file).resolve().parent/paths[key]).resolve())
    for key in required_models:
        if not Path(paths[key]).exists():
            raise FileNotFoundError(f'Missing {key}: {paths[key]}; see WEIGHTS.md')
    runtime = ROOT / 'runtime'
    (runtime/'unused_datasets').mkdir(parents=True,exist_ok=True)
    staged = runtime / 'assets'
    old_pi = '/mnt/disk/TaoKeyu/Π0'
    actual_pi = paths['pi0_root']

    def resolve(path):
        path = Path(path)
        for _ in range(20):
            if path.is_symlink():
                target = Path(os.readlink(path))
                if not target.is_absolute(): target = path.parent / target
                value = str(target)
                if value.startswith(old_pi + '/'): target = Path(actual_pi) / target.relative_to(old_pi)
                path = target
            elif path.is_file():
                return path.resolve(strict=True)
            else:
                raise FileNotFoundError(path)
        raise RuntimeError(f'Long symlink chain: {path}')

    def rewrite(value):
        if isinstance(value, dict):
            result={k:rewrite(v) for k,v in value.items()}
            if result.get('registry_name')=='tokenizer_processor':
                result['config']['tokenizer_name']=str(Path(paths['pi0_tokenizer']))
            return result
        if isinstance(value, list):return [rewrite(v) for v in value]
        if isinstance(value, str):
            if value == 'weights/paligemma_tokenizer':
                return str(Path(paths['pi0_tokenizer']))
            # Frozen configs can refer to the prior package location after a move.
            for name in ['pi0_base','pi0_metaworld','pi0_libero']:
                suffix='/runtime/assets/'+name
                if suffix in value:
                    return str(staged/name)+value.split(suffix,1)[1]
            for name in [old_pi + '/checkpoints/pi0_base_metaworld_local', paths['pi0_base']]:
                if value == name:return str(staged/'pi0_base')
            if value.startswith(old_pi+'/tokenizer/paligemma') or value.startswith(actual_pi+'/tokenizer/paligemma'):
                return str(Path(paths['pi0_tokenizer'])) + value.split('/tokenizer/paligemma',1)[1]
            if value.startswith(old_pi+'/'):return str(Path(actual_pi)/Path(value).relative_to(old_pi))
        return value

    def link(source, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        source = resolve(source)
        if target.is_symlink():
            if target.resolve() == source:return
            target.unlink()
        elif target.exists():raise FileExistsError(target)
        target.symlink_to(source)

    def stage(source, target):
        source, target = Path(source), Path(target)
        target.mkdir(parents=True,exist_ok=True)
        for entry in source.iterdir():
            if entry.is_dir():continue
            if entry.suffix=='.json':
                value=rewrite(json.loads(resolve(entry).read_text()))
                if entry.name=='adapter_config.json':value['base_model_name_or_path']=str(staged/'pi0_base')
                write(target/entry.name,value)
            elif entry.name!='README.md':link(entry,target/entry.name)
        return str(target)

    ready = dict(paths)
    for key, name in [('pi0_base','pi0_base'), ('pi0_metaworld_checkpoint','pi0_metaworld'),
                      ('pi0_libero_checkpoint','pi0_libero')]:
        if Path(paths[key]).is_dir():
            ready[key] = stage(paths[key], staged/name)
    for name in ['dp_libero','dp_metaworld']:
        target=staged/name/'checkpoints/latest.ckpt'
        if Path(paths[name+'_checkpoint']).is_file():
            link(paths[name+'_checkpoint'],target)
            ready[name+'_checkpoint']=str(target)
    if (staged/'dp_metaworld').is_dir():
        shutil.copy2(ROOT/'assets/task_descriptions.json',staged/'dp_metaworld/task_descriptions.json')
    for name in ['libero_dp','libero_pi0','libero_fastwam']:
        lib=ROOT/'code'/name/'libero/libero'
        # Both LIBERO variants also use a package-relative assets directory.
        # A relative in-bundle link keeps meshes shared and works after relocation.
        local_assets=lib/'assets'
        if not local_assets.exists():
            local_assets.symlink_to(os.path.relpath(ROOT/'assets/libero_assets',lib),target_is_directory=True)
        directory=runtime/name
        directory.mkdir(parents=True,exist_ok=True)
        config={'benchmark_root':str(lib),'bddl_files':str(lib/'bddl_files'),
                'init_states':str(lib/'init_files'),'assets':str(ROOT/'assets/libero_assets'),
                'datasets':str(runtime/'unused_datasets')}
        # JSON is also valid YAML, read by LIBERO's PyYAML loader.
        write(directory/'config.yaml',config)
    ready['paths_file']=str(Path(paths_file).resolve())
    write(runtime/'paths.json',ready)
    print('Prepared local configuration copies and weight links:',runtime/'paths.json')
    return ready


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paths',type=Path,default=ROOT/'paths.local.json')
    prepare(parser.parse_args().paths)
