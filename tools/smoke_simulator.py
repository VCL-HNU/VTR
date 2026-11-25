#!/usr/bin/env python3
"""One reset/render/step, independent of policy weights or full benchmark success."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metaworld',action='store_true')
    args=parser.parse_args()
    from runtime_support import local_simulator_log
    local_simulator_log(ROOT/'runtime/simulator_check')
    import numpy as np
    if args.metaworld:
        import metaworld
        benchmark=metaworld.MT1('reach-v3',seed=42)
        env=benchmark.train_classes['reach-v3'](render_mode='rgb_array',camera_name='corner2',width=128,height=128)
        try:
            env.set_task(benchmark.train_tasks[0]);obs,_=env.reset(seed=1000)
            image=env.render();env.step(np.zeros(4,dtype=np.float32))
            assert image.shape==(128,128,3) and np.isfinite(obs).all()
            print(json.dumps({'simulator':'metaworld','reset_render_step':'PASS','image_shape':image.shape}))
        finally:env.close()
    else:
        import torch
        from libero.libero import benchmark,get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        suite=benchmark.get_benchmark_dict()['libero_spatial']()
        task=suite.get_task(0)
        env=OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file),
                              camera_heights=128,camera_widths=128,render_gpu_device_id=-1)
        try:
            env.seed(7);env.reset();env.set_init_state(suite.get_task_init_states(0)[0])
            obs,_,_,_=env.step(np.array([0.]*6+[-1.],dtype=np.float32))
            assert obs['agentview_image'].shape==(128,128,3)
            assert np.isfinite(obs['robot0_eef_pos']).all()
            print(json.dumps({'simulator':'libero','reset_render_step':'PASS','image_shape':obs['agentview_image'].shape}))
        finally:env.close()


if __name__=='__main__':main()
