"""MetaWorld v3 simulator in the existing PI0 environment; no model imports."""
import argparse
import socket
import traceback
import hashlib
import metaworld
import numpy as np
from PIL import Image
from metaworld_eval_bridge import receive, send


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fd', type=int, required=True)
    args = parser.parse_args()
    sock = socket.socket(fileno=args.fd)
    env = None
    current_task = None

    def observation(raw):
        # Match the existing LeRobot MetaWorld corner2 adapter. This corrects
        # the renderer orientation, NOT an extra flip of training data.
        image = np.ascontiguousarray(np.flip(env.render(), (0, 1)))
        image = np.asarray(Image.fromarray(image).resize((128,128), Image.Resampling.BILINEAR))
        return {'image': image, 'state': np.asarray(raw[:4], dtype=np.float32)}

    try:
        send(sock, {'ready': True, 'metaworld': metaworld.__file__})
        while True:
            request = receive(sock)
            if request['op'] == 'close':
                break
            if request['op'] == 'reset':
                name = request['task']
                paired = request.get('paired_initial_states', False)
                if paired:
                    effective_seed = int.from_bytes(hashlib.sha256(
                        f"{name}:{request['seed']}".encode()).digest()[:4], 'little')
                    np.random.seed(effective_seed)
                if name != current_task or paired:
                    if env is not None:
                        env.close()
                    benchmark = metaworld.MT1(name, seed=42)
                    env = benchmark.train_classes[name](render_mode='rgb_array', camera_name='corner2',
                                                        width=480, height=480)
                    env.set_task(benchmark.train_tasks[0])
                    env.model.cam_pos[2] = [0.75, 0.075, 0.7]
                    env.reset()
                    env._freeze_rand_vec = False
                    current_task = name
                if paired:
                    env.seed(effective_seed)
                    env.seeded_rand_vec = True
                raw, _ = env.reset(seed=request['seed'])
                first = observation(raw)
                response = {'observations': [first], 'max_steps': env.max_path_length}
                if paired:
                    fingerprint = hashlib.sha256()
                    for value in (env.data.qpos, env.data.qvel, env.data.act, env.data.mocap_pos,
                                  env.data.mocap_quat, env.model.body_pos, env.model.site_pos,
                                  env._target_pos, env._last_rand_vec, raw, first['image']):
                        array = np.asarray(value)
                        fingerprint.update(str(array.dtype).encode())
                        fingerprint.update(str(array.shape).encode())
                        fingerprint.update(array.tobytes())
                    response['initial_state_sha256'] = fingerprint.hexdigest()
                send(sock, response)
            elif request['op'] == 'step':
                actions = np.asarray(request['actions'], dtype=np.float32)
                if actions.ndim != 2 or actions.shape[1] != 4 or not np.isfinite(actions).all():
                    raise ValueError('Invalid actions')
                observations = []
                success = False
                done = False
                reward_sum = 0.0
                for i, action in enumerate(actions):
                    raw, reward, terminated, truncated, info = env.step(np.clip(action, -1, 1))
                    success = success or bool(info.get('success', False))
                    done = bool(terminated or truncated or success)
                    reward_sum += float(reward)
                    # Only the last two consecutive frames enter the next plan.
                    if i >= len(actions)-2 or done:
                        observations.append(observation(raw))
                    if done:
                        break
                send(sock, {'observations': observations[-2:], 'steps': i+1,
                            'success': success, 'done': done, 'reward_sum': reward_sum})
            else:
                raise ValueError('Unknown request')
    except EOFError:
        pass
    except Exception:
        send(sock, {'error': traceback.format_exc()})
        raise
    finally:
        if env is not None:
            env.close()
        sock.close()


if __name__ == '__main__':
    main()
