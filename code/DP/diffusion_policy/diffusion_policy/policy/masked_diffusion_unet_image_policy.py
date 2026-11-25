"""Global-conditioned DP with loss only on real (non-padding) action labels."""
import torch
import torch.nn.functional as F
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy


def masked_action_mse(prediction, target, valid_mask):
    assert prediction.shape == target.shape
    assert valid_mask.shape == prediction.shape[:2]
    weights = valid_mask.to(prediction.dtype).unsqueeze(-1)
    denominator = weights.sum(dim=(1,2))*prediction.shape[-1]
    if not bool((denominator > 0).all()):
        raise ValueError('Empty valid-action window')
    error = F.mse_loss(prediction, target, reduction='none')
    return ((error*weights).sum(dim=(1,2))/denominator).mean()


class MaskedDiffusionUnetImagePolicy(DiffusionUnetImagePolicy):
    def compute_loss(self, batch):
        if not self.obs_as_global_cond:
            raise ValueError('Masked MT50 policy requires global observation conditioning')
        obs = self.normalizer.normalize(batch['obs'])
        actions = self.normalizer['action'].normalize(batch['action'])
        b = actions.shape[0]
        features = self.obs_encoder(dict_apply(
            obs, lambda x:x[:,:self.n_obs_steps].reshape(-1,*x.shape[2:])))
        global_cond = features.reshape(b,-1)
        noise = torch.randn_like(actions)
        timesteps = torch.randint(0,self.noise_scheduler.config.num_train_timesteps,
                                  (b,),device=actions.device).long()
        noisy = self.noise_scheduler.add_noise(actions,noise,timesteps)
        prediction = self.model(noisy,timesteps,global_cond=global_cond)
        kind = self.noise_scheduler.config.prediction_type
        if kind not in ('epsilon','sample'):
            raise ValueError(kind)
        target = noise if kind == 'epsilon' else actions
        return masked_action_mse(prediction,target,batch['valid_mask'])
