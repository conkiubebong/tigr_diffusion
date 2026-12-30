# tigr_diffusion

Sampling for latent diffusion models in pure Tigr. It does not run the model: give it the noise
predictions (for example from `tigr_onnxruntime`).

- Seeded noise identical to `torch.Generator().manual_seed(seed)` on the CPU.
- DPM++ 2M, Euler, Euler ancestral and DDIM, matching `diffusers` 0.35.2.
- Karras sigmas, epsilon / v / sample prediction, three timestep spacings, image to image.
- Classifier-free guidance, VAE planes to RGB and back.

## Install

```
daomai install tigr_diffusion
```

Tested with DaoMai 0.2.69 on Windows x64.

## Quick start

```python
from diffusion import Generator, Scheduler, SchedulerConfig, guide

config: SchedulerConfig = SchedulerConfig()      # Stable Diffusion 1.5
config.karras = True
scheduler: Scheduler = Scheduler("dpmpp_2m", 25, config)
gen: Generator = Generator(7)
latents: list[float] = scheduler.initial_noise(gen.randn(4 * 64 * 64))
for i in range(scheduler.steps):
    model_input: list[float] = scheduler.scale_input(latents)
    both: list[float] = my_unet(model_input, scheduler.timesteps[i])   # unconditional, then conditional
    latents = scheduler.step(guide(both, 7.0), latents, gen)
```

See [the API](diffusion/docs/README.md).

## Test

```
daomai run --path <repo> --mem-stats tests/test_diffusion.tg <repo>/tests/data/golden.txt
```

## Licence

MIT OR Apache-2.0, at your option: `diffusion/LICENSE-MIT` and `diffusion/LICENSE-APACHE`. Upstream sources
and their notices (diffusers, PyTorch, MT19937): `diffusion/LICENSE-UPSTREAM`.

No model is included. Model weights and the pictures made with them are subject to the model's own terms
(for example CreativeML OpenRAIL-M for Stable Diffusion 1.5), not to this module's licence.
