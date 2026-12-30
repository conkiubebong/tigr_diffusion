# API of `diffusion`

- [Noise](#noise)
- [Schedulers](#schedulers)
- [Images](#images)

## Example

```python
from diffusion import Generator, Scheduler

scheduler: Scheduler = Scheduler("euler", 4)
gen: Generator = Generator(7)
latents: list[float] = scheduler.initial_noise(gen.randn(16))
for i in range(scheduler.steps):
    seen: list[float] = scheduler.scale_input(latents)
    latents = scheduler.step(seen, latents, gen)     # a model would predict the noise from `seen`
print(len(latents), len(scheduler.timesteps))     # 16 4
```

## Noise

`Generator(seed)`: `next_u32()`, `uniform()`, `randn(count)` (count >= 16). `randn(seed, count)`.

## Schedulers

`SchedulerConfig` fields (defaults: Stable Diffusion 1.5): `train_steps`, `beta_start`, `beta_end`,
`beta_schedule`, `prediction`, `spacing`, `steps_offset`, `karras`.

`Scheduler(kind, steps, config=None)`, `kind` = `dpmpp_2m`, `euler`, `euler_a` or `ddim`.

| Member | Meaning |
| --- | --- |
| `timesteps`, `sigmas`, `init_noise_sigma` | the schedule; `timesteps` are floats |
| `initial_noise(noise)` | start sample for text to image |
| `set_start(index)`, `add_noise(clean, noise)` | image to image |
| `scale_input(sample)` | model input of the current step |
| `step(output, sample, generator=None)` | next sample; `euler_a` needs the generator |

`alphas_cumprod(config)`, `guide(both, scale)`.

Not covered: thresholding, clip_sample, DDIM eta > 0, other solver orders.

## Images

`rgb_from_chw(planes, width, height)`, `chw_from_rgb(samples, width, height)`, `LATENT_SCALE`.
