# Module map

| File | Content |
| --- | --- |
| `noise.tg` | MT19937 and the CPU `randn` of PyTorch |
| `schedulers.tg` | the four samplers, noise schedules, guidance |
| `images.tg` | VAE planes and 8-bit RGB |

No Tigr module dependencies.

## Sources

Behaviour follows `diffusers` 0.35.2 schedulers (Apache-2.0) and PyTorch's CPU generator
(`MT19937RNGEngine.h`, `DistributionTemplates`; BSD-3-Clause). Rewritten in Tigr.

Licence of this module: MIT OR Apache-2.0 (`LICENSE-MIT`, `LICENSE-APACHE`); see `LICENSE-UPSTREAM`.
