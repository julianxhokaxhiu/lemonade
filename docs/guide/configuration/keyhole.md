# Keyhole Backend Options

Lemonade integrates [Keyhole](https://github.com/iTroy0/Keyhole), a Vulkan
inference engine for mixture-of-experts models. The experimental
`keyhole:vulkan` backend supports Windows and Linux x86-64.

## Install and models

Install the backend before listing Keyhole models:

```bash
lemonade backends install keyhole:vulkan
lemonade list
```

The catalog includes NemoChonk-Nano-95B-A7B and uncensored Qwen4-35B-A3B
variants, in addition to the existing models. Keyhole selects per-expert RAM
storage automatically when appropriate for the model and hardware. It can
also reuse compatible model files found in other applications' caches.

Keyhole manages its own model downloads in Lemonade's cache. Its JSON progress
includes all model and companion files, including files already present and
resumed downloads. Lemonade's model update checks do not check
Keyhole-managed files.

Streaming chat reports token usage and measured timing; non-streaming chat
reports usage, but Keyhole does not provide timing.

## Automatic GPU tuning

Before starting a supported model, Lemonade uses Keyhole's GPU tuning to find
faster kernel settings. The first tune can take several minutes. Keyhole's
saved results are reused for compatible models, and an unverified result is
re-checked with `--check` rather than a full tune. Models that Keyhole cannot
tune, and models whose tune state is `built-in`, are skipped. Lemonade inspects
the state before startup using the same rule Keyhole reports in `/health`.

After startup, Lemonade logs `Running model <name>: engine-reported tune state
= <state>` from the running engine's `/v1/models` response, not the autotune
inspection. `tuned` means saved kernel shapes were selected; `checked` means
the defaults were verified best; `built-in` uses Keyhole's built-in settings.
`none` and `unverified` do not use a verified saved tune. Explicit kernel-shape
overrides can replace parts of a tune; Keyhole's startup lines report those.

An engine failure or inconclusive tune is remembered for that model, GPU and
reported driver, so it is not repeated on every load. A Keyhole release or
model file change also permits another attempt. To retry all models, select
**Retune** on the Keyhole backend card.
This unloads Keyhole models and clears both the remembered attempts and all
saved Keyhole tunes, including tunes shared with standalone Keyhole. Models
are tuned again when next loaded. Use this after a Linux driver update, which
Keyhole may not detect automatically. The button is disabled when there is
no tuning state to reset.

Tuning needs the GPU to itself: stop other inference and GPU-heavy work first,
otherwise measurement noise can leave a tune inconclusive. Keyhole checks its
own rig and engine, but cannot exclude unrelated GPU work. Lemonade defers
automatic tuning if another Lemonade GPU model is loaded, without unloading it.
After unloading other GPU models, unload and reload the Keyhole model to retry.
This check cannot detect desktop activity, external GPU workloads, or models
whose device is not reported as GPU.

If tuning fails or Keyhole refuses it (for example, on battery or while the
rig is busy), Lemonade logs a warning and starts the model using its existing
settings. Refusals and requested cancellations are not remembered, so a later
load can try again. Set `LEMONADE_KEYHOLE_AUTO_TUNE=0` in the server environment to
disable automatic tuning; Keyhole can still use previously saved results.

## Memory and context

By default, Keyhole selects VRAM and RAM budgets and streams remaining experts
from storage. On Windows, Keyhole uses the engine's GPU detection to choose
hardware-aware defaults, including on systems with multiple GPUs. Automatic
context uses Keyhole's hardware-aware default, at most
131,072 tokens unless a Keyhole setting overrides it. An explicit `--ctx-size`
can reach the model's Keyhole-reported limit, up to 524,288 tokens for Qwen4,
subject to available hardware.

## Engine arguments

Use `--keyhole-args` to pass engine `serve` tuning options, for example:

```bash
lemonade load Qwen4-35B-A3B-UD-IQ4_XS-Keyhole --keyhole-args "--ram-gb 16 --batch 512"
```

The corresponding recipe option is `keyhole_args`. Supported options are
`--ram-gb`, `--vram-gb`, `--batch`, `--moves`, `--trades`, `--still`,
`--no-wait`, `--wanted`, `--stand`, `--wait-heaviest`, `--wait-share`,
`--head`, `--mtp`, `--no-mtp`, `--draft`, `--sure`, `--vision`,
`--picture-tokens`, `--ple`, `--shed`, `--shed-whole` and
`--shed-whole-tokens`. Keyhole validates their values. Lemonade also accepts
`--presence-penalty`, `--repetition-penalty` and `--drop-old-thinking` for
Keyhole's reply defaults.

`--faster-reading` opts into experimental 16-bit prompt processing for
Qwen4-35B-A3B and NemoChonk-Nano on supported AMD GPUs. It is off by default
and is not bit-exact. Lemonade manages the model, context, port and server
lifecycle.
