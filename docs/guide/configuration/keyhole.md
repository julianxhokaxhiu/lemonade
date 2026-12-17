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

Keyhole manages its own model downloads in Lemonade's cache. Its CLI reports
rounded current-file bytes, but no overall byte total or total file count for
the pull, including companion files. Download reporting uses Lemonade's
standard UI without backend-specific adjustments. Lemonade's model update
checks do not check Keyhole-managed files.

Streaming chat reports token usage and measured timing; non-streaming chat
reports usage, but Keyhole does not provide timing.

## Memory and context

By default, Keyhole selects VRAM and RAM budgets and streams remaining experts
from storage. Automatic context uses Keyhole's hardware-aware default, at most
131,072 tokens unless a Keyhole setting overrides it. An explicit `--ctx-size`
can reach the model's Keyhole-reported limit, up to 524,288 tokens in v0.1.20,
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
`--shed-whole-tokens`. Keyhole validates their values. Lemonade manages the
model, context, port and server lifecycle.
