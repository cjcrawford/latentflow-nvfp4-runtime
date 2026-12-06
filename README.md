# latentflow-nvfp4-runtime

NVFP4 Runtime is a custom module (plugin) for [LatentFlow](https://github.com/alisson-anjos/LatentFlow),
the node-based training studio by [alisson-anjos](https://github.com/alisson-anjos). It runs
Qwen3.5-family and Qwen3-VL vision-language models inside the LatentFlow process with their large
linear layers stored in NVFP4 (4-bit), so a big model fits in much less GPU memory. The models
serve LatentFlow's in-app assistant and its captioning / scoring nodes.

> This is an independent community module. It is not an official part of LatentFlow and is not
> maintained or endorsed by the LatentFlow author. See [Credits](#credits).
>
> It is a stopgap: it exists so people can run these models in LatentFlow today, and it is meant
> to be retired once LatentFlow can run them itself.

The module folder must be named `nvfp4_runtime`.

## What it does

- **NVFP4 weights.** Linear layers are stored as 4-bit E2M1 codes with one FP8 (E4M3) scale per
  block of 16 values and one FP32 scale per tensor. Each forward pass decodes the layer's weight and
  calls an ordinary `F.linear`. The decode uses [comfy-kitchen](https://pypi.org/project/comfy-kitchen/)'s
  CUDA kernel when that package is installed, and a plain PyTorch lookup table otherwise (same
  values, about three times slower). No `transformers`, `diffusers` or `peft`.
- **Chunked prompt reading.** The linear-attention layers read a prompt in chunks of 64 tokens
  (the chunked form of the gated delta rule) instead of one token at a time.
- **Prompt reuse.** The model's state after the system prompt, and after the conversation so far,
  is kept. A prompt that starts the same way continues from there, so the assistant's system
  prompt and tool list are read once, not on every turn.
- **Quantizes while loading.** A BF16 / FP16 / FP32 checkpoint is read shard by shard and
  quantized on the GPU, so the full-precision model never has to fit in memory at once.
  Checkpoints already stored in ComfyUI's `nvfp4` format are loaded as they are. Quantized shards
  can optionally be cached on disk for faster reloads.
- **A native Qwen3.5-family model** (`Qwen3_5ForConditionalGeneration`): vision tower, hybrid
  Gated DeltaNet linear attention and gated full attention, with decode caches for generation.
  Qwen3-VL checkpoints use LatentFlow's own Qwen3-VL model with the same loader.
- **Studio integration:** an `nvfp4_vlm` workflow node (captioning and dataset scoring), a REST
  API, and hooks that let the in-app assistant and the core `vlm_critic` node use this runtime.
  Local checkpoints appear in the assistant's model picker. The module has no settings screen on
  LatentFlow 1.0.27; see [Setting it up](#setting-it-up).

## Requirements

| | |
| :--- | :--- |
| LatentFlow | 1.0.27 or newer (the first version with module routers). Tested on 1.0.27. |
| Python | 3.11 or newer (same as LatentFlow) |
| pip packages | `comfy-kitchen>=0.2.42` (also in LatentFlow's own optional `quantization` extra), for the fast decode. Everything else is LatentFlow's own (`torch`, `safetensors`, `tokenizers`, `pillow`, `fastapi`, `pydantic`). Without comfy-kitchen the module still runs, about three times slower per token. |
| PyTorch | Whatever LatentFlow requires (`torch>=2.5`). The module uses the `torch.float8_e4m3fn` dtype, the `torch.device("meta")` context and `load_state_dict(assign=True)`. |
| GPU | A CUDA GPU is required for `nvfp4` and `int8`. Without CUDA the loader falls back to unquantized float32 on the CPU, which is only practical for very small models. No special FP4 hardware support is needed or used. |
| GPU memory | Depends on the model. The module's own UI text quotes about 16 GB (`nvfp4`), 28 GB (`int8`) and 54 GB (`bf16`) for a 27B model. Treat these as the author's figures for one model, not guarantees; `GET /state` reports the measured size once a model is loaded. Measured on LatentFlow 1.0.27: a 27B Qwen3.5-family checkpoint (52 GB of BF16 shards) quantized and loaded in about 200 seconds and held 16.65 GB of weights, 19 GB in use on the GPU. |
| OS | No OS-specific code. Developed and run on Linux with NVIDIA GPUs only. |

**Model requirements.** A checkpoint is a local folder, or a Hugging Face Hub repo id, containing:

- `config.json`;
- `tokenizer.json` (in the folder or in `processor/`);
- one or more `*.safetensors` files in the top level of the folder.

If `config.json` has a `model_type` starting with `qwen3_5`, or an architecture name containing
`Qwen3_5`, the module's own Qwen3.5-family model is used. Anything else is loaded as Qwen3-VL with
LatentFlow's native model; other architectures will fail with missing or unexpected tensors. No
model weights are included in this repository.

**What works on which LatentFlow.** The module registers only what its host offers:

| LatentFlow | What works |
| :--- | :--- |
| 1.0.27 and newer | The `nvfp4_vlm` node, the API routes, the assistant hook, the VLM session hook and the assistant's model list. No top bar button and no settings screen. |
| 1.0.26 and older | Not supported. The module still loads without its API routes, so every setting keeps its default. |
| A build with a plugin UI (plugin API 1.x) | Everything above plus the top bar modal and the Node Inspector button in `web/index.js`. No released LatentFlow has this; the code is kept for the day one does. |

## Install

From your LatentFlow checkout:

```bash
git clone https://github.com/cjcrawford/latentflow-nvfp4-runtime custom_modules/nvfp4_runtime
```

On Docker, RunPod or Vast.ai, where only `workspace/` persists, clone into the workspace instead:

```bash
git clone https://github.com/cjcrawford/latentflow-nvfp4-runtime workspace/custom_modules/nvfp4_runtime
```

Install the one dependency into LatentFlow's environment, then restart LatentFlow:

```bash
backend/.venv/bin/python -m pip install "comfy-kitchen>=0.2.42"
# or: uv pip install --python backend/.venv/bin/python "comfy-kitchen>=0.2.42"
```

(Starting LatentFlow with `LATENTFLOW_AUTO_INSTALL_MODULES=true` installs it from the module's
`requirements.txt` instead.) `GET /api/custom-modules` should list
the module with status `loaded` and its four routes. Nothing is loaded onto the GPU and nothing is
downloaded until you preload a model or something asks it to generate.

To update: `git -C custom_modules/nvfp4_runtime pull`, then restart.

## Setting it up

### In the Studio

1. Put your checkpoint folders somewhere LatentFlow can see them: add the folder that contains
   them in **Settings → Model locations**. Checkpoint folders up to two levels below an enabled
   location (for example `<location>/Qwen/<model>`) are found.
2. Open the assistant's settings, choose a local provider (**Local (transformers)** or
   **Local (native)**) and pick the checkpoint from the model list, or type the full path of its
   folder.
3. Send a message. The first one loads the model, which can take minutes for a large checkpoint.

That uses the defaults: `nvfp4`, `cuda:0`, vision on. To change them, use the API.

### With the API

Replace the address with your Studio's. With authentication on, send your session cookie or
Bearer token as for any other LatentFlow route.

```bash
BASE=http://127.0.0.1:8000/api/custom-modules/nvfp4-runtime

# what is saved, what is loaded, the GPUs and the checkpoints found
curl -s $BASE/state

# choose a checkpoint and a GPU, and make it the assistant's model
curl -s -X POST $BASE/save -H 'content-type: application/json' \
  -d '{"model_path": "/path/to/models/Qwen/My-Checkpoint", "device": "cuda:0"}'

# load it now instead of on the first message, and free it again
curl -s -X POST $BASE/preload
curl -s -X POST $BASE/unload
```

`/save` also switches the assistant to this checkpoint (it enables the assistant and sets its
provider to `local_transformers`); send `"bind_assistant": false` to leave the assistant alone.

One model is kept loaded at a time. Asking for a different checkpoint, dtype, device or vision
setting unloads the current one first.

## Usage

### Workflow node: NVFP4 Vision-Language Model

`nvfp4_vlm` (category **AI Loop**) takes dataset media (or text items) and has three modes:

- `auto_captioner`: writes a caption per image or video. If the workflow has no `save_to_disk`
  node, captions are also written next to each file as `<name>.txt`.
- `dataset_curator`: scores each item from 0 to 10 against the rubric.
- `rl_reward_judge`: placeholder, see [Known limitations](#known-limitations).

Parameters: checkpoint (empty = the saved `model_path`), weight precision, GPU device, vision
tower, disk cache, trigger prefix, number of video frames to sample, and the instruction / rubric.

### Disk cache

With caching on, quantized weights are written to
`workspace/cache/nvfp4/<folder name>--<hash>--vis|txt/` the first time a full-precision checkpoint
is quantized, and reused afterwards. The hash covers the checkpoint path and the name, size and
modification time of its `.safetensors` files. The cache is roughly the size of the quantized
model and is never cleaned up automatically; delete the folder to reclaim the space. The cache
only helps for checkpoints quantized by this module (see [Known limitations](#known-limitations)).

## Configuration

Settings are stored in LatentFlow's SQLite database (`app_config`, key
`custom_module:nvfp4_runtime`):

| Setting | Default | Meaning |
| :--- | :--- | :--- |
| `model_path` | empty | Checkpoint folder or Hub repo id. |
| `dtype` | `nvfp4` | `nvfp4`, `int8` or `bf16`. |
| `device` | `cuda:0` | CUDA device for the weights. |
| `search_dir` | empty | Extra folder scanned (itself and two levels down) for checkpoints to list, besides the enabled model locations. |
| `enable_vision` | `true` | Load the vision tower. |
| `cache_quantized_on_disk` | `false` | Use the disk cache. |
| `allow_during_training` | `false` | Let the assistant answer while a training run is active. Off by default, as in LatentFlow itself. |

**Environment variables:** the module reads none itself. It uses LatentFlow's database
(`LATENTFLOW_DB_PATH`), and when given a Hub repo id it downloads through LatentFlow's download
helper, which honours LatentFlow's local files map and the usual Hugging Face variables
(`HF_HOME`, `HF_TOKEN`, ...).

## API

All routes are under `/api/custom-modules/nvfp4-runtime/` and are covered by LatentFlow's authentication
when it is enabled.

| Route | Body | Effect |
| :--- | :--- | :--- |
| `GET /state` | | `{config, loaded, loaded_source, loaded_vram_gb, gpus, discovered_models}`. |
| `POST /save` | Any of the settings above, plus `bind_assistant` (default `true`) | Saves the settings. With `bind_assistant` and a `model_path`, also points the in-app assistant at it. Returns the state. |
| `POST /preload` | | Loads the saved checkpoint now (may take minutes and download from the Hub). `400` if no checkpoint is set, `500` with the error text if loading fails. Returns the state. |
| `POST /unload` | | Unloads the model. Returns `{unloaded, ...state}`. |

## What it changes in LatentFlow

Besides its own routes and node, the module patches LatentFlow internals when it is imported.
You should know about these before installing it:

1. **Assistant, local provider.** Replies of the assistant's local providers go through this
   runtime when the saved dtype is `nvfp4` (the default) or the chosen model is a Qwen3.5-family
   checkpoint; otherwise LatentFlow's original code runs. If the assistant is left on its default
   model and a checkpoint is saved here, the saved checkpoint is used.
2. **Assistant during training.** LatentFlow normally refuses local assistant replies while a
   training run is active, because both share the GPU. Through this runtime that check is replaced
   by the `allow_during_training` setting, which defaults to **off**, the same as LatentFlow's own
   behaviour. Turn it on only if you know the GPU has memory for both; an out-of-memory error in
   the middle of a run can cost hours.
3. **Tool calls.** The local provider's reply parser also accepts
   `<tool_call><function=...>` blocks, in addition to LatentFlow's own format.
4. **Assistant model list.** Discovered local checkpoints and the saved checkpoint are added to
   the model picker for the local providers.
5. **`vlm_critic` node.** `nvfp4` is added to its precision options, and VLM sessions opened with
   that precision, or with a Qwen3.5-family checkpoint, are served by this runtime.

These are monkeypatches of LatentFlow internals, which LatentFlow does not promise to keep stable.
Removing the module and restarting removes all of them. While the module is installed with its
default dtype, every reply of the local providers goes through it, including LatentFlow's stock
Qwen3-VL models.

## Operator notes

- **Disable or remove it:** move or delete the folder and restart. No module code runs and the
  patches above are not applied. Saved settings stay in the database and the disk cache stays in
  `workspace/cache/nvfp4/`. If the assistant was bound to a checkpoint, set its provider and model
  again in the assistant settings.
- **Routes:** the module registers four routes, all under `/api/custom-modules/nvfp4-runtime/`,
  and needs no `LATENTFLOW_MODULE_CORE_ROUTE_OVERRIDES` entry.
- **Authentication:** the routes are covered by LatentFlow's authentication when it is on. With it
  off, anyone who can reach the port can load a model onto the GPU or change the assistant's model.
- **Downloads:** a Hub repo id as the checkpoint makes the server download `*.safetensors`,
  `config.json` and `tokenizer.json` from that repo the first time it is loaded.

## Trust

A custom module is code you choose to run. This module's Python runs inside the LatentFlow backend
with the same privileges as LatentFlow (files, database, environment, GPU). Nothing sandboxes it. Read
the code before installing it, as you should for any module.

## Compatibility and versioning

- The module follows [semantic versioning](https://semver.org/). The version is in
  `pyproject.toml`. A change to a route, to the node's parameters, to the settings or to the disk
  cache format is a breaking change and bumps the major version (while the version is `0.x`, the
  minor).
- It depends heavily on LatentFlow internals that are not a public interface: the native
  Qwen3-VL model and preprocessing (`latentflow.models.qwen3_vl`), shared layers and file helpers
  (`latentflow.models.common`), VLM sessions (`latentflow.vlm`, including the private `_to_int8`),
  and the assistant's providers (`latentflow.assistant`). A LatentFlow refactor of those can break
  the module, or one of its patches, in any release. Each release of this module names the
  LatentFlow version it was tested on.

## Running the tests

The tests need a LatentFlow checkout with this module installed in
`custom_modules/nvfp4_runtime` (or `workspace/custom_modules/nvfp4_runtime`), and use LatentFlow's
virtual environment:

```bash
cd /path/to/LatentFlow/backend
.venv/bin/pytest ../custom_modules/nvfp4_runtime
```

The tests run on the CPU, except one that needs a CUDA GPU and comfy-kitchen and is skipped
without them (it checks that the kernel and the lookup table decode the same weights). They quantize a small random linear layer and check its output against
the full-precision layer, check the `<tool_call>` parser, and check that checkpoint folders are
found two levels below a search folder, check that a prompt continued from a kept state gives
the same result as reading it whole, and check that the chunked linear-attention recurrence
matches the token-by-token one. They do not load a model.
`tests/conftest.py` points LatentFlow at a temporary SQLite database.

## Known limitations

- There is no settings screen on LatentFlow 1.0.27: dtype, GPU, vision and the disk cache are set
  through the API. `web/index.js` is not loaded by any released LatentFlow and is untested there.
- The automated tests cover the quantized linear layer, the tool-call parser, checkpoint
  discovery and prompt reuse only. Loading and generating was checked by hand for 0.4.0, on LatentFlow 1.0.27 with
  one 27B Qwen3.5-family checkpoint on one GPU: text replies and tool calls through the assistant.
  Images, video, the `nvfp4_vlm` node, `int8`, `bf16`, Qwen3-VL checkpoints and pre-quantized
  ComfyUI `nvfp4` files were not exercised in that check.
- NVFP4 here saves memory, not time: weights are decoded on every forward pass. Measured for 0.4.0
  with a 27B checkpoint on an RTX PRO 6000 Blackwell: about 9 tokens per second in `nvfp4` with
  comfy-kitchen (17 GB), about 3 without it, and about 15 in `bf16` (51 GB). If the model fits in
  `bf16`, that is the faster choice.
- The Blackwell FP4 tensor-core multiply (`scaled_mm_nvfp4`, weights and activations both in 4
  bits) is not used. Tried end to end for 0.4.0, it was slower than decode-then-multiply when
  generating one token at a time, and it adds about 9% error per layer on random data.
- The first prompt after a model loads, or after the system prompt changes, is read whole: about
  4 seconds for the assistant's prompt with a 27B model. Later prompts continue from the kept
  state and start answering in well under a second.
- The disk cache does not help for checkpoints that are already in ComfyUI `nvfp4` format: their
  quantized layers are not written to the cache, so the checkpoint is read again on every load.
  Leave caching off for those.
- Generation handles one request at a time (batch size 1), and one model is resident at a time.
  A request that needs a different model unloads the current one.
- Only layers with at least 65,536 weights are quantized, and the vision tower is never
  quantized in `nvfp4` mode.
- `int8` relies on a private LatentFlow function and only applies on CUDA.
- The `rl_reward_judge` mode of the `nvfp4_vlm` node does not score anything yet: it returns an
  empty reward. Use the core `vlm_critic` node with `nvfp4` precision for that.
- Checkpoint discovery looks at the search folder, the enabled model locations (the Hugging Face
  cache excluded) and the parent folder of the saved checkpoint, each down to two levels.
- The quantizer is a straightforward round-to-nearest with per-block scales. It does no
  calibration.
- Translations (`pt`, `es`, `ru`, `zh`) cover the workflow node's title,
  description, ports and parameters.
- Run on Linux with NVIDIA GPUs only.

## Credits

- [LatentFlow](https://github.com/alisson-anjos/LatentFlow) is created and maintained by
  [alisson-anjos](https://github.com/alisson-anjos) (MIT License). This module builds on its custom
  module system and reuses its native Qwen3-VL vision tower, preprocessing and shared layers at
  run time (imported, not copied).
- NVFP4 is a number format defined by NVIDIA, and the pre-quantized checkpoint layout this module
  can read is the one ComfyUI uses. The Qwen model architectures are the work of the Qwen team.
  This repository bundles no third-party source files and no model weights.
- This is an independent community module by Conan Crawford. It is not an official part of
  LatentFlow.

## License

MIT, see [LICENSE](LICENSE).
