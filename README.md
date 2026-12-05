# latentflow-nvfp4-runtime

NVFP4 Runtime is a custom module (plugin) for [LatentFlow](https://github.com/alisson-anjos/LatentFlow),
the node-based training studio by [alisson-anjos](https://github.com/alisson-anjos). It runs
Qwen3.5-family and Qwen3-VL vision-language models inside the LatentFlow process with their large
linear layers stored in NVFP4 (4-bit), so a big model fits in much less GPU memory. The models
serve LatentFlow's in-app assistant and its captioning / scoring nodes.

> This is an independent community module. It is not an official part of LatentFlow and is not
> maintained or endorsed by the LatentFlow author. See [Credits](#credits).

The module folder must be named `nvfp4_runtime`.

## What it does

- **NVFP4 weights in plain PyTorch.** Linear layers are stored as 4-bit E2M1 codes with one FP8
  (E4M3) scale per block of 16 values and one FP32 scale per tensor. Each forward pass decodes the
  layer's weight with a lookup table and calls an ordinary `F.linear`. No custom CUDA kernels and
  no `transformers`, `diffusers` or `peft`.
- **Quantizes while loading.** A BF16 / FP16 / FP32 checkpoint is read shard by shard and
  quantized on the GPU, so the full-precision model never has to fit in memory at once.
  Checkpoints already stored in ComfyUI's `nvfp4` format are loaded as they are. Quantized shards
  can optionally be cached on disk for faster reloads.
- **A native Qwen3.5-family model** (`Qwen3_5ForConditionalGeneration`): vision tower, hybrid
  Gated DeltaNet linear attention and gated full attention, with decode caches for generation.
  Qwen3-VL checkpoints use LatentFlow's own Qwen3-VL model with the same loader.
- **Studio integration:** an **NVFP4 Runtime** top bar button, an `nvfp4_vlm` workflow node
  (captioning and dataset scoring), a Node Inspector shortcut, a REST API, and hooks that let the
  in-app assistant and the core `vlm_critic` node use this runtime.

## Requirements

| | |
| :--- | :--- |
| LatentFlow | A build that includes the custom module plugin contract (plugin API 1.x). See the note below. |
| Plugin API | `1.0` (`[tool.latentflow] api_version = "1.0"`) |
| Python | 3.11 or newer (same as LatentFlow) |
| pip packages | None beyond LatentFlow's own (`torch`, `safetensors`, `tokenizers`, `pillow`, `fastapi`, `pydantic`). `requirements.txt` is empty on purpose. |
| PyTorch | Whatever LatentFlow requires (`torch>=2.5`). The module uses the `torch.float8_e4m3fn` dtype, the `torch.device("meta")` context and `load_state_dict(assign=True)`. |
| GPU | A CUDA GPU is required for `nvfp4` and `int8`. Without CUDA the loader falls back to unquantized float32 on the CPU, which is only practical for very small models. No special FP4 hardware support is needed or used. |
| GPU memory | Depends on the model. The module's own UI text quotes about 16 GB (`nvfp4`), 28 GB (`int8`) and 54 GB (`bf16`) for a 27B model. Treat these as the author's figures for one model, not guarantees; the modal shows the measured size once a model is loaded. |
| OS | No OS-specific code. Developed and run on Linux with NVIDIA GPUs only. |

**Model requirements.** A checkpoint is a local folder, or a Hugging Face Hub repo id, containing:

- `config.json`;
- `tokenizer.json` (in the folder or in `processor/`);
- one or more `*.safetensors` files in the top level of the folder.

If `config.json` has a `model_type` starting with `qwen3_5`, or an architecture name containing
`Qwen3_5`, the module's own Qwen3.5-family model is used. Anything else is loaded as Qwen3-VL with
LatentFlow's native model; other architectures will fail with missing or unexpected tensors. No
model weights are included in this repository.

**Which LatentFlow version?** The plugin contract this module targets
(`register_module_router`, `register_ui_extension`, `web/index.js` with `setup(api)`) was proposed
in [LatentFlow pull request #1](https://github.com/alisson-anjos/LatentFlow/pull/1), on top of
LatentFlow 1.0.22. When this module was published that pull request was still open and the
contract had no release number of its own. `pyproject.toml` therefore declares
`requires_latentflow = ">=1.0.22"`, which rules out older versions, but a 1.0.22 build that does
not contain the contract cannot load this module either (the import fails and nothing is
registered). If the module is listed as `error` or `incompatible` in **Settings → Plugins**, check
that your LatentFlow has `docs/CUSTOM_MODULES.md` describing "plugin API 1.x".

## Install

From your LatentFlow checkout:

```bash
git clone https://github.com/cjcrawford/latentflow-nvfp4-runtime custom_modules/nvfp4_runtime
```

On Docker, RunPod or Vast.ai, where only `workspace/` persists, clone into the workspace instead:

```bash
git clone https://github.com/cjcrawford/latentflow-nvfp4-runtime workspace/custom_modules/nvfp4_runtime
```

There are no dependencies to install. Restart LatentFlow. The module should show as `loaded` in
**Settings → Plugins**, with an **NVFP4 Runtime** button in the top bar. Nothing is loaded onto
the GPU and nothing is downloaded until you preload a model or something asks it to generate.

To update: `git -C custom_modules/nvfp4_runtime pull`, then restart.

## Usage

### Top bar: NVFP4 Runtime

1. Click **NVFP4 Runtime**.
2. Set **Local Model Discovery Directory** to a folder that contains checkpoint folders and save;
   they then appear under **Discovered Local VLM / LLM Checkpoints**. Or type a folder path or
   Hub repo id into **Active Checkpoint Path or Hub Repo**.
3. Choose the **Quantization Dtype** (`nvfp4`, `int8` or `bf16`) and the **Target GPU Device**.
4. Options:
   - **Enable Multimodal Vision Tower**: load the vision encoder so the model can look at images.
   - **Persist quantized NVFP4 shards**: cache the quantized weights under
     `workspace/cache/nvfp4/` (see [Disk cache](#disk-cache)).
   - **Allow Assistant replies while a training run is active**: see
     [What it changes in LatentFlow](#what-it-changes-in-latentflow).
5. **Save & Bind Assistant** stores the settings and switches the in-app assistant to this
   checkpoint (it enables the assistant and sets its provider to `local_transformers`).
   **Save & Preload into VRAM** does the same and loads the model immediately; otherwise it is
   loaded on first use. **Unload from VRAM** frees it.

One model is kept loaded at a time. Asking for a different checkpoint, dtype, device or vision
setting unloads the current one first.

### Workflow node: NVFP4 Vision-Language Model

`nvfp4_vlm` (category **AI Loop**) takes dataset media (or text items) and has three modes:

- `auto_captioner`: writes a caption per image or video. If the workflow has no `save_to_disk`
  node, captions are also written next to each file as `<name>.txt`.
- `dataset_curator`: scores each item from 0 to 10 against the rubric.
- `rl_reward_judge`: placeholder, see [Known limitations](#known-limitations).

Parameters: checkpoint (empty = the one saved in the modal), weight precision, GPU device, vision
tower, disk cache, trigger prefix, number of video frames to sample, and the instruction / rubric.

### Node Inspector

Selecting an `nvfp4_vlm` or `vlm_critic` node shows a **Configure NVFP4 Runtime & VRAM** button.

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
| `search_dir` | empty | Folder scanned (itself and one level down) for checkpoints to list. |
| `enable_vision` | `true` | Load the vision tower. |
| `cache_quantized_on_disk` | `false` | Use the disk cache. |
| `allow_during_training` | `false` | Let the assistant answer while a training run is active. Off by default, as in LatentFlow itself. |

**Environment variables:** the module reads none itself. It uses LatentFlow's database
(`LATENTFLOW_DB_PATH`), and when given a Hub repo id it downloads through LatentFlow's download
helper, which honours LatentFlow's local files map and the usual Hugging Face variables
(`HF_HOME`, `HF_TOKEN`, ...).

## API

All routes are under `/api/custom-modules/nvfp4/` and are covered by LatentFlow's authentication
when it is enabled.

| Route | Body | Effect |
| :--- | :--- | :--- |
| `GET /state` | | `{config, loaded, loaded_source, loaded_vram_gb, gpus, discovered_models}`. |
| `POST /save` | Any of the settings above, plus `bind_assistant` (default `true`) | Saves the settings. With `bind_assistant` and a `model_path`, also points the in-app assistant at it. Returns the state. |
| `POST /preload` | | Loads the saved checkpoint now (may take minutes and download from the Hub). `400` if no checkpoint is set, `500` with the error text if loading fails. Returns the state. |
| `POST /unload` | | Unloads the model. Returns `{unloaded, ...state}`. |

## What it changes in LatentFlow

Besides its own routes, node and UI, the module patches LatentFlow internals when it is imported.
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

These are monkeypatches of LatentFlow internals, outside the plugin contract. Disabling the module
and restarting removes all of them.

## Operator notes

- **Disable the module:** `LATENTFLOW_DISABLED_MODULES=nvfp4_runtime` (or
  `LATENTFLOW_DISABLE_CUSTOM_MODULES=true` for all modules), then restart. No module code runs
  and the patches above are not applied.
- **Safe mode:** open the Studio with `?safe_mode=1`, or turn it on in **Settings → Plugins**.
  The module's JavaScript is not loaded; the top bar button is still listed but opens nothing.
  The Python side (routes, node, the patches above) keeps running until the module is disabled.
- **Core routes:** the module registers no route outside `/api/custom-modules/nvfp4/` and needs
  no `LATENTFLOW_MODULE_CORE_ROUTE_OVERRIDES` entry.
- **Downloads:** a Hub repo id as the checkpoint makes the server download `*.safetensors`,
  `config.json` and `tokenizer.json` from that repo the first time it is loaded.
- **Removing it:** delete the folder and restart. Saved settings stay in the database and the
  disk cache stays in `workspace/cache/nvfp4/`. If the assistant was bound to a checkpoint, set
  its provider and model again in the assistant settings.

## Trust

A custom module is code you choose to run. This module's Python runs inside the LatentFlow backend
with the same privileges as LatentFlow (files, database, environment, GPU), and its `web/index.js`
runs in the Studio page with the same privileges as the Studio UI. Nothing sandboxes either. Read
the code before installing it, as you should for any module.

## Compatibility and versioning

- The module follows [semantic versioning](https://semver.org/). The version is in
  `pyproject.toml`. A change to a route, to the node's parameters, to the settings or to the disk
  cache format is a breaking change and bumps the major version (while the version is `0.x`, the
  minor).
- It targets **plugin API major 1**. On a LatentFlow with a different plugin API major, LatentFlow
  marks it `incompatible` and runs none of its code; a new major of this module will follow a new
  plugin API major.
- It depends heavily on LatentFlow internals that are not part of the plugin contract: the native
  Qwen3-VL model and preprocessing (`latentflow.models.qwen3_vl`), shared layers and file helpers
  (`latentflow.models.common`), VLM sessions (`latentflow.vlm`, including the private `_to_int8`),
  and the assistant's providers (`latentflow.assistant`). A LatentFlow refactor of those can break
  the module, or one of its patches, within the same plugin API major.

## Running the tests

The tests need a LatentFlow checkout with this module installed in
`custom_modules/nvfp4_runtime` (or `workspace/custom_modules/nvfp4_runtime`), and use LatentFlow's
virtual environment:

```bash
cd /path/to/LatentFlow/backend
.venv/bin/pytest ../custom_modules/nvfp4_runtime
```

The test runs on the CPU. It quantizes a small random linear layer, checks its output against the
full-precision layer, and checks the `<tool_call>` parser. It does not load a model.
`tests/conftest.py` points LatentFlow at a temporary SQLite database.

## Known limitations

- The migrated UI (plugin style classes instead of Tailwind utilities) was checked with a DOM
  smoke test, not by eye in a running Studio in every theme. Layout details may be rough.
- The automated test covers the quantized linear layer and the tool-call parser only. Loading and
  generating with a real checkpoint is not covered by tests in this repository.
- NVFP4 here saves memory, not time: weights are decoded on every forward pass.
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
- Checkpoint discovery looks at the search folder and one level below it, and also at the parent
  folder of the saved checkpoint. With no checkpoint saved, that parent is the server's working
  directory.
- The quantizer is a straightforward round-to-nearest with per-block scales. It does no
  calibration.
- The UI is English only. Translations (`pt`, `es`, `ru`, `zh`) cover the workflow node's title,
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
