/**
 * LatentFlow custom module UI: NVFP4 VLM Runtime (`nvfp4_runtime/web/index.js`), plugin API 1.x.
 *
 * The Studio's PluginHost imports this file after login and calls `setup(api)`. It registers:
 *   1. the "NVFP4 Runtime" top bar button and its modal (id `nvfp4_runtime`, the same id the
 *      declarative UIExtensionSpec in `__init__.py` uses, so this upgrades that button);
 *   2. a Node Inspector widget on `nvfp4_vlm` and `vlm_critic` nodes
 *      (id `nvfp4_runtime.inspector`).
 *
 * Styling uses only the plugin style contract (`lf-plugin-*` classes, `var(--lf-plugin-*)` tokens)
 * and inline styles, never raw Tailwind utilities. It only calls this module's own routes under
 * `/api/custom-modules/nvfp4-runtime/`.
 *
 * Trust note: this script runs with full Studio page privileges.
 */

const MODULE = 'nvfp4_runtime';
const API = '/api/custom-modules/nvfp4-runtime';
const ACCENT = '#a855f7';
const OK_COLOR = '#10b981';
const MONO = 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';

function tint(color, percent) {
  return `color-mix(in srgb, ${color} ${percent}%, transparent)`;
}

function errText(e) {
  return e instanceof Error ? e.message : String(e);
}

function renderNvfp4Modal(container, api) {
  const { h } = api;
  let state = null;
  let busy = false;
  let notice = { text: '', err: false };
  let disposed = false;

  function toast(text, err = false) {
    notice = { text, err };
    draw();
  }

  async function refresh() {
    try {
      state = await api.fetchJson(`${API}/state`);
      draw();
    } catch (e) {
      toast(`Failed loading NVFP4 state: ${errText(e)}`, true);
    }
  }

  function draw() {
    if (disposed) return;
    container.innerHTML = '';
    if (!state) {
      const base = { fontSize: '12px', padding: '24px 0', textAlign: 'center' };
      container.appendChild(
        h(
          'div',
          notice.err
            ? { style: { ...base, color: 'var(--lf-plugin-danger)' } }
            : { className: 'lf-plugin-muted', style: base },
          notice.text || 'Loading NVFP4 runtime configuration...',
        ),
      );
      return;
    }

    const cfg = state.config || {};
    const discovered = state.discovered_models || [];
    const gpus = state.gpus || [];
    const mono = { fontFamily: MONO };

    const modelPathInput = h('input', {
      type: 'text',
      value: cfg.model_path || '',
      placeholder: '/path/to/checkpoint-folder or org/repo',
      className: 'lf-plugin-input',
      style: mono,
    });

    const discSelect = h(
      'select',
      {
        className: 'lf-plugin-input',
        style: mono,
        onChange: (e) => {
          if (e.target.value) modelPathInput.value = e.target.value;
        },
      },
      h('option', { value: '' }, `-- Discovered Local Checkpoints (${discovered.length}) --`),
      discovered.map((m) =>
        h(
          'option',
          { value: m.path, selected: m.path === cfg.model_path },
          `${m.name} [${m.arch || 'VLM'}] (${m.size_gb} GB on disk)`,
        ),
      ),
    );

    const dtype = cfg.dtype || 'nvfp4';
    const dtypeSelect = h(
      'select',
      { className: 'lf-plugin-input', style: mono },
      h('option', { value: 'nvfp4', selected: dtype === 'nvfp4' }, 'nvfp4 (4-bit E2M1 + FP8 Block-16 Scales)'),
      h('option', { value: 'int8', selected: dtype === 'int8' }, 'int8 (ConvRot8)'),
      h('option', { value: 'bf16', selected: dtype === 'bf16' }, 'bf16 (Unquantized)'),
    );

    const device = cfg.device || 'cuda:0';
    const devSelect = h(
      'select',
      { className: 'lf-plugin-input', style: mono },
      gpus.length > 0
        ? gpus.map((g) =>
            h(
              'option',
              { value: `cuda:${g.index}`, selected: device === `cuda:${g.index}` },
              `cuda:${g.index} — ${g.name} (${g.total_gb} GB)`,
            ),
          )
        : h('option', { value: 'cuda:0' }, 'cuda:0'),
    );

    const searchDirInput = h('input', {
      type: 'text',
      value: cfg.search_dir || '',
      placeholder: '/path/to/folder-of-checkpoints',
      className: 'lf-plugin-input',
      style: mono,
    });

    const checkbox = (checked) =>
      h('input', { type: 'checkbox', checked, style: { accentColor: 'var(--lf-plugin-accent)' } });
    const visToggle = checkbox(cfg.enable_vision !== false);
    const cacheToggle = checkbox(Boolean(cfg.cache_quantized_on_disk));
    const trainToggle = checkbox(cfg.allow_during_training === true);

    const badgeColor = state.loaded ? OK_COLOR : ACCENT;
    const statusBadge = h(
      'span',
      {
        style: {
          padding: '4px 10px',
          borderRadius: '9999px',
          fontSize: '11px',
          fontWeight: '600',
          color: badgeColor,
          border: `1px solid ${tint(badgeColor, 40)}`,
          background: tint(badgeColor, 14),
        },
      },
      state.loaded ? `Resident in VRAM (${state.loaded_vram_gb} GB)` : 'Lazy Load (Quantizes on First Message)',
    );

    const collectBody = (bindAssistant) => ({
      model_path: modelPathInput.value.trim(),
      dtype: dtypeSelect.value,
      device: devSelect.value,
      search_dir: searchDirInput.value.trim(),
      enable_vision: visToggle.checked,
      cache_quantized_on_disk: cacheToggle.checked,
      allow_during_training: trainToggle.checked,
      bind_assistant: bindAssistant,
    });

    const wrapper = h(
      'div',
      { style: { display: 'grid', gap: '16px' } },
      h(
        'div',
        {
          className: 'lf-plugin-card',
          style: { padding: '16px', display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: '12px' },
        },
        h(
          'div',
          { style: { display: 'grid', gap: '2px' } },
          h('div', { style: { fontSize: '12px', fontWeight: '700' } }, 'Pure-PyTorch Multimodal NVFP4 Engine'),
          h(
            'div',
            { className: 'lf-plugin-muted', style: { fontSize: '11px' } },
            'Streams multi-shard BF16 or ComfyUI NVFP4 checkpoints into 4-bit E2M1 + FP8 block scales with O(1) hybrid Gated DeltaNet decode cache.',
          ),
        ),
        statusBadge,
      ),
    );

    if (notice.text) {
      const color = notice.err ? 'var(--lf-plugin-danger)' : OK_COLOR;
      wrapper.appendChild(
        h(
          'div',
          {
            style: {
              padding: '8px 12px',
              borderRadius: 'var(--lf-plugin-radius)',
              border: `1px solid ${tint(color, 45)}`,
              background: tint(color, 12),
              color,
              fontSize: '12px',
              fontWeight: '500',
            },
          },
          notice.text,
        ),
      );
    }

    const field = (label, input) =>
      h('div', null, h('label', { className: 'lf-plugin-label', style: { marginBottom: '4px' } }, label), input);
    const toggleRow = (toggle, label) =>
      h(
        'label',
        { style: { display: 'flex', alignItems: 'center', gap: '8px', fontSize: '12px', cursor: 'pointer' } },
        toggle,
        h('span', null, label),
      );
    const grid = (minWidth, ...children) =>
      h(
        'div',
        { style: { display: 'grid', gridTemplateColumns: `repeat(auto-fit, minmax(${minWidth}, 1fr))`, gap: '12px' } },
        ...children,
      );
    const divided = { paddingTop: '10px', borderTop: '1px solid var(--lf-plugin-border)' };

    wrapper.appendChild(
      h(
        'div',
        { className: 'lf-plugin-card', style: { padding: '16px', display: 'grid', gap: '14px' } },
        grid(
          '280px',
          field('Discovered Local VLM / LLM Checkpoints', discSelect),
          field('Active Checkpoint Path or Hub Repo', modelPathInput),
        ),
        grid(
          '200px',
          field('Quantization Dtype', dtypeSelect),
          field('Target GPU Device', devSelect),
          field('Local Model Discovery Directory', searchDirInput),
        ),
        h(
          'div',
          { style: { display: 'grid', gap: '8px', ...divided } },
          toggleRow(visToggle, 'Enable Multimodal Vision Tower (+vision for dataset images & run samples)'),
          toggleRow(cacheToggle, 'Persist quantized NVFP4 shards in ./workspace/cache/nvfp4/ for fast reloads'),
          toggleRow(trainToggle, 'Allow Assistant replies while a training run is active (recommended on 96 GB / dual-GPU hosts)'),
        ),
        h(
          'div',
          { style: { display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'flex-end', gap: '8px', ...divided } },
          state.loaded
            ? h(
                'button',
                {
                  type: 'button',
                  disabled: busy,
                  className: 'lf-plugin-btn',
                  style: { borderColor: 'var(--lf-plugin-danger)', color: 'var(--lf-plugin-danger)' },
                  onClick: async () => {
                    busy = true;
                    draw();
                    try {
                      state = await api.fetchJson(`${API}/unload`, { method: 'POST' });
                      toast('Unloaded NVFP4 model from GPU memory.');
                    } catch (e) {
                      toast(errText(e), true);
                    } finally {
                      busy = false;
                      draw();
                    }
                  },
                },
                'Unload from VRAM',
              )
            : h(
                'button',
                {
                  type: 'button',
                  disabled: busy,
                  className: 'lf-plugin-btn',
                  style: { borderColor: 'var(--lf-plugin-accent)', color: 'var(--lf-plugin-accent)' },
                  onClick: async () => {
                    // Read the form before redrawing: toast() rebuilds the inputs from saved state.
                    const body = collectBody(true);
                    busy = true;
                    toast('Streaming & quantizing shards into NVFP4 on GPU...');
                    try {
                      await api.fetchJson(`${API}/save`, { method: 'POST', body: JSON.stringify(body) });
                      state = await api.fetchJson(`${API}/preload`, { method: 'POST' });
                      toast(`Loaded in VRAM (${state.loaded_vram_gb} GB) and bound to Assistant!`);
                    } catch (e) {
                      toast(errText(e), true);
                    } finally {
                      busy = false;
                      draw();
                    }
                  },
                },
                busy ? 'Quantizing Shards...' : 'Save & Preload into VRAM',
              ),
          h(
            'button',
            {
              type: 'button',
              disabled: busy,
              className: 'lf-plugin-btn lf-plugin-btn-primary',
              onClick: async () => {
                try {
                  state = await api.fetchJson(`${API}/save`, {
                    method: 'POST',
                    body: JSON.stringify(collectBody(true)),
                  });
                  toast('Saved NVFP4 settings & bound Studio Assistant!');
                } catch (e) {
                  toast(errText(e), true);
                }
              },
            },
            'Save & Bind Assistant',
          ),
        ),
      ),
    );

    container.appendChild(wrapper);
  }

  draw();
  void refresh();
  // Cleanup: stop a late response from drawing into a container the host already released.
  return () => {
    disposed = true;
  };
}

export function setup(api) {
  const openNvfp4 = () =>
    api.openModal({
      id: MODULE,
      title: 'NVFP4 Multimodal Runtime',
      subtitle: 'Pure-PyTorch 4-bit NVFP4 loader for Qwen3.8-VL (+Vision) & Qwen3-VL',
      icon: 'cpu',
      accent: ACCENT,
      maxWidth: '860px',
      render: renderNvfp4Modal,
    });

  api.registerTopBarAction({
    id: MODULE,
    label: 'NVFP4 Runtime',
    subtitle: 'Configure in-process NVFP4 Qwen3.8 / Qwen3-VL Assistant & VLM nodes',
    icon: 'cpu',
    accent: ACCENT,
    maxWidth: '860px',
    renderModal: renderNvfp4Modal,
  });

  api.registerInspectorPanel({
    id: `${MODULE}.inspector`,
    title: 'NVFP4 Engine',
    nodeTypes: ['nvfp4_vlm', 'vlm_critic'],
    render: (container, _ctx, pluginApi) => {
      const { h } = pluginApi;
      container.appendChild(
        h(
          'button',
          {
            type: 'button',
            className: 'lf-plugin-btn',
            style: { width: '100%', justifyContent: 'center', padding: '8px 12px' },
            onClick: openNvfp4,
          },
          'Configure NVFP4 Runtime & VRAM',
        ),
      );
      return undefined;
    },
  });

  // Nothing global is started (no timers, observers or window listeners), so there is nothing to
  // undo beyond what the host already discards. Returned for "Reload UI" symmetry.
  return () => {};
}
