<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import Tabs from './Tabs.svelte';
  import ModelPicker from './ModelPicker.svelte';
  import TakeRow from './TakeRow.svelte';
  import {
    state as projectState,
    toggleContinuity,
    setTransition,
    promote,
    sceneFromScratch,
    sceneFromAssets,
    prototype,
    createTake,
    setTakeDuration,
    setTakeRes,
    setTakeQuality,
    setTakeModel,
    setTakeQuant,
    setTakeIntent,
    setTakeReference,
    setTakeAudio,
    setTakeAudioDuration,
    getPreviousScene,
  } from './state.svelte.ts';
  import { localAssets } from './data.ts';
  import { createRtiApiClient, type Runner } from '$lib/api/rti';
  import { showProjectToast } from './toasts.svelte.ts';

  const transitions = ['Cut', 'Cross dissolve', 'Match cut', 'Fade to black', 'AI smooth bridge'];
  const durations = [
    { label: '3s (Quick Shot)', value: '0:03' },
    { label: '5s (Standard Take)', value: '0:05' },
    { label: '10s (Extended Sequence)', value: '0:10' },
  ];
  const audioDurations = [
    { label: 'Match Video Length', value: 'match' },
    { label: '0.7s (1 chunk / rapid)', value: '0.7s' },
    { label: '1.4s (2 chunks)', value: '1.4s' },
    { label: '2.0s (3 chunks)', value: '2.0s' },
    { label: '4.0s (6 chunks)', value: '4.0s' },
    { label: '6.0s (9 chunks)', value: '6.0s' },
    { label: '8.0s (12 chunks / full speech)', value: '8.0s' },
  ];
  const resolutions = [
    { label: '360p (Fast / Draft)', value: '360p' },
    { label: '720p (HD 1280x720)', value: '720p' },
    { label: '1080p (FHD 1920x1080)', value: '1080p' },
  ];
  interface InstalledModelOption {
    id: string;
    name: string;
    badge: string;
    quants: { id: string; label: string }[];
  }

  const KNOWN_MODELS: Record<string, { name: string; badge: string; defaultQuants: { id: string; label: string }[] }> = {
    'minimax-h3': {
      name: 'MiniMax H3 (Hailuo 3)',
      badge: '⚡ I2V · INT8',
      defaultQuants: [{ id: 'int8', label: 'INT8 Quant (Optimal VRAM)' }],
    },
    'wan-2.1': {
      name: 'Wan 2.1 Video (1.3B)',
      badge: '⚡ I2V · 🎨 Refs · FP16',
      defaultQuants: [{ id: 'fp16', label: 'FP16 (High Precision)' }],
    },
    'ltx-video': {
      name: 'LTX Video (2B)',
      badge: '⚡ I2V · 🎨 Refs · BF16',
      defaultQuants: [{ id: 'bf16', label: 'BF16 (Bfloat16 Native)' }],
    },
  };

  const QUANT_LABELS: Record<string, string> = {
    'int8': 'INT8 Quant (Optimal VRAM)',
    'fp8': 'FP8 Quant (Fast Tensor Core)',
    'fp16': 'FP16 (High Precision)',
    'bf16': 'BF16 (Bfloat16 Native)',
    'int4': 'INT4 Quant (Ultra-Low VRAM)',
  };

  let runners = $state<Runner[]>([]);

  async function loadRunners() {
    try {
      const api = createRtiApiClient();
      runners = await api.listRunners();
    } catch {
      runners = [];
    }
  }

  $effect(() => {
    loadRunners();
    const timer = setInterval(loadRunners, 4000);
    return () => clearInterval(timer);
  });

  const installedModels = $derived.by(() => {
    const modelMap = new Map<string, { id: string; name: string; badge: string; quants: Map<string, string> }>();

    for (const r of runners) {
      if (!Array.isArray(r.inventory)) continue;
      for (const item of r.inventory as any[]) {
        if (!item || !item.model_id) continue;
        const stateStr = String(item.state || '').toLowerCase();
        if (stateStr === 'installed' || stateStr === 'available') {
          const mId = String(item.model_id).toLowerCase();
          const meta = KNOWN_MODELS[mId] || {
            name: item.model_id,
            badge: 'Runner Model',
            defaultQuants: [{ id: 'default', label: 'Default Quantization' }],
          };

          if (!modelMap.has(mId)) {
            modelMap.set(mId, {
              id: mId,
              name: meta.name,
              badge: meta.badge,
              quants: new Map(),
            });
          }

          const entry = modelMap.get(mId)!;
          if (Array.isArray(item.quants) && item.quants.length > 0) {
            for (const q of item.quants) {
              const qStr = String(q).toLowerCase();
              entry.quants.set(qStr, QUANT_LABELS[qStr] || qStr.toUpperCase());
            }
          } else {
            for (const dq of meta.defaultQuants) {
              entry.quants.set(dq.id, dq.label);
            }
          }
        }
      }
    }

    return Array.from(modelMap.values()).map(m => ({
      id: m.id,
      name: m.name,
      badge: m.badge,
      quants: Array.from(m.quants.entries()).map(([id, label]) => ({ id, label })),
    }));
  });

  const hasInstalledModels = $derived(installedModels.length > 0);

  $effect(() => {
    if (installedModels.length > 0) {
      const currentModelId = projectState.takeGenSettings.modelId;
      const found = installedModels.find(m => m.id === currentModelId);
      if (!found) {
        setTakeModel(installedModels[0].id);
      }
    }
  });

  const availableQuants = $derived.by(() => {
    if (installedModels.length === 0) return [];
    const currentModelId = projectState.takeGenSettings.modelId;
    const model = installedModels.find(m => m.id === currentModelId) || installedModels[0];
    return model?.quants || [];
  });

  $effect(() => {
    if (availableQuants.length > 0) {
      const currentQuant = projectState.takeGenSettings.quant;
      if (!availableQuants.some(q => q.id === currentQuant)) {
        setTakeQuant(availableQuants[0].id);
      }
    }
  });

  const currentScene = $derived(
    projectState.scenes.find((scene) => scene.id === projectState.selectedSceneId) ?? projectState.scenes[0],
  );
  const previousScene = $derived(getPreviousScene());

  let customPrompt = $state('');
  let isGeneratorOpen = $state(true);

  function handleQuickPreview() {
    createTake({
      duration: projectState.takeGenSettings.duration,
      res: '360p',
      quality: 'preview',
      modelId: projectState.takeGenSettings.modelId,
      quant: projectState.takeGenSettings.quant,
      customPrompt: customPrompt || currentScene?.description,
    });
  }

  function handleFullProduction() {
    createTake({
      duration: projectState.takeGenSettings.duration,
      res: projectState.takeGenSettings.res,
      quality: projectState.takeGenSettings.quality,
      modelId: projectState.takeGenSettings.modelId,
      quant: projectState.takeGenSettings.quant,
      customPrompt: customPrompt || currentScene?.description,
    });
  }
</script>

<div class="scene-top">
  <div><h1>{currentScene?.name || 'Scene'} <span class="pill">In Progress</span></h1><div class="breadcrumbs"><span>Season {projectState.seasons[0]?.number || 1}</span><Icon name="chevron" size={12} /><span>Episode {projectState.episodes[0]?.number || 1}</span><Icon name="chevron" size={12} /><strong>{currentScene?.name || 'New Scene'}</strong></div></div>
  <div class="scene-top-actions">
    <span class="switch-wrap">Continue from previous scene <button class="switch {projectState.continueFromPrevious ? 'on' : ''}" onclick={toggleContinuity} aria-label="Continue from previous scene" aria-pressed={projectState.continueFromPrevious}><span></span></button></span>
    <label class="switch-wrap">Transition <select class="transition-select" value={projectState.transition} onchange={(e) => setTransition((e.currentTarget as HTMLSelectElement).value)}>{#each transitions as t (t)}<option>{t}</option>{/each}</select></label>
    <button class="button secondary" onclick={sceneFromScratch}>New Scene</button>
  </div>
</div>
<Tabs active="scenes" />

<div class="scene-layout" style="margin-top:12px">
  <section class="panel scene-form">
    <h2 style="font-size:14px;margin:0 0 12px">Scene Details</h2>
    <div class="field"><label for="scene-name">Scene Name</label><input id="scene-name" value={currentScene?.name || ''} placeholder="Scene Name" /></div>
    <div class="field"><label for="scene-description">Description</label><textarea id="scene-description" placeholder="Scene narrative and action description...">{currentScene?.description || ''}</textarea></div>
    <div class="field"><label for="scene-mood">Mood</label><select id="scene-mood"><option value="">Select mood (optional)...</option><option>Somber, mysterious, vast</option><option>Tense and kinetic</option><option>Hopeful and intimate</option><option>Dramatic and suspenseful</option></select></div>
    <div class="field"><label for="scene-visual-notes">Storyboard / Visual Notes</label><textarea id="scene-visual-notes" placeholder="Describe camera angles, framing, lighting, or visual notes..."></textarea></div>
    <div class="field">
      <span class="scene-field-label">Scene creation model</span>
      {#if !hasInstalledModels}
        <div class="no-models-banner">
          <div class="no-models-title">
            <Icon name="alert" size={14} />
            <span>No Models Installed on Runner</span>
          </div>
          <p>No model weights were detected on connected runners. Please open the <strong>RTI Runner desktop app</strong> and install a model to configure scene generation.</p>
        </div>
      {:else}
        <select
          id="scene-model-select"
          class="gen-input"
          value={projectState.takeGenSettings.modelId}
          onchange={(e) => setTakeModel((e.currentTarget as HTMLSelectElement).value)}
        >
          {#each installedModels as m (m.id)}
            <option value={m.id}>{m.name} ({m.badge})</option>
          {/each}
        </select>
        <div class="model-readiness" style="margin-top:6px">
          <span class="status-installed" style="color:var(--color-success,#4caf50);font-size:11px">● Installed on active runner</span>
        </div>
      {/if}
    </div>
    <div class="form-actions"><button class="button secondary small" onclick={prototype}>Cancel</button><button class="button primary small" onclick={() => showProjectToast('Scene saved', 'Scene details and continuity settings were saved.')}><Icon name="check" size={14} /> Save Scene</button></div>
  </section>
  <section class="panel takes-panel">
    <div class="takes-head">
      <div>
        <h2>Takes for {currentScene?.name || 'Scene'}</h2>
        <span style="color:#747d96;font-size:10px">{projectState.takes.length} takes recorded</span>
      </div>
      <button class="button secondary small" onclick={() => isGeneratorOpen = !isGeneratorOpen}>
        <Icon name="magic" size={13} /> {isGeneratorOpen ? 'Collapse Controls' : 'Studio Generator'}
      </button>
    </div>

    {#if isGeneratorOpen}
      <div class="take-generator-suite">
        {#if !hasInstalledModels}
          <div class="no-models-banner full-width">
            <div class="no-models-title">
              <Icon name="alert" size={16} />
              <span>No Models Installed on Runners</span>
            </div>
            <p>Take generation requires model weights to be installed on an active runner. Please open the <strong>RTI Runner desktop app</strong> and install a model (such as MiniMax H3, Wan 2.1, or LTX Video) to begin generating takes.</p>
          </div>
        {/if}
        <div class="gen-suite-top">
          <span class="gen-suite-title"><Icon name="clapper" size={14} /> <strong>Take Generation Settings</strong></span>
          <div class="quality-pills">
            <button
              class="quality-pill {projectState.takeGenSettings.quality === 'preview' ? 'active-preview' : ''}"
              onclick={() => setTakeQuality('preview')}
            >
              ⚡ Preview (Fast / Low Quality)
            </button>
            <button
              class="quality-pill {projectState.takeGenSettings.quality === 'production' ? 'active-prod' : ''}"
              onclick={() => setTakeQuality('production')}
            >
              🎬 Production (High Quality)
            </button>
          </div>
        </div>

        <div class="intent-bar">
          <span class="intent-title">Creative Intent:</span>
          <div class="intent-pills">
            <button
              type="button"
              class="intent-pill {projectState.takeGenSettings.intentMode === 't2v' ? 'active-intent' : ''}"
              onclick={() => setTakeIntent('t2v')}
            >
              ⚡ Fresh Scene (T2V)
            </button>
            <button
              type="button"
              class="intent-pill {projectState.takeGenSettings.intentMode === 'continuation' ? 'active-intent' : ''}"
              onclick={() => setTakeIntent('continuation')}
            >
              🔄 Continue Previous Scene (I2V)
            </button>
            <button
              type="button"
              class="intent-pill {projectState.takeGenSettings.intentMode === 'reference' ? 'active-intent' : ''}"
              onclick={() => setTakeIntent('reference')}
            >
              🎨 Reference Guided
            </button>
          </div>
        </div>

        {#if projectState.takeGenSettings.intentMode === 'continuation'}
          <div class="continuation-card">
            <div class="continuation-meta">
              <span class="continuation-badge"><Icon name="clapper" size={12} /> Scene Continuation Active</span>
              <span class="continuation-title">Continuing from Scene {previousScene ? previousScene.number : 1}: {previousScene ? previousScene.name : 'Sequence Start'}</span>
              <p class="continuation-desc">
                The final frame of Scene {previousScene ? previousScene.number : 1} is piped into the Candle DiT pipeline as frame 0 (t = 0). Motion evolves smoothly from the previous scene's composition.
              </p>
              <span class="model-auto-tag">
                <Icon name="check" size={12} /> Auto-routed to <strong>{projectState.takeGenSettings.modelId.toUpperCase()}</strong> (First-Frame I2V conditioning)
              </span>
            </div>
            {#if previousScene?.image}
              <div class="continuation-thumb">
                <img src={previousScene.image} alt="Scene start frame" />
                <span class="thumb-tag">Frame 0 Anchor</span>
              </div>
            {/if}
          </div>
        {:else if projectState.takeGenSettings.intentMode === 'reference'}
          <div class="reference-card">
            <div class="ref-top">
              <span class="continuation-badge">🎨 Visual Reference Conditioning</span>
              <p class="ref-desc">Select an image from your model library / runner assets. The model conditions cross-attention on this anchor:</p>
            </div>
            <div class="ref-grid">
              {#each localAssets as asset (asset.id)}
                <button
                  type="button"
                  class="ref-item {projectState.takeGenSettings.selectedReferenceAssetId === asset.id ? 'selected' : ''}"
                  onclick={() => setTakeReference(projectState.takeGenSettings.selectedReferenceAssetId === asset.id ? null : asset.id)}
                >
                  <img src={asset.image} alt={asset.name} />
                  <div class="ref-item-info">
                    <span class="name">{asset.name}</span>
                    <span class="loc">{asset.location}</span>
                  </div>
                  {#if projectState.takeGenSettings.selectedReferenceAssetId === asset.id}
                    <span class="ref-check"><Icon name="check" size={12} /></span>
                  {/if}
                </button>
              {/each}
            </div>
          </div>
        {/if}

        <div class="gen-controls-grid">
          <div class="gen-field">
            <label for="gen-model">Model</label>
            <select
              id="gen-model"
              class="gen-input"
              disabled={!hasInstalledModels}
              value={projectState.takeGenSettings.modelId}
              onchange={(e) => setTakeModel((e.currentTarget as HTMLSelectElement).value)}
            >
              {#if !hasInstalledModels}
                <option value="">No models installed</option>
              {:else}
                {#each installedModels as m (m.id)}
                  <option value={m.id}>{m.name} ({m.badge})</option>
                {/each}
              {/if}
            </select>
          </div>

          <div class="gen-field">
            <label for="gen-quant">Quantization</label>
            <select
              id="gen-quant"
              class="gen-input"
              disabled={!hasInstalledModels || availableQuants.length === 0}
              value={projectState.takeGenSettings.quant}
              onchange={(e) => setTakeQuant((e.currentTarget as HTMLSelectElement).value)}
            >
              {#if availableQuants.length === 0}
                <option value="">No quants available</option>
              {:else}
                {#each availableQuants as q (q.id)}
                  <option value={q.id}>{q.label}</option>
                {/each}
              {/if}
            </select>
          </div>

          <div class="gen-field">
            <label for="gen-duration">Duration</label>
            <select
              id="gen-duration"
              class="gen-input"
              value={projectState.takeGenSettings.duration}
              onchange={(e) => setTakeDuration((e.currentTarget as HTMLSelectElement).value)}
            >
              {#each durations as d (d.value)}
                <option value={d.value}>{d.label}</option>
              {/each}
            </select>
          </div>

          <div class="gen-field">
            <label for="gen-res">Resolution</label>
            <select
              id="gen-res"
              class="gen-input"
              value={projectState.takeGenSettings.res}
              onchange={(e) => setTakeRes((e.currentTarget as HTMLSelectElement).value)}
            >
              {#each resolutions as r (r.value)}
                <option value={r.value}>{r.label}</option>
              {/each}
            </select>
          </div>
        </div>

        <div class="audio-control-bar">
          <label class="audio-checkbox-wrap">
            <input
              type="checkbox"
              id="gen-audio-toggle"
              checked={projectState.takeGenSettings.audio}
              onchange={(e) => setTakeAudio((e.currentTarget as HTMLInputElement).checked)}
            />
            <span class="audio-toggle-content">
              <Icon name="audio" size={15} />
              <span class="audio-toggle-title">Include Synchronized Audio</span>
              <span class="audio-pill">32 kHz Stereo · BigVGAN v2</span>
            </span>
          </label>

          {#if projectState.takeGenSettings.audio}
            <div class="gen-field audio-dur-field">
              <label for="gen-audio-duration">Audio Length</label>
              <select
                id="gen-audio-duration"
                class="gen-input"
                value={projectState.takeGenSettings.audioDuration}
                onchange={(e) => setTakeAudioDuration((e.currentTarget as HTMLSelectElement).value)}
              >
                {#each audioDurations as ad (ad.value)}
                  <option value={ad.value}>{ad.label}</option>
                {/each}
              </select>
            </div>
          {/if}
        </div>

        <div class="gen-field full-width">
          <label for="gen-prompt">Generation Prompt (optional override)</label>
          <textarea
            id="gen-prompt"
            class="gen-input"
            rows="2"
            placeholder={currentScene?.description || 'Cinematic shot prompt...'}
            bind:value={customPrompt}
          ></textarea>
        </div>

        <div class="gen-footer">
          <div class="mode-info">
            {#if projectState.takeGenSettings.quality === 'preview'}
              <span class="info-tag preview">⚡ 4 Sampling Steps · 360p Draft · Low compute overhead</span>
            {:else}
              <span class="info-tag prod">🎬 16 Sampling Steps · {projectState.takeGenSettings.res} · {projectState.takeGenSettings.quant.toUpperCase()} · Full precision neural video</span>
            {/if}
            {#if projectState.takeGenSettings.audio}
              <span class="info-tag audio-tag">🎵 Synchronized Audio Active ({projectState.takeGenSettings.audioDuration === 'match' ? 'Match Video' : projectState.takeGenSettings.audioDuration})</span>
            {:else}
              <span class="info-tag muted">🔇 Video Only (No Audio)</span>
            {/if}
          </div>
          <div class="gen-btns">
            <button class="button secondary small" disabled={!hasInstalledModels} onclick={handleQuickPreview} title={hasInstalledModels ? "Generate a rapid preview draft" : "Please install a model on the runner app first"}>
              ⚡ Quick Preview
            </button>
            <button class="button primary small" disabled={!hasInstalledModels} onclick={handleFullProduction} title={hasInstalledModels ? "Queue take with selected settings" : "Please install a model on the runner app first"}>
              <Icon name="magic" size={14} /> Generate Take
            </button>
          </div>
        </div>
      </div>
    {/if}

    <div class="take-list">{#each projectState.takes as take (take.id)}<TakeRow {take} />{/each}</div>
    <div class="promotion-bar"><p>{projectState.promotedTake ? `Take ${projectState.promotedTake} is currently promoted for this scene.` : 'No take promoted yet.'}</p><div><button class="button primary small" onclick={promote}><Icon name="check" size={14} /> Promote Selected</button></div></div>
  </section>
</div>
<div class="scene-bottom">
  <section class="panel bottom-card">
    <h3>Create another scene</h3>
    <div class="create-scene-options">
      <button class="option-card" onclick={sceneFromScratch}><strong><Icon name="clapper" size={16} /> From scratch</strong><span>Describe a new scene manually or with AI.</span></button>
      <button class="option-card" onclick={sceneFromAssets}><strong><Icon name="image" size={16} /> From existing assets</strong><span>Build a scene from media already on your runners.</span></button>
    </div>
  </section>
  <section class="panel bottom-card">
    <h3>Continuity & transition</h3>
    <div class="transition-row"><label for="to-next-scene">To next scene</label><select id="to-next-scene" class="transition-select" value={projectState.transition} onchange={(e) => setTransition((e.currentTarget as HTMLSelectElement).value)}>{#each transitions as t (t)}<option>{t}</option>{/each}</select><ModelPicker id="transition" kind="transition" label="Transition model" /></div>
    <p style="color:#7f879f;font-size:9px;line-height:1.5;margin:10px 0 0">Continuity and transition controls are UI-only prototype settings and are not sent to a runner.</p>
  </section>
</div>

<style>
  .take-generator-suite {
    background: rgba(15, 23, 42, 0.7);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 8px;
    padding: 12px;
    margin-bottom: 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .gen-suite-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    padding-bottom: 8px;
  }
  .gen-suite-title {
    font-size: 12px;
    color: #e2e8f0;
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .quality-pills {
    display: flex;
    gap: 6px;
  }
  .quality-pill {
    font-size: 10.5px;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 5px;
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.12);
    color: #94a3b8;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .quality-pill:hover {
    background: rgba(255, 255, 255, 0.1);
    color: #f8fafc;
  }
  .quality-pill.active-preview {
    background: rgba(56, 189, 248, 0.2);
    border-color: #38bdf8;
    color: #38bdf8;
    box-shadow: 0 0 10px rgba(56, 189, 248, 0.2);
  }
  .quality-pill.active-prod {
    background: rgba(168, 85, 247, 0.2);
    border-color: #c084fc;
    color: #c084fc;
    box-shadow: 0 0 10px rgba(168, 85, 247, 0.2);
  }
  .gen-controls-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
  }
  .gen-field {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .gen-field.full-width {
    width: 100%;
  }
  .gen-field label {
    font-size: 10.5px;
    color: #94a3b8;
    font-weight: 600;
  }
  .gen-input {
    background: #090d16;
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 6px;
    padding: 6px 8px;
    font-size: 11.5px;
    color: #f1f5f9;
  }
  .gen-input:focus {
    outline: none;
    border-color: #38bdf8;
  }
  .audio-control-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 10px 12px;
    background: rgba(30, 41, 59, 0.4);
    border: 1px solid rgba(56, 189, 248, 0.2);
    border-radius: 8px;
    flex-wrap: wrap;
  }
  .audio-checkbox-wrap {
    display: flex;
    align-items: center;
    gap: 10px;
    cursor: pointer;
    user-select: none;
  }
  .audio-checkbox-wrap input[type="checkbox"] {
    width: 16px;
    height: 16px;
    accent-color: #38bdf8;
    cursor: pointer;
  }
  .audio-toggle-content {
    display: flex;
    align-items: center;
    gap: 8px;
    color: #f1f5f9;
    font-size: 12px;
  }
  .audio-toggle-title {
    font-weight: 600;
  }
  .audio-pill {
    font-size: 10px;
    background: rgba(56, 189, 248, 0.15);
    color: #38bdf8;
    padding: 2px 6px;
    border-radius: 4px;
    border: 1px solid rgba(56, 189, 248, 0.3);
  }
  .audio-dur-field {
    min-width: 180px;
  }
  .info-tag.audio-tag {
    color: #34d399;
    background: rgba(52, 211, 153, 0.1);
    padding: 2px 6px;
    border-radius: 4px;
    border: 1px solid rgba(52, 211, 153, 0.2);
  }
  .info-tag.muted {
    color: #94a3b8;
    background: rgba(148, 163, 184, 0.1);
    padding: 2px 6px;
    border-radius: 4px;
  }
  .gen-footer {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding-top: 4px;
    flex-wrap: wrap;
  }
  .mode-info {
    font-size: 10.5px;
  }
  .info-tag.preview {
    color: #38bdf8;
    background: rgba(56, 189, 248, 0.1);
    padding: 2px 6px;
    border-radius: 4px;
  }
  .info-tag.prod {
    color: #c084fc;
    background: rgba(168, 85, 247, 0.1);
    padding: 2px 6px;
    border-radius: 4px;
  }
  .gen-btns {
    display: flex;
    gap: 8px;
  }
  .intent-bar {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 8px 10px;
    background: rgba(0, 0, 0, 0.35);
    border-radius: 6px;
    border: 1px solid rgba(255, 255, 255, 0.05);
  }
  .intent-title {
    font-size: 11px;
    font-weight: 600;
    color: #94a3b8;
    white-space: nowrap;
  }
  .intent-pills {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
  }
  .intent-pill {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.1);
    color: #cbd5e1;
    font-size: 10.5px;
    padding: 4px 10px;
    border-radius: 4px;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .intent-pill:hover {
    background: rgba(255, 255, 255, 0.1);
    color: #f8fafc;
  }
  .intent-pill.active-intent {
    background: rgba(56, 189, 248, 0.2);
    border-color: #38bdf8;
    color: #38bdf8;
    font-weight: 600;
  }
  .continuation-card {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 14px;
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.7), rgba(15, 23, 42, 0.8));
    border: 1px solid rgba(56, 189, 248, 0.3);
    border-radius: 6px;
    padding: 10px 12px;
  }
  .continuation-meta {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .continuation-badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 9.5px;
    text-transform: uppercase;
    font-weight: 700;
    color: #38bdf8;
    letter-spacing: 0.5px;
  }
  .continuation-title {
    font-size: 12px;
    font-weight: 600;
    color: #f1f5f9;
  }
  .continuation-desc {
    font-size: 10.5px;
    color: #94a3b8;
    margin: 2px 0 0;
    line-height: 1.4;
  }
  .model-auto-tag {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 10px;
    color: #4ade80;
    margin-top: 2px;
  }
  .continuation-thumb {
    position: relative;
    width: 80px;
    height: 50px;
    border-radius: 4px;
    overflow: hidden;
    border: 1px solid rgba(56, 189, 248, 0.4);
    flex-shrink: 0;
  }
  .continuation-thumb img {
    width: 100%;
    height: 100%;
    object-fit: cover;
  }
  .thumb-tag {
    position: absolute;
    bottom: 0;
    left: 0;
    right: 0;
    background: rgba(0, 0, 0, 0.75);
    color: #38bdf8;
    font-size: 8px;
    text-align: center;
    padding: 1px 0;
  }
  .reference-card {
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(168, 85, 247, 0.3);
    border-radius: 6px;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .ref-desc {
    font-size: 10.5px;
    color: #94a3b8;
    margin: 2px 0 0;
  }
  .ref-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(130px, 1fr));
    gap: 8px;
  }
  .ref-item {
    display: flex;
    align-items: center;
    gap: 6px;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 4px;
    padding: 4px 6px;
    cursor: pointer;
    text-align: left;
    transition: all 0.15s ease;
    position: relative;
  }
  .ref-item:hover {
    background: rgba(255, 255, 255, 0.08);
  }
  .ref-item.selected {
    background: rgba(168, 85, 247, 0.15);
    border-color: #c084fc;
  }
  .ref-item img {
    width: 28px;
    height: 28px;
    border-radius: 3px;
    object-fit: cover;
    flex-shrink: 0;
  }
  .ref-item-info {
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  .ref-item-info .name {
    font-size: 10px;
    font-weight: 600;
    color: #f1f5f9;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .ref-item-info .loc {
    font-size: 8.5px;
    color: #64748b;
  }
  .ref-check {
    position: absolute;
    top: 4px;
    right: 4px;
    color: #c084fc;
  }
</style>
