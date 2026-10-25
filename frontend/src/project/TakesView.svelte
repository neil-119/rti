<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import Tabs from './Tabs.svelte';
  import TakeRow from './TakeRow.svelte';
  import {
    state as projectState,
    setTransition,
    promote,
    sceneFromScratch,
    sceneFromAssets,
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
    updateSceneName,
  } from './state.svelte.ts';
  import { localAssets } from './data.ts';
  import { createRtiApiClient, type Runner } from '$lib/api/rti';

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
    'minimax-h3-fastvideo': {
      name: 'MiniMax H3 FastVideo (8-Step Distilled)',
      badge: '🚀 8-Step · VSA · Audio',
      defaultQuants: [
        { id: 'int8', label: 'INT8 Quant (Optimal VRAM)' },
        { id: 'bf16', label: 'BF16 (High Precision)' },
        { id: 'fp8', label: 'FP8 Quant (Fast Tensor Core)' },
      ],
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

  const totalRunners = $derived(runners.length);
  const onlineRunners = $derived(runners.filter((r) => r.status === "active").length);

  const runnerOnlineText = $derived(
    totalRunners === 0
      ? "0 runners connected"
      : `${onlineRunners}/${totalRunners} runners are online`
  );

  const runnerGuidanceText = $derived(
    totalRunners === 0
      ? "No runners are registered for this project. Launch the RTI Runner desktop app to connect a runner and install models."
      : onlineRunners === 0
        ? "Your registered runner is offline. Start the RTI Runner desktop app to bring your runner online."
        : "Active runners do not have any verified SafeTensors models installed. Open the RTI Runner desktop app and install a model (such as MiniMax H3, Wan 2.1, or LTX Video) to begin generating takes."
  );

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

  let isEditingSceneName = $state(false);
  let isSavingSceneName = $state(false);
  let editSceneNameValue = $state('');
  let lastEditedSceneId = $state<string | undefined>(undefined);

  $effect(() => {
    const activeId = currentScene?.id;
    if (activeId !== lastEditedSceneId) {
      lastEditedSceneId = activeId;
      isEditingSceneName = false;
      isSavingSceneName = false;
    }
  });

  function startEditingScene() {
    editSceneNameValue = currentScene?.name || 'Scene 1';
    isEditingSceneName = true;
  }

  function cancelEditingScene() {
    isEditingSceneName = false;
  }

  async function saveSceneName() {
    if (!currentScene || isSavingSceneName) return;
    const sceneId = currentScene.id;
    const currentName = currentScene.name;
    const trimmed = editSceneNameValue.trim();
    isEditingSceneName = false;
    if (trimmed && trimmed !== currentName) {
      isSavingSceneName = true;
      try {
        await updateSceneName(sceneId, trimmed);
      } finally {
        isSavingSceneName = false;
      }
    }
  }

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
  <div>
    {#if isEditingSceneName}
      <div class="scene-title-edit-wrap">
        <input
          class="scene-title-input"
          bind:value={editSceneNameValue}
          placeholder="Scene Name"
          onkeydown={(e) => {
            if (e.key === 'Enter') saveSceneName();
            if (e.key === 'Escape') cancelEditingScene();
          }}
          autofocus
        />
        <button type="button" class="icon-btn-pill save" onclick={saveSceneName} title="Save scene name" aria-label="Save scene name">
          <Icon name="check" size={14} />
        </button>
        <button type="button" class="icon-btn-pill cancel" onclick={cancelEditingScene} title="Cancel" aria-label="Cancel">
          <Icon name="close" size={14} />
        </button>
      </div>
    {:else}
      <h1 class="scene-title-heading">
        <span>{currentScene?.name || 'Scene'}</span>
        <span class="pill">In Progress</span>
        <button
          type="button"
          class="scene-pencil-btn"
          onclick={startEditingScene}
          title="Edit scene name"
          aria-label="Edit scene name"
        >
          <Icon name="pencil" size={14} />
        </button>
      </h1>
    {/if}
    <div class="breadcrumbs">
      <span>Season {projectState.seasons[0]?.number || 1}</span>
      <Icon name="chevron" size={12} />
      <span>Episode {projectState.episodes[0]?.number || 1}</span>
      <Icon name="chevron" size={12} />
      <strong>{currentScene?.name || 'New Scene'}</strong>
    </div>
  </div>
</div>
<Tabs active="scenes" />

<div class="scene-layout" style="margin-top:12px">
  <section class="panel takes-panel">
    <div class="takes-head">
      <div>
        <h2>Takes for {currentScene?.name || "Scene"}</h2>
        <span style="color:#747d96;font-size:10px">{projectState.takes.length} takes recorded</span>
      </div>
    </div>

    {#if !hasInstalledModels}
      <div class="no-models-banner full-width">
        <div class="no-models-title">
          <Icon name="alert" size={16} />
          <span>No models available</span>
          <span class="runner-count-badge">· {runnerOnlineText}</span>
        </div>
        <p>{runnerGuidanceText}</p>
      </div>
    {/if}

    <!-- ChatGPT / Claude style unified prompt card -->
    <div class="prompt-chat-card">
      <textarea
        class="prompt-chat-input"
        rows="3"
        placeholder="Describe camera action, character motion, lighting, and scene atmosphere..."
        bind:value={customPrompt}
      ></textarea>

      {#if projectState.takeGenSettings.intentMode === "continuation"}
        <div class="chat-intent-chip">
          <Icon name="clapper" size={12} />
          <span>Continuing from Scene {previousScene ? previousScene.number : 1}: {previousScene ? previousScene.name : "Sequence Start"} (Frame 0 anchor)</span>
        </div>
      {:else if projectState.takeGenSettings.intentMode === "reference" && projectState.takeGenSettings.selectedReferenceAssetId}
        <div class="chat-intent-chip">
          <Icon name="image" size={12} />
          <span>Reference guidance attached: {projectState.takeGenSettings.selectedReferenceAssetId}</span>
        </div>
      {/if}

      <!-- Bottom controls toolbar -->
      <div class="prompt-chat-toolbar">
        <div class="toolbar-left">
          <!-- Creative Intent Selector -->
          <div class="toolbar-dropdown-wrap">
            <select
              class="toolbar-select"
              value={projectState.takeGenSettings.intentMode}
              onchange={(e) => setTakeIntent((e.currentTarget as HTMLSelectElement).value as any)}
              title="Creative Intent"
            >
              <option value="t2v">⚡ Fresh Scene (T2V)</option>
              <option value="continuation">🔄 Continue Previous (I2V)</option>
              <option value="reference">🎨 Reference Guided</option>
            </select>
          </div>

          <!-- Scene Transition Selector with Icon -->
          <div class="toolbar-dropdown-wrap toolbar-icon-dropdown" title="Scene Transition">
            <Icon name="sequence" size={13} className="toolbar-icon-prefix" />
            <select
              class="toolbar-select with-icon"
              value={projectState.transition}
              onchange={(e) => setTransition((e.currentTarget as HTMLSelectElement).value)}
              title="Scene Transition"
            >
              {#each transitions as t (t)}
                <option value={t}>{t}</option>
              {/each}
            </select>
          </div>

          <!-- Model Selector -->
          <div class="toolbar-dropdown-wrap">
            <select
              class="toolbar-select"
              disabled={!hasInstalledModels}
              value={projectState.takeGenSettings.modelId}
              onchange={(e) => setTakeModel((e.currentTarget as HTMLSelectElement).value)}
              title="Model"
            >
              {#if !hasInstalledModels}
                <option value="">No models installed</option>
              {:else}
                {#each installedModels as m (m.id)}
                  <option value={m.id}>{m.name}</option>
                {/each}
              {/if}
            </select>
          </div>

          <!-- Quantization Selector -->
          <div class="toolbar-dropdown-wrap">
            <select
              class="toolbar-select"
              disabled={!hasInstalledModels || availableQuants.length === 0}
              value={projectState.takeGenSettings.quant}
              onchange={(e) => setTakeQuant((e.currentTarget as HTMLSelectElement).value)}
              title="Quantization"
            >
              {#if availableQuants.length === 0}
                <option value="">No quants</option>
              {:else}
                {#each availableQuants as q (q.id)}
                  <option value={q.id}>{q.label.replace(" Quant", "")}</option>
                {/each}
              {/if}
            </select>
          </div>

          <!-- Quality Toggle (Preview vs Studio) -->
          <div class="quality-toggle-pill">
            <button
              type="button"
              class="pill-btn {projectState.takeGenSettings.quality === 'preview' ? 'active' : ''}"
              onclick={() => setTakeQuality("preview")}
              title="Preview (Fast 4-step draft)"
            >
              ⚡ Preview
            </button>
            <button
              type="button"
              class="pill-btn {projectState.takeGenSettings.quality === 'production' ? 'active' : ''}"
              onclick={() => setTakeQuality("production")}
              title="Studio Quality (16-step full precision)"
            >
              🎬 Studio
            </button>
          </div>

          <!-- Resolution Selector -->
          <div class="toolbar-dropdown-wrap">
            <select
              class="toolbar-select"
              value={projectState.takeGenSettings.res}
              onchange={(e) => setTakeRes((e.currentTarget as HTMLSelectElement).value)}
              title="Resolution"
            >
              {#each resolutions as r (r.value)}
                <option value={r.value}>{r.value}</option>
              {/each}
            </select>
          </div>

          <!-- Duration Selector -->
          <div class="toolbar-dropdown-wrap">
            <select
              class="toolbar-select"
              value={projectState.takeGenSettings.duration}
              onchange={(e) => setTakeDuration((e.currentTarget as HTMLSelectElement).value)}
              title="Duration"
            >
              {#each durations as d (d.value)}
                <option value={d.value}>{d.label.split(" ")[0]}</option>
              {/each}
            </select>
          </div>

          <!-- Audio Toggle Button -->
          <button
            type="button"
            class="toolbar-toggle-btn {projectState.takeGenSettings.audio ? 'active' : ''}"
            onclick={() => setTakeAudio(!projectState.takeGenSettings.audio)}
            title={projectState.takeGenSettings.audio ? "Audio enabled (BigVGAN v2)" : "Audio disabled (Video only)"}
          >
            <Icon name="audio" size={13} />
            <span>{projectState.takeGenSettings.audio ? "Audio On" : "Muted"}</span>
          </button>

          {#if projectState.takeGenSettings.audio}
            <div class="toolbar-dropdown-wrap">
              <select
                class="toolbar-select"
                value={projectState.takeGenSettings.audioDuration}
                onchange={(e) => setTakeAudioDuration((e.currentTarget as HTMLSelectElement).value)}
                title="Audio length"
              >
                {#each audioDurations as ad (ad.value)}
                  <option value={ad.value}>{ad.label}</option>
                {/each}
              </select>
            </div>
          {/if}
        </div>

        <div class="toolbar-right">
          <button
            type="button"
            class="button secondary small"
            disabled={!hasInstalledModels}
            onclick={handleQuickPreview}
            title={hasInstalledModels ? "Quick draft preview" : "Install a model in the runner app first"}
          >
            ⚡ Preview
          </button>
          <button
            type="button"
            class="button primary small"
            disabled={!hasInstalledModels}
            onclick={handleFullProduction}
            title={hasInstalledModels ? "Queue take with selected settings" : "Install a model in the runner app first"}
          >
            <Icon name="magic" size={14} /> Generate Take
          </button>
        </div>
      </div>
    </div>

    <!-- Reference Picker Drawer when intentMode === "reference" -->
    {#if projectState.takeGenSettings.intentMode === "reference"}
      <div class="reference-card" style="margin-bottom: 16px;">
        <div class="ref-top">
          <span class="continuation-badge">🎨 Visual Reference Conditioning</span>
          <p class="ref-desc">Select an image to condition the neural diffusion cross-attention:</p>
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

    <div class="take-list">{#each projectState.takes as take (take.id)}<TakeRow {take} />{/each}</div>
    <div class="promotion-bar">
      <p>{projectState.promotedTake ? `Take ${projectState.promotedTake} is currently promoted for this scene.` : "No take promoted yet."}</p>
      <div>
        {#if projectState.selectedTake}
          <button class="button primary small" onclick={promote}><Icon name="check" size={14} /> Promote Selected</button>
        {/if}
      </div>
    </div>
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
</div>

<style>
  .reference-card {
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(168, 85, 247, 0.3);
    border-radius: 6px;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .ref-top {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .continuation-badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 9.5px;
    text-transform: uppercase;
    font-weight: 700;
    color: #c084fc;
    letter-spacing: 0.5px;
  }
  .ref-desc {
    font-size: 10.5px;
    color: #94a3b8;
    margin: 0;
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

  .scene-title-heading {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    margin: 0;
    font-size: 20px;
    font-weight: 700;
  }

  .scene-pencil-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 26px;
    height: 26px;
    border-radius: 6px;
    border: 1px solid rgba(255, 255, 255, 0.08);
    background: rgba(255, 255, 255, 0.04);
    color: var(--muted, #94a3b8);
    cursor: pointer;
    transition: all 0.15s ease;
    padding: 0;
  }
  .scene-pencil-btn:hover {
    color: #c084fc;
    background: rgba(168, 85, 247, 0.12);
    border-color: rgba(168, 85, 247, 0.3);
  }

  .scene-title-edit-wrap {
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }

  .scene-title-input {
    background: rgba(15, 23, 42, 0.95);
    border: 1px solid rgba(168, 85, 247, 0.4);
    border-radius: 6px;
    padding: 5px 10px;
    color: #f8fafc;
    font-size: 16px;
    font-weight: 600;
    outline: none;
    min-width: 220px;
    box-shadow: 0 0 0 2px rgba(168, 85, 247, 0.15);
  }
  .scene-title-input:focus {
    border-color: #c084fc;
    box-shadow: 0 0 0 3px rgba(168, 85, 247, 0.25);
  }

  .icon-btn-pill {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 28px;
    height: 28px;
    border-radius: 6px;
    cursor: pointer;
    border: 1px solid transparent;
    transition: all 0.15s ease;
    padding: 0;
  }
  .icon-btn-pill.save {
    background: rgba(34, 197, 94, 0.15);
    border-color: rgba(34, 197, 94, 0.35);
    color: #4ade80;
  }
  .icon-btn-pill.save:hover {
    background: rgba(34, 197, 94, 0.25);
  }
  .icon-btn-pill.cancel {
    background: rgba(239, 68, 68, 0.15);
    border-color: rgba(239, 68, 68, 0.35);
    color: #f87171;
  }
  .icon-btn-pill.cancel:hover {
    background: rgba(239, 68, 68, 0.25);
  }
</style>
