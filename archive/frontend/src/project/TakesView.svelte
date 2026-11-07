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
    setTakeAspectRatio,
    setTakeQuality,
    setTakeModel,
    setTakeQuant,
    setTakeIntent,
    setTakeReference,
    setTakeAudio,
    setTakeAudioDuration,
    setTakeEnableVideo,
    setTakeEnableSpeech,
    setTakeVideoAmbientAudio,
    setTakeLipSync,
    setTakeSpeechPrompt,
    setTakeVoiceMode,
    setTakeVoiceId,
    setTakeVoiceDescription,
    setTakeReferenceAudio,
    setTakeSpeechSpeed,
    addCustomReferenceAsset,
    toggleCharacterModal,
    selectTakeCharacter,
    attachCharacterAssetToTake,
    detachCharacterAssetFromTake,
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
  const landscapeResolutions = [
    { label: '360p Draft (640x384)', value: '360p' },
    { label: '480p SD (960x544)', value: '480p' },
    { label: '720p HD (1280x704)', value: '720p' },
    { label: '1080p FHD (1920x1088)', value: '1080p' },
  ];
  const portraitResolutions = [
    { label: '360p Draft (384x640)', value: '360p_portrait' },
    { label: '480p SD (544x960)', value: '480p_portrait' },
    { label: '720p HD (704x1280)', value: '720p_portrait' },
    { label: '1080p FHD (1088x1920)', value: '1080p_portrait' },
  ];
  const activeResolutions = $derived(
    projectState.takeGenSettings.aspectRatio === 'portrait' ? portraitResolutions : landscapeResolutions
  );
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
  let customSpeechPrompt = $state('');
  let localAudioPreviewUrl = $state<string | null>(null);

  const speechSpeedOptions = [
    { label: '0.80x (Slow / Deliberate)', value: 0.8 },
    { label: '0.90x (Relaxed)', value: 0.9 },
    { label: '1.00x (Normal Pace)', value: 1.0 },
    { label: '1.10x (Brisk)', value: 1.1 },
    { label: '1.15x (Executive / Crisp)', value: 1.15 },
    { label: '1.25x (Fast)', value: 1.25 },
    { label: '1.50x (Rapid)', value: 1.5 },
  ];

  const speechExamples = [
    {
      label: 'Weather & Laugh',
      text: "Hello world! [laugh] The weather is mighty cloudy today, but at least there's no rain!",
    },
    {
      label: 'Whisper & Gasp',
      text: "Wait... [whisper] did you hear that? [gasp] Look out behind you!",
    },
    {
      label: 'Sigh & Hesitation',
      text: "[sigh] Another long day in the digital city. [hesitation] Maybe tomorrow will be better.",
    },
    {
      label: 'Cheering & Welcome',
      text: "Ladies and gentlemen! [cheering] Welcome to RTI Studio!",
    },
  ];

  const PRESET_VOICES = [
    { id: 'US_Stella', label: 'Stella (Natural Female · US)' },
    { id: 'US_Eric', label: 'Eric (Natural Male · US)' },
    { id: 'studio_narrator', label: 'Studio Narrator (Warm Baritone)' },
    { id: 'cheerful_host', label: 'Cheerful Host (Upbeat & Expressive)' },
    { id: 'cinematic_deep', label: 'Cinematic Deep (Dramatic Voiceover)' },
  ];

  function insertSpeechExample(exampleText: string) {
    if (customSpeechPrompt) {
      customSpeechPrompt += ` ${exampleText}`;
    } else {
      customSpeechPrompt = exampleText;
    }
    setTakeSpeechPrompt(customSpeechPrompt);
  }

  function handleAudioFileUpload(e: Event) {
    const input = e.target as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) return;
    setTakeReferenceAudio(file.name);
    if (localAudioPreviewUrl) {
      URL.revokeObjectURL(localAudioPreviewUrl);
    }
    localAudioPreviewUrl = URL.createObjectURL(file);
  }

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
      res: projectState.takeGenSettings.aspectRatio === 'portrait' ? '360p_portrait' : '360p',
      quality: 'preview',
      modelId: projectState.takeGenSettings.modelId,
      quant: projectState.takeGenSettings.quant,
      customPrompt: customPrompt || currentScene?.description,
      customSpeechPrompt: customSpeechPrompt,
      enableVideo: projectState.takeGenSettings.enableVideo,
      enableSpeech: projectState.takeGenSettings.enableSpeech,
      videoAmbientAudio: projectState.takeGenSettings.videoAmbientAudio,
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
      customSpeechPrompt: customSpeechPrompt,
      enableVideo: projectState.takeGenSettings.enableVideo,
      enableSpeech: projectState.takeGenSettings.enableSpeech,
      videoAmbientAudio: projectState.takeGenSettings.videoAmbientAudio,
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

    <!-- Unified Multi-Modality Prompt Card (Video & Speech) -->
    <div class="prompt-chat-card">
      <!-- Modality Selector Header -->
      <div class="modality-selector-bar">
        <button
          type="button"
          class="modality-pill {projectState.takeGenSettings.enableVideo ? 'active video-active' : ''}"
          onclick={() => setTakeEnableVideo(!projectState.takeGenSettings.enableVideo)}
        >
          <Icon name="clapper" size={14} />
          <span>🎬 Video Scene</span>
          {#if projectState.takeGenSettings.enableVideo}
            <span class="pill-check">✓</span>
          {/if}
        </button>

        <button
          type="button"
          class="modality-pill {projectState.takeGenSettings.enableSpeech ? 'active speech-active' : ''}"
          onclick={() => setTakeEnableSpeech(!projectState.takeGenSettings.enableSpeech)}
        >
          <Icon name="audio" size={14} />
          <span>🎙️ Speech & Dialogue (Ming 3.0)</span>
          {#if projectState.takeGenSettings.enableSpeech}
            <span class="pill-check">✓</span>
          {/if}
        </button>
      </div>

      <!-- State: Neither modality selected -->
      {#if !projectState.takeGenSettings.enableVideo && !projectState.takeGenSettings.enableSpeech}
        <div class="empty-modality-prompt">
          <div class="empty-icon-ring">
            <Icon name="magic" size={20} />
          </div>
          <p class="empty-title">Select Modality to Begin</p>
          <p class="empty-subtitle">Toggle <strong>Video Scene</strong> and/or <strong>Speech & Dialogue</strong> above to compose your take.</p>
        </div>
      {/if}

      <!-- Video Section -->
      {#if projectState.takeGenSettings.enableVideo}
        <div class="section-container video-section">
          <div class="section-label">
            <Icon name="clapper" size={12} />
            <span>Visual Scene Prompt</span>
          </div>
          <textarea
            class="prompt-chat-input"
            rows="3"
            placeholder="Describe camera action, character motion, lighting, and scene atmosphere..."
            bind:value={customPrompt}
          ></textarea>

          {#if projectState.takeGenSettings.characterId}
            {@const char = projectState.characters.find(c => c.id === projectState.takeGenSettings.characterId)}
            {#if char}
              <div class="chat-intent-chip char-chips-group">
                <button type="button" class="char-trigger-pill" onclick={() => toggleCharacterModal(true)} title="Open Character Menu">
                  {#if char.avatar_url}
                    <img src={char.avatar_url} alt={char.name} class="char-pill-avatar" />
                  {:else}
                    <span class="char-icon">👤</span>
                  {/if}
                  <span class="char-name"><strong>{char.name}</strong></span>
                </button>

                {#if projectState.takeGenSettings.attachedCharacterAssetIds.length > 0}
                  <div class="attached-assets-inline">
                    {#each projectState.takeGenSettings.attachedCharacterAssetIds as assetId}
                      {@const asset = char.assets.find(a => a.id === assetId)}
                      {#if asset}
                        <span class="ref-pill char-asset-pill {asset.kind}">
                          <span class="kind-icon">{asset.kind === 'image' ? '🖼️' : '🎙️'}</span>
                          <span>{asset.name}</span>
                          {#if asset.tags.length > 0}
                            <span class="tag-hint">#{asset.tags[0]}</span>
                          {/if}
                          <button type="button" class="ref-pill-remove" onclick={(e) => { e.stopPropagation(); detachCharacterAssetFromTake(asset.id); }} title="Detach asset">×</button>
                        </span>
                      {/if}
                    {/each}
                  </div>
                {/if}
                <button type="button" class="ref-clear-all" onclick={() => selectTakeCharacter(null)} title="Clear character">Clear</button>
              </div>
            {/if}
          {/if}

          {#if projectState.takeGenSettings.intentMode === "continuation"}
            <div class="chat-intent-chip">
              <Icon name="clapper" size={12} />
              <span>Continuing from Scene {previousScene ? previousScene.number : 1}: {previousScene ? previousScene.name : "Sequence Start"} (Frame 0 anchor)</span>
            </div>
          {:else if projectState.takeGenSettings.intentMode === "reference" && (projectState.takeGenSettings.selectedReferenceAssetIds?.length || projectState.takeGenSettings.selectedReferenceAssetId)}
            {@const refIds = projectState.takeGenSettings.selectedReferenceAssetIds?.length
              ? projectState.takeGenSettings.selectedReferenceAssetIds
              : (projectState.takeGenSettings.selectedReferenceAssetId ? [projectState.takeGenSettings.selectedReferenceAssetId] : [])}
            <div class="chat-intent-chip ref-chips-group">
              <Icon name="image" size={12} />
              <span>References ({refIds.length}/4):</span>
              {#each refIds as refId}
                {@const asset = localAssets.find(a => a.id === refId)}
                <span class="ref-pill">
                  {#if asset}
                    <img src={asset.image} alt={asset.name} class="ref-pill-img" />
                    <span>{asset.name}</span>
                  {:else}
                    <span>{refId}</span>
                  {/if}
                  <button type="button" class="ref-pill-remove" onclick={(e) => { e.stopPropagation(); setTakeReference(refId); }} title="Remove reference">×</button>
                </span>
              {/each}
              <button type="button" class="ref-clear-all" onclick={() => setTakeReference(null)}>Clear</button>
            </div>
          {/if}

          <!-- Video Controls Toolbar -->
          <div class="prompt-chat-toolbar video-toolbar">
            <div class="toolbar-left">
              <!-- Character Selector Button -->
              <button
                type="button"
                class="toolbar-char-btn {projectState.takeGenSettings.characterId ? 'active' : ''}"
                onclick={() => toggleCharacterModal(true)}
                title="Select Character & Attach Reference Clips"
              >
                <span class="char-btn-icon">👤</span>
                <span class="char-btn-text">
                  {#if projectState.takeGenSettings.characterId}
                    {@const c = projectState.characters.find(x => x.id === projectState.takeGenSettings.characterId)}
                    {c ? c.name : 'Character'}
                  {:else}
                    Character Menu
                  {/if}
                </span>
                {#if projectState.takeGenSettings.attachedCharacterAssetIds.length > 0}
                  <span class="char-asset-count-pill">{projectState.takeGenSettings.attachedCharacterAssetIds.length}</span>
                {/if}
              </button>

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
                  title="Video Model"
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

              <!-- Aspect Ratio Toggle (Landscape 16:9 vs Portrait 9:16) -->
              <div class="quality-toggle-pill aspect-toggle-pill">
                <button
                  type="button"
                  class="pill-btn {projectState.takeGenSettings.aspectRatio !== 'portrait' ? 'active' : ''}"
                  onclick={() => setTakeAspectRatio("landscape")}
                  title="Landscape (16:9 Cinema / Desktop)"
                >
                  🖥️ 16:9
                </button>
                <button
                  type="button"
                  class="pill-btn {projectState.takeGenSettings.aspectRatio === 'portrait' ? 'active' : ''}"
                  onclick={() => setTakeAspectRatio("portrait")}
                  title="Portrait (9:16 Mobile / Shorts / TikTok)"
                >
                  📱 9:16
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
                  {#each activeResolutions as r (r.value)}
                    <option value={r.value}>{r.label}</option>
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

              <!-- Ambient Audio Toggle Button -->
              <button
                type="button"
                class="toolbar-toggle-btn {projectState.takeGenSettings.videoAmbientAudio ? 'active' : ''}"
                onclick={() => setTakeVideoAmbientAudio(!projectState.takeGenSettings.videoAmbientAudio)}
                title={projectState.takeGenSettings.videoAmbientAudio ? "Video ambient sound enabled (will be mixed under dialogue)" : "Video ambient sound muted (dialogue will be sole audio)"}
              >
                <Icon name="audio" size={13} />
                <span>{projectState.takeGenSettings.videoAmbientAudio ? "Ambient On" : "Ambient Muted"}</span>
              </button>

              <!-- Lip Sync Toggle Button (when both Video and Speech are enabled) -->
              {#if projectState.takeGenSettings.enableSpeech}
                <button
                  type="button"
                  class="toolbar-toggle-btn {projectState.takeGenSettings.lipSync ? 'active' : ''}"
                  onclick={() => setTakeLipSync(!projectState.takeGenSettings.lipSync)}
                  title={projectState.takeGenSettings.lipSync ? "Lip Sync Enabled: Character mouth movements will be conditioned on spoken dialogue phonemes" : "Lip Sync Disabled: Standard video generation with speech overlay"}
                >
                  <span class="btn-emoji">👄</span>
                  <span>{projectState.takeGenSettings.lipSync ? "Lip Sync On" : "Lip Sync Off"}</span>
                </button>
              {/if}
            </div>
          </div>
        </div>
      {/if}

      <!-- Speech Section -->
      {#if projectState.takeGenSettings.enableSpeech}
        <div class="section-container speech-section">
          <div class="section-label speech-label">
            <Icon name="audio" size={12} />
            <span>Speech & Dialogue Prompt (Ming 3.0 TTS 0.5B · 44.1 kHz)</span>
          </div>
          <textarea
            class="prompt-chat-input speech-input"
            rows="2"
            placeholder="Enter spoken dialogue, narration, or character lines (use [laugh], [sigh], [whisper], [gasp] for emotion)..."
            bind:value={customSpeechPrompt}
            oninput={() => setTakeSpeechPrompt(customSpeechPrompt)}
          ></textarea>

          <!-- Quick Examples Chips -->
          <div class="speech-chips-row">
            <span class="chips-label">Quick Examples:</span>
            {#each speechExamples as ex}
              <button
                type="button"
                class="speech-example-chip"
                onclick={() => insertSpeechExample(ex.text)}
                title="Click to insert example"
              >
                {ex.label}
              </button>
            {/each}
          </div>

          <!-- Voice Controls Toolbar -->
          <div class="speech-voice-toolbar">
            <div class="voice-mode-tabs">
              <button
                type="button"
                class="voice-tab-btn {projectState.takeGenSettings.voiceMode === 'preset' ? 'active' : ''}"
                onclick={() => setTakeVoiceMode('preset')}
              >
                👤 Preset Voice
              </button>
              <button
                type="button"
                class="voice-tab-btn {projectState.takeGenSettings.voiceMode === 'design' ? 'active' : ''}"
                onclick={() => setTakeVoiceMode('design')}
              >
                🎨 Voice Design
              </button>
              <button
                type="button"
                class="voice-tab-btn {projectState.takeGenSettings.voiceMode === 'clone' ? 'active' : ''}"
                onclick={() => setTakeVoiceMode('clone')}
              >
                🧬 Clone Voice
              </button>
            </div>

            {#if projectState.takeGenSettings.voiceMode === 'preset'}
              <div class="toolbar-dropdown-wrap">
                <select
                  class="toolbar-select voice-select"
                  value={projectState.takeGenSettings.voiceId}
                  onchange={(e) => setTakeVoiceId((e.currentTarget as HTMLSelectElement).value)}
                  title="Preset Speaker"
                >
                  {#each PRESET_VOICES as pv (pv.id)}
                    <option value={pv.id}>{pv.label}</option>
                  {/each}
                </select>
              </div>
            {:else if projectState.takeGenSettings.voiceMode === 'design'}
              <input
                type="text"
                class="voice-design-input"
                placeholder="Describe voice characteristics, e.g. 'Warm baritone narrator with steady cadence'..."
                value={projectState.takeGenSettings.voiceDescription}
                oninput={(e) => setTakeVoiceDescription((e.currentTarget as HTMLInputElement).value)}
              />
            {:else if projectState.takeGenSettings.voiceMode === 'clone'}
              <div class="voice-clone-controls">
                <label class="button secondary small clone-upload-btn">
                  <Icon name="upload" size={13} />
                  <span>Upload Audio File</span>
                  <input
                    type="file"
                    accept="audio/*"
                    style="display: none;"
                    onchange={handleAudioFileUpload}
                  />
                </label>

                {#if localAssets.length > 0}
                  <div class="toolbar-dropdown-wrap">
                    <select
                      class="toolbar-select"
                      value={projectState.takeGenSettings.referenceAudio || ''}
                      onchange={(e) => setTakeReferenceAudio((e.currentTarget as HTMLSelectElement).value || null)}
                      title="Select project audio asset"
                    >
                      <option value="">Or select project asset...</option>
                      {#each localAssets as asset}
                        <option value={asset.id}>{asset.name}</option>
                      {/each}
                    </select>
                  </div>
                {/if}

                {#if projectState.takeGenSettings.referenceAudio}
                  <span class="clone-selected-badge">
                    ✓ {projectState.takeGenSettings.referenceAudio}
                  </span>
                  <button
                    type="button"
                    class="clone-clear-btn"
                    onclick={() => { setTakeReferenceAudio(null); localAudioPreviewUrl = null; }}
                    title="Clear reference audio"
                  >
                    ✕
                  </button>
                {/if}
              </div>

              {#if localAudioPreviewUrl}
                <div class="audio-preview-wrap">
                  <!-- svelte-ignore a11y_media_has_caption -->
                  <audio controls src={localAudioPreviewUrl} class="mini-audio-player"></audio>
                </div>
              {/if}

              <div class="voice-clone-disclaimer">
                <Icon name="alert" size={13} />
                <span><strong>Responsible Voice Cloning Notice:</strong> Voice cloning technology must be used ethically and strictly with the explicit consent of the original speaker or rights holder. Unauthorized voice cloning or impersonation without permission is prohibited.</span>
              </div>
            {/if}

            <!-- Talking Speed (Method 1: Pitch-Preserved Time Stretch) -->
            <div class="speech-speed-row">
              <div class="speed-label-group" title="Method 1: Clean digital time-stretch using FFmpeg atempo with 100% pitch and formant preservation">
                <span class="speed-icon">⚡</span>
                <span class="speed-title">Talking Speed:</span>
              </div>
              <div class="toolbar-dropdown-wrap">
                <select
                  class="toolbar-select speed-select"
                  value={projectState.takeGenSettings.speechSpeed}
                  onchange={(e) => setTakeSpeechSpeed(parseFloat((e.currentTarget as HTMLSelectElement).value))}
                  title="Select speech tempo (Method 1 pitch-preserved time stretch)"
                >
                  {#each speechSpeedOptions as opt}
                    <option value={opt.value}>{opt.label}</option>
                  {/each}
                </select>
              </div>
              {#if projectState.takeGenSettings.speechSpeed !== 1.0}
                <span class="speed-active-pill" title="Method 1 clean time-stretching enabled">
                  {projectState.takeGenSettings.speechSpeed}x Method 1
                </span>
                <button
                  type="button"
                  class="speed-reset-btn"
                  onclick={() => setTakeSpeechSpeed(1.0)}
                  title="Reset to 1.00x normal pace"
                >
                  Reset
                </button>
              {/if}
            </div>
          </div>
        </div>
      {/if}

      <!-- Bottom Summary & Action Bar -->
      <div class="prompt-chat-footer">
        <div class="footer-info">
          {#if projectState.takeGenSettings.enableVideo && projectState.takeGenSettings.enableSpeech}
            <span class="mode-indicator dual">🎬 Video + 🎙️ Speech Dialogue</span>
          {:else if projectState.takeGenSettings.enableVideo}
            <span class="mode-indicator video">🎬 Video Only Take</span>
          {:else if projectState.takeGenSettings.enableSpeech}
            <span class="mode-indicator speech">🎙️ Speech Only Audio Take (44.1 kHz WAV)</span>
          {:else}
            <span class="mode-indicator none">⚠️ Select Video or Speech above</span>
          {/if}
        </div>

        <div class="footer-actions">
          {#if projectState.takeGenSettings.enableVideo}
            <button
              type="button"
              class="button secondary small"
              disabled={!hasInstalledModels}
              onclick={handleQuickPreview}
              title={hasInstalledModels ? "Quick draft preview" : "Install a model in the runner app first"}
            >
              ⚡ Preview
            </button>
          {/if}

          {#if !projectState.takeGenSettings.enableVideo && !projectState.takeGenSettings.enableSpeech}
            <button
              type="button"
              class="button primary small"
              disabled
              title="Please select Video Scene or Speech & Dialogue above"
            >
              Select Video or Speech
            </button>
          {:else if projectState.takeGenSettings.enableVideo && projectState.takeGenSettings.enableSpeech}
            <button
              type="button"
              class="button primary small"
              disabled={!hasInstalledModels}
              onclick={handleFullProduction}
              title={hasInstalledModels ? "Queue take with synchronized video and speech dialogue" : "Install a model in the runner app first"}
            >
              <Icon name="magic" size={14} /> Generate Video & Dialogue
            </button>
          {:else if projectState.takeGenSettings.enableVideo}
            <button
              type="button"
              class="button primary small"
              disabled={!hasInstalledModels}
              onclick={handleFullProduction}
              title={hasInstalledModels ? "Queue video take" : "Install a model in the runner app first"}
            >
              <Icon name="magic" size={14} /> Generate Video Take
            </button>
          {:else}
            <button
              type="button"
              class="button primary small"
              onclick={handleFullProduction}
              title="Queue speech audio take"
            >
              <Icon name="audio" size={14} /> Synthesize Speech Take
            </button>
          {/if}
        </div>
      </div>
    </div>

    <!-- Reference Picker Drawer when intentMode === "reference" -->
    {#if projectState.takeGenSettings.intentMode === "reference"}
      {@const activeRefIds = projectState.takeGenSettings.selectedReferenceAssetIds?.length
        ? projectState.takeGenSettings.selectedReferenceAssetIds
        : (projectState.takeGenSettings.selectedReferenceAssetId ? [projectState.takeGenSettings.selectedReferenceAssetId] : [])}
      <div class="reference-card" style="margin-bottom: 16px;">
        <div class="ref-top">
          <div class="ref-top-header">
            <span class="continuation-badge">🎨 Visual Reference Conditioning</span>
            <span class="ref-count-badge">{activeRefIds.length}/4 selected</span>
          </div>
          <p class="ref-desc">Select up to 4 images to condition character identity, environment consistency, or costume in MiniMax H3, Wan 2.1, and LTX:</p>
        </div>
        <div class="ref-grid">
          <!-- Upload custom image card -->
          <label class="ref-item upload-ref-card" title="Upload custom character or environment reference image">
            <input
              type="file"
              accept="image/png,image/jpeg,image/webp"
              class="hidden-file-input"
              onchange={async (e) => {
                const f = (e.currentTarget as HTMLInputElement).files?.[0];
                if (f) {
                  await addCustomReferenceAsset(f);
                  (e.currentTarget as HTMLInputElement).value = '';
                }
              }}
            />
            <div class="upload-ref-content">
              <span class="upload-plus">+</span>
              <span class="upload-label">Upload Image</span>
              <span class="upload-sub">PNG / JPG / WebP</span>
            </div>
          </label>

          {#each localAssets as asset (asset.id)}
            {@const isSelected = activeRefIds.includes(asset.id)}
            {@const selIdx = activeRefIds.indexOf(asset.id)}
            <button
              type="button"
              class="ref-item {isSelected ? 'selected' : ''}"
              onclick={() => setTakeReference(asset.id)}
            >
              <img src={asset.image} alt={asset.name} />
              <div class="ref-item-info">
                <span class="name">{asset.name}</span>
                <span class="loc">{asset.location}</span>
              </div>
              {#if isSelected}
                <span class="ref-check ref-badge-number">{selIdx + 1}</span>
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

  /* Modality Selector Bar */
  .modality-selector-bar {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 10px 14px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    background: rgba(15, 23, 42, 0.55);
    border-top-left-radius: 13px;
    border-top-right-radius: 13px;
  }
  .modality-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 14px;
    border-radius: 20px;
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.1);
    color: #94a3b8;
    transition: all 0.18s ease;
  }
  .modality-pill:hover {
    background: rgba(255, 255, 255, 0.09);
    color: #f1f5f9;
  }
  .modality-pill.active.video-active {
    background: rgba(168, 85, 247, 0.18);
    border-color: #a855f7;
    color: #e9d5ff;
    box-shadow: 0 0 12px rgba(168, 85, 247, 0.2);
  }
  .modality-pill.active.speech-active {
    background: rgba(56, 189, 248, 0.18);
    border-color: #38bdf8;
    color: #bae6fd;
    box-shadow: 0 0 12px rgba(56, 189, 248, 0.2);
  }
  .pill-check {
    font-size: 11px;
    font-weight: 800;
  }

  /* Empty Modality State */
  .empty-modality-prompt {
    padding: 34px 20px;
    text-align: center;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 6px;
    color: #94a3b8;
  }
  .empty-icon-ring {
    width: 44px;
    height: 44px;
    border-radius: 50%;
    background: rgba(255, 255, 255, 0.05);
    border: 1px dashed rgba(255, 255, 255, 0.15);
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 6px;
    color: #cbd5e1;
  }
  .empty-title {
    font-size: 13.5px;
    font-weight: 600;
    color: #f1f5f9;
    margin: 0;
  }
  .empty-subtitle {
    font-size: 11.5px;
    color: #64748b;
    margin: 0;
    max-width: 380px;
  }

  /* Section Containers */
  .section-container {
    position: relative;
  }
  .video-section {
    border-bottom: 1px solid rgba(255, 255, 255, 0.06);
  }
  .speech-section {
    background: rgba(14, 20, 36, 0.4);
    border-bottom: 1px solid rgba(255, 255, 255, 0.06);
    padding-bottom: 8px;
  }
  .section-label {
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 8px 18px 0;
    font-size: 10px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    color: #a855f7;
  }
  .section-label.speech-label {
    color: #38bdf8;
    padding-top: 12px;
  }

  /* Speech Input & Chips */
  .speech-input {
    min-height: 58px;
    padding-top: 8px;
  }
  .speech-chips-row {
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 0 16px 10px;
    flex-wrap: wrap;
  }
  .chips-label {
    font-size: 10px;
    color: #64748b;
    font-weight: 600;
  }
  .speech-example-chip {
    background: rgba(56, 189, 248, 0.08);
    border: 1px solid rgba(56, 189, 248, 0.22);
    color: #7dd3fc;
    font-size: 10px;
    font-weight: 500;
    border-radius: 12px;
    padding: 2px 9px;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .speech-example-chip:hover {
    background: rgba(56, 189, 248, 0.18);
    border-color: #38bdf8;
    color: #e0f2fe;
    transform: translateY(-1px);
  }

  /* Speech Voice Controls Toolbar */
  .speech-voice-toolbar {
    display: flex;
    flex-direction: column;
    gap: 8px;
    padding: 8px 14px;
    background: rgba(8, 12, 22, 0.4);
    border-top: 1px solid rgba(255, 255, 255, 0.04);
  }
  .voice-mode-tabs {
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .voice-tab-btn {
    background: transparent;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 6px;
    font-size: 10.5px;
    font-weight: 500;
    color: #94a3b8;
    padding: 3px 8px;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .voice-tab-btn:hover {
    color: #f1f5f9;
    background: rgba(255, 255, 255, 0.05);
  }
  .voice-tab-btn.active {
    background: rgba(56, 189, 248, 0.15);
    border-color: rgba(56, 189, 248, 0.4);
    color: #38bdf8;
    font-weight: 600;
  }
  .voice-select {
    min-width: 220px;
  }
  .voice-design-input {
    width: 100%;
    background: rgba(22, 29, 49, 0.85);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 6px;
    padding: 6px 10px;
    color: #f1f5f9;
    font-size: 11px;
    outline: none;
    box-sizing: border-box;
  }
  .voice-design-input:focus {
    border-color: #38bdf8;
  }
  .voice-clone-controls {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .clone-upload-btn {
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }
  .clone-selected-badge {
    font-size: 10.5px;
    color: #34d399;
    background: rgba(52, 211, 153, 0.12);
    padding: 2px 7px;
    border-radius: 4px;
    border: 1px solid rgba(52, 211, 153, 0.25);
  }
  .clone-clear-btn {
    background: transparent;
    border: none;
    color: #f87171;
    font-size: 11px;
    cursor: pointer;
    padding: 0 4px;
  }
  .audio-preview-wrap {
    padding: 4px 0;
  }
  .mini-audio-player {
    width: 100%;
    max-width: 320px;
    height: 30px;
  }
  .voice-clone-disclaimer {
    display: flex;
    align-items: flex-start;
    gap: 8px;
    padding: 8px 10px;
    border-radius: 6px;
    background: rgba(234, 179, 8, 0.08);
    border: 1px solid rgba(234, 179, 8, 0.25);
    color: #fef08a;
    font-size: 10px;
    line-height: 1.45;
  }
  .speech-speed-row {
    display: flex;
    align-items: center;
    gap: 10px;
    padding-top: 6px;
    border-top: 1px solid rgba(255, 255, 255, 0.05);
    flex-wrap: wrap;
  }
  .speed-label-group {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 11px;
    font-weight: 600;
    color: #bae6fd;
    cursor: help;
  }
  .speed-icon {
    font-size: 12px;
  }
  .speed-title {
    letter-spacing: 0.02em;
  }
  .speed-select {
    min-width: 190px;
  }
  .speed-active-pill {
    font-size: 10px;
    font-weight: 700;
    color: #38bdf8;
    background: rgba(56, 189, 248, 0.15);
    border: 1px solid rgba(56, 189, 248, 0.35);
    padding: 2px 7px;
    border-radius: 4px;
  }
  .speed-reset-btn {
    background: transparent;
    border: 1px solid rgba(255, 255, 255, 0.15);
    border-radius: 4px;
    color: #94a3b8;
    font-size: 10px;
    padding: 2px 6px;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .speed-reset-btn:hover {
    color: #f1f5f9;
    border-color: rgba(255, 255, 255, 0.3);
    background: rgba(255, 255, 255, 0.08);
  }

  /* Bottom Summary & Footer */
  .prompt-chat-footer {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 10px 14px;
    background: rgba(9, 13, 24, 0.65);
    border-bottom-left-radius: 13px;
    border-bottom-right-radius: 13px;
    flex-wrap: wrap;
  }
  .footer-info {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .mode-indicator {
    font-size: 10.5px;
    font-weight: 600;
    padding: 3px 8px;
    border-radius: 6px;
  }
  .mode-indicator.dual {
    background: rgba(168, 85, 247, 0.15);
    color: #d8b4fe;
    border: 1px solid rgba(168, 85, 247, 0.3);
  }
  .mode-indicator.video {
    background: rgba(168, 85, 247, 0.12);
    color: #c084fc;
    border: 1px solid rgba(168, 85, 247, 0.2);
  }
  .mode-indicator.speech {
    background: rgba(56, 189, 248, 0.12);
    color: #7dd3fc;
    border: 1px solid rgba(56, 189, 248, 0.2);
  }
  .mode-indicator.none {
    color: #64748b;
    font-style: italic;
  }
  .footer-actions {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-left: auto;
  }

  /* Multi-Reference & Upload Styling */
  .ref-top-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 4px;
  }
  .ref-count-badge {
    font-size: 11px;
    font-weight: 700;
    color: #a78bfa;
    background: rgba(167, 139, 250, 0.12);
    border: 1px solid rgba(167, 139, 250, 0.25);
    padding: 2px 8px;
    border-radius: 12px;
  }
  .upload-ref-card {
    border: 1px dashed rgba(255, 255, 255, 0.25);
    background: rgba(255, 255, 255, 0.02);
    display: flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    min-height: 120px;
    border-radius: 8px;
    transition: all 0.2s ease;
  }
  .upload-ref-card:hover {
    border-color: #a78bfa;
    background: rgba(167, 139, 250, 0.06);
  }
  .hidden-file-input {
    display: none;
  }
  .upload-ref-content {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 4px;
    color: #94a3b8;
  }
  .upload-plus {
    font-size: 24px;
    font-weight: 700;
    color: #a78bfa;
  }
  .upload-label {
    font-size: 12px;
    font-weight: 600;
    color: #f1f5f9;
  }
  .upload-sub {
    font-size: 10px;
    color: #64748b;
  }
  .ref-badge-number {
    position: absolute;
    top: 6px;
    right: 6px;
    width: 20px;
    height: 20px;
    background: #6366f1;
    color: white;
    border-radius: 50%;
    font-size: 11px;
    font-weight: 700;
    display: grid;
    place-items: center;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.4);
  }
  .ref-chips-group {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
  }
  .ref-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: rgba(99, 102, 241, 0.18);
    border: 1px solid rgba(99, 102, 241, 0.35);
    padding: 2px 7px;
    border-radius: 12px;
    font-size: 11px;
    color: #e0e7ff;
  }
  .ref-pill-img {
    width: 16px;
    height: 16px;
    border-radius: 3px;
    object-fit: cover;
  }
  .ref-pill-remove {
    background: none;
    border: none;
    color: #cbd5e1;
    font-size: 13px;
    line-height: 1;
    cursor: pointer;
    padding: 0 2px;
  }
  .ref-pill-remove:hover {
    color: #f87171;
  }
  .ref-clear-all {
    background: none;
    border: none;
    color: #94a3b8;
    font-size: 11px;
    cursor: pointer;
    text-decoration: underline;
    padding: 0 4px;
  }

  /* Character Chips & Toolbar Styling */
  .char-chips-group {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    background: rgba(168, 85, 247, 0.12) !important;
    border: 1px solid rgba(168, 85, 247, 0.35) !important;
  }
  .char-trigger-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: transparent;
    border: none;
    color: #f1f5f9;
    font-size: 11px;
    cursor: pointer;
    padding: 0;
  }
  .char-pill-avatar {
    width: 16px;
    height: 16px;
    border-radius: 50%;
    object-fit: cover;
  }
  .attached-assets-inline {
    display: inline-flex;
    flex-wrap: wrap;
    gap: 4px;
    align-items: center;
  }
  .char-asset-pill {
    background: rgba(168, 85, 247, 0.22);
    border-color: rgba(168, 85, 247, 0.4);
    color: #f3e8ff;
  }
  .char-asset-pill.audio {
    background: rgba(59, 130, 246, 0.2);
    border-color: rgba(59, 130, 246, 0.4);
    color: #dbeafe;
  }
  .tag-hint {
    color: #c084fc;
    font-size: 9px;
    opacity: 0.85;
  }
  .toolbar-char-btn {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(15, 23, 42, 0.7);
    border: 1px solid rgba(255, 255, 255, 0.12);
    color: #cbd5e1;
    border-radius: 6px;
    padding: 4px 9px;
    font-size: 11px;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .toolbar-char-btn:hover {
    background: rgba(255, 255, 255, 0.08);
    color: #f8fafc;
    border-color: rgba(255, 255, 255, 0.25);
  }
  .toolbar-char-btn.active {
    background: rgba(168, 85, 247, 0.2);
    border-color: #a855f7;
    color: #f3e8ff;
    font-weight: 600;
  }
  .char-btn-icon {
    font-size: 12px;
  }
  .char-asset-count-pill {
    background: #a855f7;
    color: #fff;
    font-size: 9px;
    font-weight: 700;
    padding: 1px 5px;
    border-radius: 10px;
    line-height: 1.2;
  }
  .ref-clear-all:hover {
    color: #f1f5f9;
  }
</style>
