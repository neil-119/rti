<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import { state as projectState, closeSequencePlayer } from './state.svelte.ts';
  import { createRtiApiClient, type Scene, type Take } from '$lib/api/rti';

  interface SceneSequenceItem {
    scene: Scene;
    take: Take | null;
    videoUrl: string;
  }

  let loading = $state(true);
  let sequenceItems = $state<SceneSequenceItem[]>([]);
  let currentIdx = $state(0);
  let isPlaying = $state(false);
  let activeBuffer = $state<'A' | 'B'>('A');

  let videoElementA: HTMLVideoElement | null = $state(null);
  let videoElementB: HTMLVideoElement | null = $state(null);

  let loadedUrlA = $state<string>('');
  let loadedUrlB = $state<string>('');

  const currentItem = $derived(sequenceItems[currentIdx] || null);
  const nextItem = $derived(sequenceItems[currentIdx + 1] || null);

  function resolveAssetUrl(assetFile?: string): string {
    if (!assetFile) return '/assets/scifi-city.png';
    if (assetFile.startsWith('http://') || assetFile.startsWith('https://') || assetFile.startsWith('/')) {
      return assetFile;
    }
    // Clean identifier: route to bundled static asset candidate or fallback
    return `/assets/${assetFile.replace(/^assets\//, '')}`;
  }

  async function loadSequence() {
    loading = true;
    try {
      const api = createRtiApiClient();
      // Resolve active episode
      const currentScene = projectState.scenes.find(s => s.id === projectState.selectedSceneId);
      const activeEpId = currentScene?.episode_id || projectState.episodes[0]?.id;
      const scenes = await api.listScenes(activeEpId);
      scenes.sort((a, b) => a.number - b.number);

      const items: SceneSequenceItem[] = [];
      for (const scene of scenes) {
        const takes = await api.listTakes(scene.id);
        const promotedId = projectState.promotedTakesByScene[scene.id];
        const promotedTake = (promotedId ? takes.find(t => t.id === promotedId) : null)
          || takes.find(t => t.status === 'Completed' || t.status === 'completed')
          || takes[0]
          || null;

        const assetFile = promotedTake?.image || scene.image;
        const videoUrl = resolveAssetUrl(assetFile);

        items.push({
          scene,
          take: promotedTake,
          videoUrl,
        });
      }
      sequenceItems = items;
      currentIdx = 0;
      loadedUrlA = '';
      loadedUrlB = '';
    } catch {
      sequenceItems = [];
    } finally {
      loading = false;
    }
  }

  $effect(() => {
    if (projectState.sequencePlayerOpen) {
      loadSequence();
    }
  });

  // Dual-buffer switching using reactive string trackers instead of DOM reflection
  $effect(() => {
    if (!currentItem) return;
    const isA = activeBuffer === 'A';
    const currentVideo = isA ? videoElementA : videoElementB;
    const currentLoaded = isA ? loadedUrlA : loadedUrlB;
    const preloadVideo = isA ? videoElementB : videoElementA;
    const preloadLoaded = isA ? loadedUrlB : loadedUrlA;

    if (currentVideo && currentLoaded !== currentItem.videoUrl) {
      if (isA) loadedUrlA = currentItem.videoUrl;
      else loadedUrlB = currentItem.videoUrl;
      currentVideo.src = currentItem.videoUrl;
      currentVideo.load();
      if (isPlaying) {
        currentVideo.play().catch(() => {});
      }
    }

    if (preloadVideo && nextItem && preloadLoaded !== nextItem.videoUrl) {
      if (isA) loadedUrlB = nextItem.videoUrl;
      else loadedUrlA = nextItem.videoUrl;
      preloadVideo.src = nextItem.videoUrl;
      preloadVideo.load();
    }
  });

  function togglePlay() {
    const active = activeBuffer === 'A' ? videoElementA : videoElementB;
    if (!active) return;
    if (active.paused) {
      active.play().then(() => { isPlaying = true; }).catch(() => {});
    } else {
      active.pause();
      isPlaying = false;
    }
  }

  function handleVideoEnded() {
    if (currentIdx < sequenceItems.length - 1) {
      currentIdx += 1;
      activeBuffer = activeBuffer === 'A' ? 'B' : 'A';
      const nextVid = activeBuffer === 'A' ? videoElementA : videoElementB;
      if (nextVid) {
        nextVid.play().then(() => { isPlaying = true; }).catch(() => {});
      }
    } else {
      isPlaying = false;
      currentIdx = 0;
    }
  }

  function selectSceneIdx(idx: number) {
    currentIdx = idx;
    activeBuffer = 'A';
    isPlaying = true;
  }
</script>

{#if projectState.sequencePlayerOpen}
  <!-- svelte-ignore a11y_click_events_have_key_events -->
  <!-- svelte-ignore a11y_no_static_element_interactions -->
  <div class="modal-backdrop" onclick={closeSequencePlayer}>
    <div class="sequence-modal-card" onclick={(e) => e.stopPropagation()}>
      <div class="modal-header">
        <div class="header-titles">
          <h2><Icon name="clapper" size={18} /> Live Sequence Preview</h2>
          <p>Continuous gapless playback of all scenes using promoted takes.</p>
        </div>
        <button type="button" class="close-btn" onclick={closeSequencePlayer} title="Close Player">✕</button>
      </div>

      <div class="player-stage">
        {#if loading}
          <div class="stage-loader">
            <span class="spinner"></span>
            <p>Loading scene sequence...</p>
          </div>
        {:else if sequenceItems.length === 0}
          <div class="stage-loader">
            <Icon name="clapper" size={32} />
            <p>No scenes or takes available in this episode.</p>
          </div>
        {:else}
          <!-- Dual Video Buffers for Zero-Latency Gapless Scene Transitions -->
          <!-- svelte-ignore a11y_media_has_caption -->
          <video
            bind:this={videoElementA}
            class="buffer-video {activeBuffer === 'A' ? 'active' : 'standby'}"
            onended={handleVideoEnded}
            playsinline
          ></video>
          <!-- svelte-ignore a11y_media_has_caption -->
          <video
            bind:this={videoElementB}
            class="buffer-video {activeBuffer === 'B' ? 'active' : 'standby'}"
            onended={handleVideoEnded}
            playsinline
          ></video>

          <!-- Scene Overlay Badge -->
          <div class="scene-overlay-badge">
            <span class="badge-num">Scene {currentItem?.scene.number ?? 1}</span>
            <span class="badge-name">{currentItem?.scene.name}</span>
            {#if currentItem?.take}
              <span class="badge-take">Take {currentItem.take.take_number ?? currentItem.take.id}</span>
            {/if}
          </div>
        {/if}
      </div>

      <!-- Controls & Multi-Scene Timeline Bar -->
      <div class="player-controls">
        <button type="button" class="play-btn" onclick={togglePlay}>
          {isPlaying ? '⏸ Pause' : '▶ Play Sequence'}
        </button>

        <div class="sequence-timeline">
          {#each sequenceItems as item, idx}
            <!-- svelte-ignore a11y_click_events_have_key_events -->
            <!-- svelte-ignore a11y_no_static_element_interactions -->
            <div
              class="timeline-segment {idx === currentIdx ? 'active' : ''} {item.take ? 'has-take' : 'missing'}"
              onclick={() => selectSceneIdx(idx)}
              title="Scene {item.scene.number}: {item.scene.name} {item.take ? `(Take ${item.take.take_number ?? item.take.id})` : '(No take)'}"
            >
              <span class="segment-label">Scene {item.scene.number}</span>
            </div>
          {/each}
        </div>
      </div>
    </div>
  </div>
{/if}

<style>
  .modal-backdrop {
    position: fixed;
    inset: 0;
    z-index: 9999;
    background: rgba(3, 7, 18, 0.85);
    backdrop-filter: blur(8px);
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 24px;
  }
  .sequence-modal-card {
    background: #0b0f19;
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 12px;
    width: 100%;
    max-width: 900px;
    overflow: hidden;
    box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.7);
    display: flex;
    flex-direction: column;
  }
  .modal-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 16px 20px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
  }
  .header-titles h2 {
    font-size: 16px;
    font-weight: 700;
    color: white;
    margin: 0;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .header-titles p {
    font-size: 12px;
    color: #94a3b8;
    margin: 2px 0 0 0;
  }
  .close-btn {
    background: transparent;
    border: none;
    color: #94a3b8;
    font-size: 18px;
    cursor: pointer;
    padding: 6px;
    border-radius: 6px;
  }
  .close-btn:hover {
    color: white;
    background: rgba(255, 255, 255, 0.1);
  }
  .player-stage {
    position: relative;
    width: 100%;
    aspect-ratio: 16 / 9;
    background: #000;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .buffer-video {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: contain;
    transition: opacity 0.15s ease-in-out;
  }
  .buffer-video.active {
    opacity: 1;
    z-index: 2;
  }
  .buffer-video.standby {
    opacity: 0;
    z-index: 1;
    pointer-events: none;
  }
  .stage-loader {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 12px;
    color: #94a3b8;
    font-size: 13px;
  }
  .spinner {
    width: 32px;
    height: 32px;
    border: 3px solid rgba(255, 255, 255, 0.1);
    border-top-color: #3b82f6;
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
  }
  @keyframes spin {
    to { transform: rotate(360deg); }
  }
  .scene-overlay-badge {
    position: absolute;
    top: 16px;
    left: 16px;
    z-index: 10;
    background: rgba(15, 23, 42, 0.8);
    backdrop-filter: blur(4px);
    border: 1px solid rgba(255, 255, 255, 0.15);
    border-radius: 6px;
    padding: 6px 12px;
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 12px;
  }
  .badge-num {
    color: #60a5fa;
    font-weight: 700;
  }
  .badge-name {
    color: white;
  }
  .badge-take {
    background: rgba(59, 130, 246, 0.25);
    color: #93c5fd;
    padding: 2px 6px;
    border-radius: 4px;
    font-size: 10px;
    font-weight: 600;
  }
  .player-controls {
    padding: 16px 20px;
    background: #0f172a;
    border-top: 1px solid rgba(255, 255, 255, 0.08);
    display: flex;
    align-items: center;
    gap: 16px;
  }
  .play-btn {
    background: #2563eb;
    color: white;
    border: none;
    border-radius: 6px;
    padding: 8px 16px;
    font-weight: 600;
    font-size: 13px;
    cursor: pointer;
    white-space: nowrap;
  }
  .play-btn:hover {
    background: #1d4ed8;
  }
  .sequence-timeline {
    display: flex;
    flex: 1;
    gap: 6px;
    height: 36px;
  }
  .timeline-segment {
    flex: 1;
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 4px;
    display: flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .timeline-segment.has-take {
    background: rgba(37, 99, 235, 0.2);
    border-color: rgba(37, 99, 235, 0.4);
  }
  .timeline-segment.active {
    background: #2563eb;
    border-color: #60a5fa;
  }
  .timeline-segment.active .segment-label {
    color: white;
    font-weight: 700;
  }
  .segment-label {
    font-size: 11px;
    color: #94a3b8;
    pointer-events: none;
  }
</style>
