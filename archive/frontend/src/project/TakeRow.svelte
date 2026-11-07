<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import type { Take } from '../lib/api/rti';
  import { createRtiApiClient } from '../lib/api/rti';
  import { state as projectState, selectTake } from './state.svelte.ts';
  import { showProjectToast } from './toasts.svelte.ts';

  interface Props {
    take: Take;
  }
  let { take }: Props = $props();

  const api = createRtiApiClient();
  let menuOpen = $state(false);
  let prioritizing = $state(false);

  const selected = $derived(projectState.selectedTake === take.id);
  const promoted = $derived(projectState.promotedTake === take.id);
  const isPrioritized = $derived((take.priority ?? 0) > 0);
  const isGenerating = $derived(
    take.status === 'Running' || take.status === 'running' || take.status === 'Generating' || take.status === 'generating'
  );
  const statusClass = $derived(
    take.status === 'Ready' || take.status === 'completed' || take.status === 'Completed'
      ? 'ready'
      : isGenerating
        ? 'generating'
        : take.status === 'Queued' || take.status === 'queued'
          ? 'queued'
          : 'pending',
  );

  function toggleMenu(e: MouseEvent) {
    e.stopPropagation();
    menuOpen = !menuOpen;
  }

  function closeMenu() {
    menuOpen = false;
  }

  async function handleTogglePrioritize(e: MouseEvent) {
    e.stopPropagation();
    closeMenu();
    prioritizing = true;
    const targetPriority = isPrioritized ? 0 : 1;
    try {
      const updated = await api.prioritizeTake(take.id, targetPriority);
      take.priority = updated.priority ?? targetPriority;
      const idx = projectState.takes.findIndex((t) => t.id === take.id);
      if (idx !== -1) {
        projectState.takes[idx] = { ...projectState.takes[idx], priority: take.priority };
      }
      if (targetPriority > 0) {
        showProjectToast(
          '⚡ Take Prioritized',
          `Take ${take.take_number ?? take.id} is now prioritized and guaranteed to run next!`,
        );
      } else {
        showProjectToast(
          'Priority Removed',
          `Take ${take.take_number ?? take.id} returned to standard queue ordering.`,
        );
      }
    } catch (err) {
      showProjectToast('Error', err instanceof Error ? err.message : 'Failed to prioritize take');
    } finally {
      prioritizing = false;
    }
  }

  function handlePromote(e: MouseEvent) {
    e.stopPropagation();
    closeMenu();
    projectState.promotedTake = take.id;
    if (take.scene_id) {
      projectState.promotedTakesByScene[take.scene_id] = take.id;
    }
    showProjectToast('Take Promoted', `Take ${take.take_number ?? take.id} is now the scene's promoted take.`);
  }

  async function handleDelete(e: MouseEvent) {
    e.stopPropagation();
    closeMenu();
    try {
      await api.deleteTake(take.id);
      projectState.takes = projectState.takes.filter((t) => t.id !== take.id);
      showProjectToast('Take Deleted', `Take ${take.take_number ?? take.id} deleted.`);
    } catch (err) {
      showProjectToast('Error', err instanceof Error ? err.message : 'Failed to delete take');
    }
  }
  function sanitizeCssUrl(raw?: string): string {
    if (!raw) return 'none';
    const trimmed = raw.trim();
    if (/^(javascript|vbscript|data:text\/html)/i.test(trimmed)) return 'none';
    const safe = trimmed.replace(/['"()\\;\r\n<>]/g, (c) => `\\${c.charCodeAt(0).toString(16)} `);
    return `url('${safe}')`;
  }

  function sanitizeCssPos(raw?: string): string {
    if (!raw) return 'center';
    return /^[a-zA-Z0-9%\s.-]+$/.test(raw) ? raw : 'center';
  }
</script>

<svelte:window onclick={closeMenu} onkeydown={(e) => e.key === 'Escape' && closeMenu()} />

<div
  class="take-row {selected ? 'selected' : ''} {promoted ? 'promoted' : ''} {isPrioritized ? 'is-prioritized' : ''}"
  role="button"
  tabindex="0"
  onclick={() => selectTake(take.id)}
  onkeydown={(e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      selectTake(take.id);
    }
  }}
>
  {#if take.enable_video === false}
    <div class="take-thumb audio-take-thumb" title="Speech Audio Take (44.1 kHz WAV)">
      <Icon name="audio" size={20} />
    </div>
  {:else}
    <div class="take-thumb" style:background-image={sanitizeCssUrl(take.image)} style:background-position={sanitizeCssPos(take.pos)}></div>
  {/if}
  <div class="take-copy">
    <h3>
      Take {take.take_number ?? take.id}
      {#if isPrioritized}
        <span class="prioritized-badge">⚡ PRIORITIZED (RUN NEXT)</span>
      {/if}
      {#if promoted}
        <span class="promoted-badge">PROMOTED</span>
      {/if}
    </h3>
    <p>Status: {take.status}</p>
    <div class="take-meta">
      {#if take.quality === 'preview'}
        <span class="quality-badge preview">⚡ PREVIEW</span>
      {:else}
        <span class="quality-badge prod">🎬 PROD</span>
      {/if}
      <span class="model-tag">{take.model_id || 'wan-2.1'}</span>
      <span>{take.duration || '0:05'}</span>
      <span>{take.res || '720p'}</span>
      {#if take.enable_video !== false}
        <span class="modality-tag video">🎬 Video</span>
      {/if}
      {#if take.enable_speech || take.speech_prompt}
        <span class="modality-tag speech">🎙️ Speech</span>
      {/if}
      {#if take.video_ambient_audio === false}
        <span class="modality-tag muted" title="Ambient audio muted">🔇 Muted Amb</span>
      {:else if take.audio !== false}
        <span class="audio-badge" title="Includes ambient / synchronized audio">🎵 Audio</span>
      {/if}
      {#if take.reference_audio}
        <span class="modality-tag clone" title="Cloned from reference audio">🗣️ Cloned</span>
      {/if}
      {#if take.speed && take.speed !== 1.0}
        <span class="modality-tag speed" title="Method 1 Pitch-Preserved Time Stretch ({take.speed}x)">⚡ {take.speed}x Spd</span>
      {/if}
      {#if take.character_id}
        {@const char = projectState.characters.find(c => c.id === take.character_id)}
        <span class="modality-tag char" title="Character identity conditioning">👤 {char ? char.name : 'Character'}</span>
      {/if}
      {#if take.lip_sync && take.enable_video !== false && (take.enable_speech || take.speech_prompt)}
        <span class="modality-tag lipsync" title="Frame-accurate speech lip sync enabled">👄 Lip-Sync</span>
      {/if}
      {#if take.references && take.references.length > 0}
        <span class="modality-tag reference" title="Visual reference conditioned ({take.references.length} image{take.references.length > 1 ? 's' : ''})">🎨 {take.references.length} Ref</span>
      {/if}
      {#if take.continuation || take.first_frame}
        <span class="modality-tag continuation" title="I2V continuation from previous frame">🔄 Cont</span>
      {/if}
      <span>{take.created_at ? new Date(take.created_at).toLocaleTimeString() : ''}</span>
    </div>
  </div>
  <div class="take-actions">
    <span class="status {statusClass}">
      {#if isGenerating}
        <span class="pulse-dot"></span>
        <span>
          {#if take.step && take.total_steps}
            Step {take.step}/{take.total_steps} ({take.progress ?? 0}%)
          {:else if take.progress !== undefined && take.progress !== null}
            Generating {take.progress}%
          {:else}
            Generating...
          {/if}
        </span>
        {#if take.progress !== undefined && take.progress !== null}
          <span class="take-progress-bar">
            <span class="take-progress-fill" style="width: {take.progress}%;"></span>
          </span>
        {/if}
      {:else}
        {take.status}
      {/if}
    </span>
    {#if take.status === 'Ready' || take.status === 'completed' || take.status === 'Completed'}
      <button class="icon-button" onclick={(e) => {
        e.stopPropagation();
        if (take.image) {
          showProjectToast(`Take ${take.take_number ?? take.id}`, `Asset ready in enclave: ${take.image}`);
        } else {
          showProjectToast(`Take ${take.take_number ?? take.id}`, 'Preview playback would open here.');
        }
      }}><Icon name="play" size={15} /></button>
    {/if}
    <div class="dots-wrapper">
      <button
        class="icon-button dots-btn"
        aria-label="Take actions"
        aria-haspopup="true"
        aria-expanded={menuOpen}
        onclick={toggleMenu}
      >
        <Icon name="dots" size={14} />
      </button>

      {#if menuOpen}
        <div
          class="dropdown-menu"
          role="menu"
          tabindex="-1"
          onclick={(e) => e.stopPropagation()}
          onkeydown={(e) => e.stopPropagation()}
        >
          <button
            class="menu-item prioritize-action"
            role="menuitem"
            onclick={handleTogglePrioritize}
            disabled={prioritizing}
          >
            {#if isPrioritized}
              <span>⚪ Deprioritize</span>
            {:else}
              <span>⚡ Prioritize (Run Next)</span>
            {/if}
          </button>
          <button class="menu-item" role="menuitem" onclick={handlePromote}>
            <span>⭐ Promote Take</span>
          </button>
          <button class="menu-item delete-action" role="menuitem" onclick={handleDelete}>
            <span>🗑️ Delete Take</span>
          </button>
        </div>
      {/if}
    </div>
  </div>
</div>

<style>
  .dots-wrapper {
    position: relative;
    display: inline-block;
  }
  .dropdown-menu {
    position: absolute;
    right: 0;
    top: calc(100% + 4px);
    z-index: 100;
    background: #0f172a;
    border: 1px solid rgba(255, 255, 255, 0.15);
    border-radius: 8px;
    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.6);
    min-width: 190px;
    padding: 4px;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .menu-item {
    background: transparent;
    border: none;
    color: #e2e8f0;
    text-align: left;
    padding: 7px 10px;
    border-radius: 5px;
    font-size: 11px;
    cursor: pointer;
    display: flex;
    align-items: center;
    gap: 6px;
    transition: background 0.15s ease;
  }
  .menu-item:hover {
    background: rgba(255, 255, 255, 0.08);
  }
  .menu-item.prioritize-action {
    color: #f59e0b;
    font-weight: 600;
  }
  .menu-item.prioritize-action:hover {
    background: rgba(245, 158, 11, 0.15);
  }
  .menu-item.delete-action {
    color: #ef4444;
  }
  .menu-item.delete-action:hover {
    background: rgba(239, 68, 68, 0.15);
  }
  .audio-badge {
    color: #34d399;
    background: rgba(52, 211, 153, 0.12);
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 9.5px;
    border: 1px solid rgba(52, 211, 153, 0.25);
  }
  .audio-take-thumb {
    background: rgba(14, 20, 36, 0.85);
    border: 1px dashed rgba(56, 189, 248, 0.4);
    display: flex;
    align-items: center;
    justify-content: center;
    color: #38bdf8;
  }
  .modality-tag {
    font-size: 9px;
    font-weight: 600;
    padding: 1px 5px;
    border-radius: 4px;
  }
  .modality-tag.video {
    color: #c084fc;
    background: rgba(168, 85, 247, 0.12);
    border: 1px solid rgba(168, 85, 247, 0.25);
  }
  .modality-tag.speech {
    color: #38bdf8;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.25);
  }
  .modality-tag.muted {
    color: #94a3b8;
    background: rgba(148, 163, 184, 0.12);
    border: 1px solid rgba(148, 163, 184, 0.25);
  }
  .modality-tag.clone {
    color: #f59e0b;
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(245, 158, 11, 0.25);
  }
  .modality-tag.speed {
    color: #38bdf8;
    background: rgba(56, 189, 248, 0.15);
    border: 1px solid rgba(56, 189, 248, 0.35);
  }
  .modality-tag.lipsync {
    color: #f472b6;
    background: rgba(236, 72, 153, 0.12);
    border: 1px solid rgba(236, 72, 153, 0.25);
  }
  .modality-tag.reference {
    color: #a78bfa;
    background: rgba(167, 139, 250, 0.12);
    border: 1px solid rgba(167, 139, 250, 0.25);
  }
  .modality-tag.continuation {
    color: #34d399;
    background: rgba(52, 211, 153, 0.12);
    border: 1px solid rgba(52, 211, 153, 0.25);
  }
  .prioritized-badge {
    color: #f59e0b;
    font-size: 9px;
    font-weight: 800;
    margin-left: 5px;
    background: rgba(245, 158, 11, 0.15);
    padding: 1px 5px;
    border-radius: 4px;
    border: 1px solid rgba(245, 158, 11, 0.3);
  }
  .quality-badge {
    font-size: 8.5px;
    font-weight: 800;
    padding: 1px 5px;
    border-radius: 3px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }
  .quality-badge.preview {
    background: rgba(56, 189, 248, 0.15);
    color: #38bdf8;
    border: 1px solid rgba(56, 189, 248, 0.35);
  }
  .quality-badge.prod {
    background: rgba(168, 85, 247, 0.15);
    color: #c084fc;
    border: 1px solid rgba(168, 85, 247, 0.35);
  }
  .model-tag {
    color: #94a3b8;
    font-size: 9.5px;
    font-weight: 600;
    background: rgba(255, 255, 255, 0.05);
    padding: 1px 4px;
    border-radius: 3px;
  }
  :global(.take-row.is-prioritized) {
    border-color: rgba(245, 158, 11, 0.45) !important;
    box-shadow: inset 3px 0 0 #f59e0b;
  }
  .pulse-dot {
    display: inline-block;
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background-color: #38bdf8;
    margin-right: 4px;
    animation: pulse 1.5s infinite;
  }
  .take-progress-bar {
    display: inline-block;
    width: 44px;
    height: 4px;
    background: rgba(255, 255, 255, 0.12);
    border-radius: 9999px;
    overflow: hidden;
    margin-left: 6px;
    vertical-align: middle;
  }
  .take-progress-fill {
    display: block;
    height: 100%;
    background: linear-gradient(90deg, #38bdf8, #34d399);
    border-radius: 9999px;
    transition: width 0.3s ease;
  }
  .modality-tag.char {
    background: rgba(168, 85, 247, 0.18);
    border: 1px solid rgba(168, 85, 247, 0.4);
    color: #e9d5ff;
  }
  @keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.3; transform: scale(0.8); }
  }
</style>
