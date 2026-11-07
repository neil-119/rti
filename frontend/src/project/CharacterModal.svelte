<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import {
    state as projectState,
    toggleCharacterModal,
    selectTakeCharacter,
    attachCharacterAssetToTake,
    detachCharacterAssetFromTake,
    saveCharacter,
    addAssetToCharacter,
    deleteAssetFromCharacter,
  } from './state.svelte.ts';
  import type { Character, CharacterAsset, CharacterAssetKind } from '../lib/api/rti';

  let selectedCharId = $state<string | null>(null);
  let activeTab = $state<'all' | 'image' | 'audio'>('all');
  let selectedTag = $state<string | null>(null);
  let searchQuery = $state('');

  // Character creation form state
  let isCreatingCharacter = $state(false);
  let newCharName = $state('');
  let newCharDesc = $state('');
  let newCharAvatar = $state('');
  let newCharPromptPrefix = $state('');

  // Asset creation form state
  let isAddingAsset = $state(false);
  let newAssetKind = $state<CharacterAssetKind>('image');
  let newAssetName = $state('');
  let newAssetUrl = $state('');
  let newAssetTagsInput = $state('');
  let newAssetRefText = $state('');
  let newAssetIsDefault = $state(false);

  // Sync selected character with active character if none explicitly selected
  $effect(() => {
    if (selectedCharId === null && projectState.characters.length > 0) {
      selectedCharId = projectState.takeGenSettings.characterId || projectState.characters[0].id;
    }
  });

  const activeCharacter = $derived<Character | null>(
    projectState.characters.find((c: Character) => c.id === selectedCharId) || projectState.characters[0] || null
  );

  // Extract all unique tags across the selected character's assets
  const availableTags = $derived.by(() => {
    if (!activeCharacter) return [];
    const set = new Set<string>();
    for (const a of activeCharacter.assets) {
      for (const t of a.tags) {
        if (t.trim()) set.add(t.trim().toLowerCase());
      }
    }
    return Array.from(set).sort();
  });

  // Filtered assets for active character
  const filteredAssets = $derived.by(() => {
    if (!activeCharacter) return [];
    const curTag = selectedTag;
    return activeCharacter.assets.filter((a: CharacterAsset) => {
      if (activeTab !== 'all' && a.kind !== activeTab) return false;
      if (curTag && !a.tags.some((t: string) => t.toLowerCase() === curTag.toLowerCase())) {
        return false;
      }
      if (searchQuery.trim()) {
        const q = searchQuery.toLowerCase();
        const matchesName = a.name.toLowerCase().includes(q);
        const matchesTag = a.tags.some((t: string) => t.toLowerCase().includes(q));
        const matchesRef = a.reference_text?.toLowerCase().includes(q);
        if (!matchesName && !matchesTag && !matchesRef) return false;
      }
      return true;
    });
  });

  async function handleCreateCharacter() {
    if (!newCharName.trim()) return;
    const created = await saveCharacter({
      name: newCharName.trim(),
      description: newCharDesc.trim() || undefined,
      avatar_url: newCharAvatar.trim() || undefined,
      default_prompt_prefix: newCharPromptPrefix.trim() || undefined,
    });
    selectedCharId = created.id;
    isCreatingCharacter = false;
    newCharName = '';
    newCharDesc = '';
    newCharAvatar = '';
    newCharPromptPrefix = '';
  }

  async function handleAddAsset() {
    if (!activeCharacter || !newAssetName.trim() || !newAssetUrl.trim()) return;
    const tags = newAssetTagsInput
      .split(',')
      .map((t) => t.trim().toLowerCase())
      .filter(Boolean);

    await addAssetToCharacter(activeCharacter.id, {
      kind: newAssetKind,
      name: newAssetName.trim(),
      url: newAssetUrl.trim(),
      tags,
      reference_text: newAssetRefText.trim() || undefined,
      is_default: newAssetIsDefault,
    });

    isAddingAsset = false;
    newAssetName = '';
    newAssetUrl = '';
    newAssetTagsInput = '';
    newAssetRefText = '';
    newAssetIsDefault = false;
  }

  function handleFileUpload(e: Event) {
    const input = e.target as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) return;

    if (file.type.startsWith('audio/')) {
      newAssetKind = 'audio';
    } else {
      newAssetKind = 'image';
    }
    if (!newAssetName) {
      newAssetName = file.name.replace(/\.[^/.]+$/, '');
    }
    // Create object URL for client preview
    newAssetUrl = URL.createObjectURL(file);
  }
</script>

{#if projectState.characterModalOpen}
  <div
    class="modal-backdrop"
    role="button"
    tabindex="-1"
    aria-label="Close dialog"
    onclick={(e) => e.target === e.currentTarget && toggleCharacterModal(false)}
    onkeydown={(e) => {
      if (e.key === 'Escape') toggleCharacterModal(false);
    }}
  >
    <div class="modal character-modal" role="dialog" aria-modal="true" aria-labelledby="char-modal-title">
      <!-- Modal Header -->
      <div class="modal-head">
        <div class="head-info">
          <div class="title-row">
            <span class="icon-wrap">👤</span>
            <h2 id="char-modal-title">Character Menu & Reference Assets</h2>
          </div>
          <p class="subtitle">
            Tag images and voice clips under character profiles to attach them as reference frames and cloned speech in takes.
          </p>
        </div>
        <button class="icon-button close-btn" onclick={() => toggleCharacterModal(false)} title="Close">
          <Icon name="close" size={16} />
        </button>
      </div>

      <!-- Modal Body (Two-Column Layout) -->
      <div class="modal-body char-modal-body">
        <!-- Left Sidebar: Character List -->
        <div class="char-sidebar">
          <div class="char-sidebar-head">
            <span class="sidebar-title">Characters ({projectState.characters.length})</span>
            <button
              class="button secondary mini add-char-btn"
              onclick={() => {
                isCreatingCharacter = !isCreatingCharacter;
              }}
            >
              {isCreatingCharacter ? 'Cancel' : '+ New'}
            </button>
          </div>

          {#if isCreatingCharacter}
            <div class="create-char-form">
              <h4>New Character</h4>
              <input
                type="text"
                placeholder="Character Name (e.g. Donald Trump)"
                bind:value={newCharName}
                class="form-input"
              />
              <textarea
                placeholder="Description / Appearance"
                bind:value={newCharDesc}
                class="form-textarea"
                rows="2"
              ></textarea>
              <input
                type="text"
                placeholder="Avatar Image URL (optional)"
                bind:value={newCharAvatar}
                class="form-input"
              />
              <input
                type="text"
                placeholder="Default Prompt Trigger (e.g. 90s anime style)"
                bind:value={newCharPromptPrefix}
                class="form-input"
              />
              <button
                class="button primary small full-width"
                onclick={handleCreateCharacter}
                disabled={!newCharName.trim()}
              >
                Save Character
              </button>
            </div>
          {/if}

          <div class="char-list">
            {#each projectState.characters as char (char.id)}
              {@const isSelected = char.id === selectedCharId}
              {@const isActiveTakeChar = char.id === projectState.takeGenSettings.characterId}
              {@const imgCount = char.assets.filter((a: CharacterAsset) => a.kind === 'image').length}
              {@const audioCount = char.assets.filter((a: CharacterAsset) => a.kind === 'audio').length}
              <button
                type="button"
                class="char-list-item {isSelected ? 'selected' : ''} {isActiveTakeChar ? 'active-take-char' : ''}"
                onclick={() => {
                  selectedCharId = char.id;
                  selectedTag = null;
                }}
              >
                <div class="char-avatar-wrap">
                  {#if char.avatar_url}
                    <img src={char.avatar_url} alt={char.name} class="char-avatar-img" />
                  {:else}
                    <div class="char-avatar-fallback">👤</div>
                  {/if}
                  {#if isActiveTakeChar}
                    <span class="active-badge-dot" title="Active on Take"></span>
                  {/if}
                </div>
                <div class="char-item-meta">
                  <div class="char-item-name-row">
                    <strong class="char-item-name">{char.name}</strong>
                    {#if isActiveTakeChar}
                      <span class="take-active-label">ACTIVE</span>
                    {/if}
                  </div>
                  <div class="char-badges-row">
                    <span class="badge-count">🖼️ {imgCount}</span>
                    <span class="badge-count">🎙️ {audioCount}</span>
                  </div>
                </div>
              </button>
            {/each}
          </div>
        </div>

        <!-- Right Main Panel: Character Asset Hub -->
        <div class="char-main">
          {#if activeCharacter}
            {@const isTakeChar = activeCharacter.id === projectState.takeGenSettings.characterId}
            <!-- Character Profile Header -->
            <div class="char-profile-header">
              <div class="profile-left">
                <div class="profile-avatar">
                  {#if activeCharacter.avatar_url}
                    <img src={activeCharacter.avatar_url} alt={activeCharacter.name} />
                  {:else}
                    <div class="avatar-large-fallback">👤</div>
                  {/if}
                </div>
                <div class="profile-info">
                  <div class="profile-name-row">
                    <h3>{activeCharacter.name}</h3>
                    {#if isTakeChar}
                      <span class="status-pill active">Active on Take</span>
                    {/if}
                  </div>
                  {#if activeCharacter.description}
                    <p class="profile-desc">{activeCharacter.description}</p>
                  {/if}
                  {#if activeCharacter.default_prompt_prefix}
                    <div class="prompt-prefix-tag">
                      <span class="prefix-label">Prompt Trigger:</span>
                      <code>"{activeCharacter.default_prompt_prefix}"</code>
                    </div>
                  {/if}
                </div>
              </div>
              <div class="profile-actions">
                {#if isTakeChar}
                  <button
                    class="button secondary small"
                    onclick={() => selectTakeCharacter(null)}
                  >
                    Clear from Take
                  </button>
                {:else}
                  <button
                    class="button primary small"
                    onclick={() => selectTakeCharacter(activeCharacter.id)}
                  >
                    Set as Take Character
                  </button>
                {/if}
              </div>
            </div>

            <!-- Asset Filters & Search Bar -->
            <div class="asset-filter-bar">
              <div class="tabs-group">
                <button
                  class="filter-tab {activeTab === 'all' ? 'active' : ''}"
                  onclick={() => { activeTab = 'all'; }}
                >
                  All ({activeCharacter.assets.length})
                </button>
                <button
                  class="filter-tab {activeTab === 'image' ? 'active' : ''}"
                  onclick={() => { activeTab = 'image'; }}
                >
                  🖼️ Images ({activeCharacter.assets.filter((a: CharacterAsset) => a.kind === 'image').length})
                </button>
                <button
                  class="filter-tab {activeTab === 'audio' ? 'active' : ''}"
                  onclick={() => { activeTab = 'audio'; }}
                >
                  🎙️ Voices ({activeCharacter.assets.filter((a: CharacterAsset) => a.kind === 'audio').length})
                </button>
              </div>

              <div class="filter-right">
                <input
                  type="text"
                  placeholder="Search assets or tags..."
                  bind:value={searchQuery}
                  class="asset-search-input"
                />
                <button
                  class="button primary small"
                  onclick={() => { isAddingAsset = !isAddingAsset; }}
                >
                  {isAddingAsset ? 'Cancel' : '+ Add Asset'}
                </button>
              </div>
            </div>

            <!-- Dynamic Tag Cloud Pills -->
            {#if availableTags.length > 0}
              <div class="tag-cloud">
                <span class="tag-cloud-label">Filter by tag:</span>
                <button
                  type="button"
                  class="tag-pill {selectedTag === null ? 'active' : ''}"
                  onclick={() => { selectedTag = null; }}
                >
                  All Tags
                </button>
                {#each availableTags as tag}
                  <button
                    type="button"
                    class="tag-pill {selectedTag === tag ? 'active' : ''}"
                    onclick={() => {
                      selectedTag = selectedTag === tag ? null : tag;
                    }}
                  >
                    #{tag}
                  </button>
                {/each}
              </div>
            {/if}

            <!-- Add Asset Form -->
            {#if isAddingAsset}
              <div class="add-asset-box">
                <h4>Attach New Asset to {activeCharacter.name}</h4>
                <div class="form-row">
                  <div class="form-field">
                    <label for="asset-kind-select">Asset Type</label>
                    <select id="asset-kind-select" bind:value={newAssetKind} class="form-select">
                      <option value="image">🖼️ Visual Image Reference</option>
                      <option value="audio">🎙️ Voice Reference Audio Clip</option>
                    </select>
                  </div>
                  <div class="form-field">
                    <label for="asset-name-input">Asset Name / Title</label>
                    <input
                      id="asset-name-input"
                      type="text"
                      placeholder="e.g. Cel Anime Close-up, Battle Yell"
                      bind:value={newAssetName}
                      class="form-input"
                    />
                  </div>
                </div>

                <div class="form-row">
                  <div class="form-field flex-2">
                    <label for="asset-url-input">File Path or URL</label>
                    <div class="file-url-group">
                      <input
                        id="asset-url-input"
                        type="text"
                        placeholder="/assets/sample.png or file path"
                        bind:value={newAssetUrl}
                        class="form-input"
                      />
                      <label class="button secondary small file-browse-btn">
                        Browse...
                        <input
                          type="file"
                          accept={newAssetKind === 'image' ? 'image/*' : 'audio/*'}
                          onchange={handleFileUpload}
                          style="display:none;"
                        />
                      </label>
                    </div>
                  </div>
                  <div class="form-field flex-2">
                    <label for="asset-tags-input">Tags (comma-separated)</label>
                    <input
                      id="asset-tags-input"
                      type="text"
                      placeholder="anime, closeup, shout, suit"
                      bind:value={newAssetTagsInput}
                      class="form-input"
                    />
                  </div>
                </div>

                {#if newAssetKind === 'audio'}
                  <div class="form-field">
                    <label for="asset-transcript-input">Speech Transcript (Reference Text)</label>
                    <input
                      id="asset-transcript-input"
                      type="text"
                      placeholder="Exact spoken words for voice cloning assistance"
                      bind:value={newAssetRefText}
                      class="form-input"
                    />
                  </div>
                {/if}

                <div class="form-footer-row">
                  <label class="checkbox-label">
                    <input type="checkbox" bind:checked={newAssetIsDefault} />
                    <span>Set as default {newAssetKind} for this character</span>
                  </label>
                  <button
                    class="button primary small"
                    onclick={handleAddAsset}
                    disabled={!newAssetName.trim() || !newAssetUrl.trim()}
                  >
                    Save Asset
                  </button>
                </div>
              </div>
            {/if}

            <!-- Tagged Assets Gallery -->
            <div class="assets-gallery">
              {#if filteredAssets.length === 0}
                <div class="empty-assets">
                  <p>No {activeTab === 'all' ? '' : activeTab} assets match the current filter.</p>
                </div>
              {:else}
                <div class="assets-grid">
                  {#each filteredAssets as asset (asset.id)}
                    {@const isAttached = projectState.takeGenSettings.attachedCharacterAssetIds.includes(asset.id)}
                    <div class="asset-card-item {isAttached ? 'attached' : ''}">
                      <!-- Card Media Preview -->
                      <div class="asset-media-preview">
                        {#if asset.kind === 'image'}
                          <img src={asset.url} alt={asset.name} class="asset-img" />
                        {:else}
                          <div class="audio-preview-box">
                            <span class="audio-big-icon">🎙️</span>
                            <audio controls src={asset.url} class="compact-audio-player"></audio>
                          </div>
                        {/if}

                        {#if asset.is_default}
                          <span class="default-badge" title="Default Character Asset">★ Default</span>
                        {/if}
                      </div>

                      <!-- Card Details -->
                      <div class="asset-card-details">
                        <div class="asset-title-row">
                          <strong class="asset-card-title">{asset.name}</strong>
                          <button
                            class="delete-asset-btn"
                            onclick={() => deleteAssetFromCharacter(activeCharacter.id, asset.id)}
                            title="Delete Asset"
                          >
                            ×
                          </button>
                        </div>

                        {#if asset.reference_text}
                          <p class="asset-transcript" title={asset.reference_text}>
                            "{asset.reference_text}"
                          </p>
                        {/if}

                        <!-- Tag Pills -->
                        {#if asset.tags.length > 0}
                          <div class="asset-tags-wrap">
                            {#each asset.tags as tag}
                              <button
                                type="button"
                                class="asset-tag-chip {selectedTag === tag ? 'active' : ''}"
                                onclick={() => {
                                  selectedTag = selectedTag === tag ? null : tag;
                                }}
                              >
                                #{tag}
                              </button>
                            {/each}
                          </div>
                        {/if}

                        <!-- Action Button -->
                        <div class="asset-action-row">
                          {#if isAttached}
                            <button
                              class="button secondary mini attached-btn"
                              onclick={() => detachCharacterAssetFromTake(asset.id)}
                            >
                              ✓ Attached to Take (Remove)
                            </button>
                          {:else if asset.kind === 'image'}
                            <button
                              class="button primary mini attach-btn"
                              onclick={() => attachCharacterAssetToTake(activeCharacter, asset)}
                            >
                              📎 Attach Reference Frame
                            </button>
                          {:else}
                            <button
                              class="button primary mini attach-btn"
                              onclick={() => attachCharacterAssetToTake(activeCharacter, asset)}
                            >
                              🎙️ Attach Voice Clip
                            </button>
                          {/if}
                        </div>
                      </div>
                    </div>
                  {/each}
                </div>
              {/if}
            </div>
          {:else}
            <div class="no-character-selected">
              <p>No character selected. Create a character on the left to get started.</p>
            </div>
          {/if}
        </div>
      </div>

      <!-- Modal Footer -->
      <div class="modal-footer char-modal-footer">
        <div class="footer-left">
          {#if projectState.takeGenSettings.characterId}
            {@const activeChar = projectState.characters.find((c: Character) => c.id === projectState.takeGenSettings.characterId)}
            <span class="active-summary">
              Active Take Character: <strong>{activeChar ? activeChar.name : projectState.takeGenSettings.characterId}</strong>
              ({projectState.takeGenSettings.attachedCharacterAssetIds.length} asset(s) attached)
            </span>
          {:else}
            <span class="active-summary muted">No character attached to current take.</span>
          {/if}
        </div>
        <button class="button primary small" onclick={() => toggleCharacterModal(false)}>
          Done
        </button>
      </div>
    </div>
  </div>
{/if}

<style>
  .character-modal {
    width: 95vw;
    max-width: 1100px;
    height: 85vh;
    max-height: 850px;
    display: flex;
    flex-direction: column;
    background: #0f172a;
    border: 1px solid rgba(168, 85, 247, 0.35);
    border-radius: 12px;
    box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.8), 0 0 20px rgba(168, 85, 247, 0.2);
    overflow: hidden;
  }

  .head-info .title-row {
    display: flex;
    align-items: center;
    gap: 8px;
  }

  .icon-wrap {
    font-size: 20px;
  }

  .subtitle {
    margin: 4px 0 0;
    font-size: 13px;
    color: #94a3b8;
  }

  .char-modal-body {
    flex: 1;
    display: flex;
    overflow: hidden;
    padding: 0;
    background: #090d16;
  }

  /* Left Sidebar */
  .char-sidebar {
    width: 280px;
    border-right: 1px solid rgba(255, 255, 255, 0.08);
    display: flex;
    flex-direction: column;
    background: rgba(15, 23, 42, 0.95);
  }

  .char-sidebar-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 14px 16px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
  }

  .sidebar-title {
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #94a3b8;
  }

  .create-char-form {
    padding: 12px;
    background: rgba(30, 41, 59, 0.6);
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .create-char-form h4 {
    margin: 0;
    font-size: 13px;
    color: #e2e8f0;
  }

  .form-input,
  .form-textarea,
  .form-select {
    width: 100%;
    background: #090d16;
    border: 1px solid rgba(255, 255, 255, 0.15);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12px;
    color: #f8fafc;
    box-sizing: border-box;
  }

  .form-input:focus,
  .form-textarea:focus,
  .form-select:focus {
    border-color: #a855f7;
    outline: none;
  }

  .char-list {
    flex: 1;
    overflow-y: auto;
    padding: 8px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }

  .char-list-item {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 10px;
    border-radius: 8px;
    background: transparent;
    border: 1px solid transparent;
    text-align: left;
    cursor: pointer;
    transition: all 0.15s ease;
  }

  .char-list-item:hover {
    background: rgba(255, 255, 255, 0.05);
  }

  .char-list-item.selected {
    background: rgba(168, 85, 247, 0.18);
    border-color: rgba(168, 85, 247, 0.4);
  }

  .char-list-item.active-take-char {
    box-shadow: inset 3px 0 0 #a855f7;
  }

  .char-avatar-wrap {
    position: relative;
    width: 36px;
    height: 36px;
    border-radius: 50%;
    overflow: visible;
    flex-shrink: 0;
  }

  .char-avatar-img {
    width: 36px;
    height: 36px;
    border-radius: 50%;
    object-fit: cover;
    border: 1px solid rgba(255, 255, 255, 0.2);
  }

  .char-avatar-fallback {
    width: 36px;
    height: 36px;
    border-radius: 50%;
    background: #1e293b;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 18px;
    border: 1px solid rgba(255, 255, 255, 0.2);
  }

  .active-badge-dot {
    position: absolute;
    bottom: -1px;
    right: -1px;
    width: 10px;
    height: 10px;
    background: #10b981;
    border: 2px solid #0f172a;
    border-radius: 50%;
  }

  .char-item-meta {
    flex: 1;
    min-width: 0;
  }

  .char-item-name-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 4px;
  }

  .char-item-name {
    font-size: 13px;
    color: #f1f5f9;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .take-active-label {
    font-size: 9px;
    font-weight: 700;
    color: #10b981;
    background: rgba(16, 185, 129, 0.15);
    padding: 1px 4px;
    border-radius: 3px;
    border: 1px solid rgba(16, 185, 129, 0.3);
  }

  .char-badges-row {
    display: flex;
    gap: 6px;
    margin-top: 3px;
  }

  .badge-count {
    font-size: 11px;
    color: #94a3b8;
  }

  /* Right Main Panel */
  .char-main {
    flex: 1;
    display: flex;
    flex-direction: column;
    overflow-y: auto;
    padding: 16px 20px;
    gap: 14px;
  }

  .char-profile-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    padding: 14px 16px;
    background: rgba(30, 41, 59, 0.4);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 8px;
    gap: 16px;
  }

  .profile-left {
    display: flex;
    gap: 14px;
    align-items: center;
  }

  .profile-avatar img,
  .avatar-large-fallback {
    width: 52px;
    height: 52px;
    border-radius: 8px;
    object-fit: cover;
    border: 2px solid rgba(168, 85, 247, 0.4);
    background: #1e293b;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 26px;
  }

  .profile-name-row {
    display: flex;
    align-items: center;
    gap: 8px;
  }

  .profile-name-row h3 {
    margin: 0;
    font-size: 18px;
    color: #f8fafc;
  }

  .status-pill.active {
    font-size: 11px;
    font-weight: 600;
    color: #10b981;
    background: rgba(16, 185, 129, 0.15);
    padding: 2px 8px;
    border-radius: 12px;
    border: 1px solid rgba(16, 185, 129, 0.3);
  }

  .profile-desc {
    margin: 4px 0 0;
    font-size: 12px;
    color: #94a3b8;
  }

  .prompt-prefix-tag {
    margin-top: 6px;
    font-size: 11px;
    color: #cbd5e1;
    display: flex;
    align-items: center;
    gap: 6px;
  }

  .prefix-label {
    color: #a855f7;
    font-weight: 600;
  }

  .prompt-prefix-tag code {
    background: rgba(0, 0, 0, 0.4);
    padding: 2px 6px;
    border-radius: 4px;
    border: 1px solid rgba(255, 255, 255, 0.1);
  }

  /* Filter Bar */
  .asset-filter-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
  }

  .tabs-group {
    display: flex;
    background: rgba(15, 23, 42, 0.8);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 6px;
    padding: 3px;
    gap: 2px;
  }

  .filter-tab {
    background: transparent;
    border: none;
    color: #94a3b8;
    padding: 5px 12px;
    border-radius: 4px;
    font-size: 12px;
    cursor: pointer;
    transition: all 0.15s ease;
  }

  .filter-tab:hover {
    color: #f8fafc;
  }

  .filter-tab.active {
    background: #a855f7;
    color: #fff;
    font-weight: 600;
  }

  .filter-right {
    display: flex;
    gap: 8px;
    align-items: center;
  }

  .asset-search-input {
    width: 220px;
    background: #090d16;
    border: 1px solid rgba(255, 255, 255, 0.15);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12px;
    color: #f8fafc;
  }

  /* Tag Cloud */
  .tag-cloud {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
    padding: 8px 12px;
    background: rgba(15, 23, 42, 0.6);
    border: 1px dashed rgba(255, 255, 255, 0.1);
    border-radius: 6px;
  }

  .tag-cloud-label {
    font-size: 11px;
    color: #94a3b8;
    margin-right: 4px;
  }

  .tag-pill {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.15);
    color: #cbd5e1;
    font-size: 11px;
    padding: 3px 8px;
    border-radius: 12px;
    cursor: pointer;
    transition: all 0.15s ease;
  }

  .tag-pill:hover {
    background: rgba(168, 85, 247, 0.2);
    border-color: #a855f7;
  }

  .tag-pill.active {
    background: #a855f7;
    border-color: #a855f7;
    color: #fff;
    font-weight: 600;
  }

  /* Add Asset Box */
  .add-asset-box {
    padding: 14px;
    background: rgba(30, 41, 59, 0.5);
    border: 1px solid rgba(168, 85, 247, 0.3);
    border-radius: 8px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }

  .add-asset-box h4 {
    margin: 0;
    font-size: 13px;
    color: #e2e8f0;
  }

  .form-row {
    display: flex;
    gap: 12px;
  }

  .form-field {
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }

  .form-field label {
    font-size: 11px;
    color: #94a3b8;
    font-weight: 600;
  }

  .flex-2 {
    flex: 2;
  }

  .file-url-group {
    display: flex;
    gap: 6px;
  }

  .form-footer-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-top: 4px;
  }

  .checkbox-label {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    color: #cbd5e1;
    cursor: pointer;
  }

  /* Assets Gallery Grid */
  .assets-gallery {
    flex: 1;
  }

  .assets-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(240px, 1fr));
    gap: 14px;
  }

  .asset-card-item {
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 8px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    transition: transform 0.15s ease, border-color 0.15s ease;
  }

  .asset-card-item:hover {
    border-color: rgba(168, 85, 247, 0.4);
    transform: translateY(-2px);
  }

  .asset-card-item.attached {
    border-color: #10b981;
    box-shadow: 0 0 10px rgba(16, 185, 129, 0.2);
  }

  .asset-media-preview {
    position: relative;
    height: 140px;
    background: #090d16;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
  }

  .asset-img {
    width: 100%;
    height: 100%;
    object-fit: cover;
  }

  .audio-preview-box {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 8px;
    width: 100%;
    padding: 10px;
  }

  .audio-big-icon {
    font-size: 32px;
  }

  .compact-audio-player {
    width: 90%;
    height: 32px;
  }

  .default-badge {
    position: absolute;
    top: 8px;
    left: 8px;
    background: #eab308;
    color: #000;
    font-size: 10px;
    font-weight: 700;
    padding: 2px 6px;
    border-radius: 4px;
  }

  .asset-card-details {
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    flex: 1;
  }

  .asset-title-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
  }

  .asset-card-title {
    font-size: 13px;
    color: #f1f5f9;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .delete-asset-btn {
    background: transparent;
    border: none;
    color: #64748b;
    font-size: 16px;
    cursor: pointer;
    line-height: 1;
    padding: 0 4px;
  }

  .delete-asset-btn:hover {
    color: #ef4444;
  }

  .asset-transcript {
    margin: 0;
    font-size: 11px;
    color: #94a3b8;
    font-style: italic;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .asset-tags-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
  }

  .asset-tag-chip {
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.1);
    color: #a855f7;
    font-size: 10px;
    padding: 2px 6px;
    border-radius: 4px;
    cursor: pointer;
  }

  .asset-tag-chip:hover,
  .asset-tag-chip.active {
    background: #a855f7;
    color: #fff;
  }

  .asset-action-row {
    margin-top: auto;
    padding-top: 6px;
  }

  .attach-btn,
  .attached-btn {
    width: 100%;
    justify-content: center;
  }

  .attached-btn {
    background: rgba(16, 185, 129, 0.15);
    border-color: #10b981;
    color: #10b981;
  }

  .empty-assets,
  .no-character-selected {
    padding: 40px;
    text-align: center;
    color: #64748b;
  }

  /* Modal Footer */
  .char-modal-footer {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 12px 20px;
    border-top: 1px solid rgba(255, 255, 255, 0.08);
    background: #0f172a;
  }

  .active-summary {
    font-size: 12px;
    color: #e2e8f0;
  }

  .active-summary.muted {
    color: #64748b;
  }

  .mini {
    padding: 4px 8px;
    font-size: 11px;
  }

  .full-width {
    width: 100%;
  }
</style>
