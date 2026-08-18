<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import ContextPanel from './ContextPanel.svelte';
  import StageActions from './StageActions.svelte';
  import { suggestions } from './data.js';
  import { state as wizard, handleFile, showToast } from './state.svelte.ts';

  let fileInput = $state<HTMLInputElement | null>(null);
  let isDragging = $state(false);

  const generated = $derived.by(() => {
    const seed = `${wizard.projectName}|${wizard.description}`;
    let hash = 0;
    const input = seed || 'RTI Project';
    for (let i = 0; i < input.length; i += 1) {
      hash = (hash << 5) - hash + input.charCodeAt(i);
      hash |= 0;
    }
    return suggestions[Math.abs(hash) % suggestions.length];
  });

  const hasPreview = $derived(Boolean(wizard.uploadedDataUrl));

  function openFilePicker(): void {
    fileInput?.click();
  }

  function onDrop(e: DragEvent): void {
    isDragging = false;
    handleFile(e.dataTransfer?.files?.[0]);
  }

  const contextItems = [
    { icon: 'image', strong: 'Use your own image', p: 'Upload an existing key visual or choose a suggested frame.' },
    { icon: 'sparkles', strong: 'Automatic fallback', p: 'If no image is supplied, RTI generates one from the project details.' },
  ];
</script>

<div class="stage-grid">
  <section class="panel stage-panel" aria-labelledby="stage-title">
    <div class="stage-heading">
      <h2 id="stage-title">Add a thumbnail <span class="character-count">(optional)</span></h2>
      <p>Choose an image that represents the project, or let RTI generate one automatically from your project details.</p>
    </div>
    <div class="thumbnail-tabs" role="tablist" aria-label="Thumbnail source">
      <button
        class="tab-button {wizard.thumbnailMode === 'upload' ? 'is-active' : ''}"
        type="button"
        role="tab"
        aria-selected={wizard.thumbnailMode === 'upload'}
        onclick={() => (wizard.thumbnailMode = 'upload')}
      >
        <Icon name="upload" size={16} />Upload or choose
      </button>
      <button
        class="tab-button {wizard.thumbnailMode === 'auto' ? 'is-active' : ''}"
        type="button"
        role="tab"
        aria-selected={wizard.thumbnailMode === 'auto'}
        onclick={() => (wizard.thumbnailMode = 'auto')}
      >
        <Icon name="sparkles" size={16} />Generate automatically
      </button>
    </div>
    <div class="thumbnail-pane">
      {#if wizard.thumbnailMode === 'upload'}
        <div class="upload-mode">
          <input
            class="sr-only"
            id="thumbnail-file"
            type="file"
            accept="image/png,image/jpeg,image/webp"
            bind:this={fileInput}
            onchange={(e) => handleFile((e.currentTarget as HTMLInputElement).files?.[0])}
          />
          <div
            class="drop-zone {hasPreview ? 'has-preview' : ''} {isDragging ? 'is-dragging' : ''}"
            id="drop-zone"
            role="button"
            tabindex="0"
            aria-label="Upload a project thumbnail"
            onclick={(e) => {
              if ((e.target as HTMLElement).closest("[data-remove-upload]")) return;
              openFilePicker();
            }}
            onkeydown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                openFilePicker();
              }
            }}
            ondragenter={(e) => {
              e.preventDefault();
              isDragging = true;
            }}
            ondragover={(e) => {
              e.preventDefault();
              isDragging = true;
            }}
            ondragleave={(e) => {
              e.preventDefault();
              isDragging = false;
            }}
            ondrop={onDrop}
          >
            {#if hasPreview}
              <div class="upload-preview" style="background-image:url('{wizard.uploadedDataUrl}')"></div>
              <div class="upload-preview-actions">
                <span>{wizard.uploadedName || 'Uploaded thumbnail'}</span>
                <button
                  class="button button-secondary"
                  type="button"
                  data-remove-upload
                  onclick={(e) => {
                    e.stopPropagation();
                    wizard.uploadedDataUrl = null;
                    wizard.uploadedName = '';
                  }}
                >
                  <Icon name="trash" size={15} />Remove
                </button>
              </div>
            {:else}
              <div class="drop-zone-copy">
                <span class="upload-icon"><Icon name="upload" size={22} /></span>
                <strong>Drag and drop an image here, or click to browse</strong>
                <p>16:9 recommended · JPG, PNG, or WebP · up to 5 MB</p>
              </div>
            {/if}
          </div>
          <div class="suggestions-wrap">
            <div class="suggestions-heading"><strong>Cinematic suggestions</strong><span>Select one, or continue without choosing</span></div>
            <div class="suggestion-grid">
              {#each suggestions as suggestion, index}
                <button
                  class="suggestion-card {wizard.selectedSuggestion === index && !wizard.uploadedDataUrl ? 'is-selected' : ''}"
                  type="button"
                  aria-label="Use {suggestion.title} as the project thumbnail"
                  onclick={() => {
                    wizard.thumbnailMode = 'upload';
                    wizard.selectedSuggestion = index;
                    wizard.uploadedDataUrl = null;
                    wizard.uploadedName = '';
                  }}
                >
                  <img src={suggestion.src} alt={suggestion.title} style="object-position:{suggestion.position}" />
                  <span class="suggestion-check"><Icon name="check" size={13} /></span>
                </button>
              {/each}
            </div>
          </div>
        </div>
      {:else}
        <div class="auto-card">
          <div class="auto-preview" style="background-image:url('{generated.src}');background-position:{generated.position}">
            <span class="auto-preview-label"><Icon name="sparkles" size={14} />Automatic preview</span>
          </div>
          <div class="auto-copy">
            <h3>RTI will create the project artwork</h3>
            <p>The system will use the project name and description to generate a thumbnail when the project is created. You can replace it at any time.</p>
            <button
              class="button button-secondary"
              type="button"
              onclick={() => {
                suggestions.push(suggestions.shift()!);
                showToast('Preview refreshed', 'RTI prepared another automatic thumbnail direction.');
              }}
            >
              <Icon name="sparkles" size={16} />Refresh preview
            </button>
            <div class="auto-note"><Icon name="info" size={15} /><span>This prototype uses a deterministic cinematic preview. A production build would request generation from the RTI recipe selected for the project.</span></div>
          </div>
        </div>
      {/if}
    </div>
    <StageActions step="thumbnail" />
  </section>
  <ContextPanel
    title="Thumbnail behavior"
    intro="A thumbnail is optional and never blocks project creation."
    items={contextItems}
  />
</div>
