<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import ModelPicker from './ModelPicker.svelte';
  import { localAssets } from './data.js';
  import { state, closeModal, toggleAsset, createFromAssets, createScene } from './state.svelte.ts';
</script>

{#if state.sceneModal === 'assets'}
  <div
    class="modal-backdrop"
    role="button"
    tabindex="-1"
    aria-label="Close dialog"
    onclick={(e) => e.target === e.currentTarget && closeModal()}
    onkeydown={(e) => {
      if (e.key === 'Escape' || e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        closeModal();
      }
    }}
  >
    <div class="modal" role="dialog" aria-modal="true" aria-labelledby="asset-modal-title">
      <div class="modal-head">
        <div><h2 id="asset-modal-title">Create Scene Metadata from Asset References</h2><div class="model-meta">These prototype references are not read from or sent to an RTI runner.</div></div>
        <button class="icon-button" onclick={closeModal}><Icon name="close" size={15} /></button>
      </div>
      <div class="modal-body">
        <div class="model-banner"><div><strong>Prototype reference selection</strong><p>Select references for the UI draft. Asset attachment and model execution are not implemented.</p></div><ModelPicker id="sceneCreate" kind="video" label="Prototype model" /></div>
        <div class="asset-grid" style="margin-top:12px">
          {#each localAssets as asset (asset.id)}
            <button class="asset-card {state.assetSelection.has(asset.id) ? 'selected' : ''}" onclick={() => toggleAsset(asset.id)}>
              <div class="asset-image" style="background-image:url('{asset.image}');background-position:{asset.pos}"></div>
              <div class="asset-copy"><strong>{asset.name}</strong><span class="asset-location">{asset.location}</span></div>
            </button>
          {/each}
        </div>
      </div>
      <div class="modal-footer"><span class="model-meta">{state.assetSelection.size} asset{state.assetSelection.size === 1 ? '' : 's'} selected</span><div><button class="button secondary small" onclick={closeModal}>Cancel</button> <button class="button primary small" onclick={createFromAssets}>Create Scene Metadata</button></div></div>
    </div>
  </div>
{:else if state.sceneModal === 'scratch'}
  <div
    class="modal-backdrop"
    role="button"
    tabindex="-1"
    aria-label="Close dialog"
    onclick={(e) => e.target === e.currentTarget && closeModal()}
    onkeydown={(e) => {
      if (e.key === 'Escape' || e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        closeModal();
      }
    }}
  >
    <div class="modal" role="dialog" aria-modal="true">
      <div class="modal-head"><h2>Create Scene</h2><button class="icon-button" onclick={closeModal}><Icon name="close" size={15} /></button></div>
      <div class="modal-body">
        <div class="field"><label for="scene-name">Scene name</label><input id="scene-name" value="New Scene" /></div>
        <div class="field"><label for="scene-prompt">Scene prompt or description</label><textarea id="scene-prompt" placeholder="Describe what happens in this scene…"></textarea></div>
        <ModelPicker id="sceneCreate" kind="video" label="Prototype model" />
        <div class="local-note" style="margin-top:12px">This saves scene metadata only. The model selection is a prototype; it does not suggest shots or generate takes.</div>
      </div>
      <div class="modal-footer"><span></span><div><button class="button secondary small" onclick={closeModal}>Cancel</button> <button class="button primary small" onclick={createScene}>Create Scene</button></div></div>
    </div>
  </div>
{/if}
