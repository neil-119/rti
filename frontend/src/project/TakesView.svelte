<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import Tabs from './Tabs.svelte';
  import ModelPicker from './ModelPicker.svelte';
  import TakeRow from './TakeRow.svelte';
  import { state, toggleContinuity, setTransition, promote, sceneFromScratch, sceneFromAssets, selectedModelName, prototype, createTake } from './state.svelte.ts';
  import { showProjectToast } from './toasts.svelte.ts';

  const transitions = ['Cut', 'Cross dissolve', 'Match cut', 'Fade to black', 'AI smooth bridge'];
  const currentScene = $derived(
    state.scenes.find((scene) => scene.id === state.selectedSceneId) ?? state.scenes[0],
  );
</script>

<div class="scene-top">
  <div><h1>{currentScene?.name || 'Scene'} <span class="pill">In Progress</span></h1><div class="breadcrumbs"><span>Season {state.seasons[0]?.number || 1}</span><Icon name="chevron" size={12} /><span>Episode {state.episodes[0]?.number || 1}</span><Icon name="chevron" size={12} /><strong>{currentScene?.name || 'New Scene'}</strong></div></div>
  <div class="scene-top-actions">
    <span class="switch-wrap">Continue from previous scene <button class="switch {state.continueFromPrevious ? 'on' : ''}" onclick={toggleContinuity} aria-label="Continue from previous scene" aria-pressed={state.continueFromPrevious}><span></span></button></span>
    <label class="switch-wrap">Transition <select class="transition-select" value={state.transition} onchange={(e) => setTransition((e.currentTarget as HTMLSelectElement).value)}>{#each transitions as t (t)}<option>{t}</option>{/each}</select></label>
    <button class="button secondary" onclick={sceneFromScratch}>New Scene</button>
  </div>
</div>
<Tabs active="scenes" />
<div class="model-banner">
  <div><strong>Active Model Architecture</strong><p>Video generation executes on connected runners using verified SafeTensors weights.</p></div>
  <ModelPicker id="takes" kind="video" label="Generation model" />
</div>
<div class="scene-layout" style="margin-top:12px">
  <section class="panel scene-form">
    <h2 style="font-size:14px;margin:0 0 12px">Scene Details</h2>
    <div class="field"><label for="scene-name">Scene Name</label><input id="scene-name" value={currentScene?.name || ''} /></div>
    <div class="field"><label for="scene-description">Description</label><textarea id="scene-description">{currentScene?.description || ''}</textarea></div>
    <div class="field"><label for="scene-mood">Mood</label><select id="scene-mood"><option>Somber, mysterious, vast</option><option>Tense and kinetic</option><option>Hopeful and intimate</option></select></div>
    <div class="field"><label for="scene-visual-notes">Storyboard / Visual Notes</label><textarea id="scene-visual-notes">Wide establishing shot of the observatory ruins. Followed by a medium two-shot as they enter. Cool blue dusk light, drifting dust, ancient scale.</textarea></div>
    <div class="field"><span class="scene-field-label">Scene creation model</span><ModelPicker id="sceneCreate" kind="video" label="Model" /></div>
    <div class="form-actions"><button class="button secondary small" onclick={prototype}>Cancel</button><button class="button primary small" onclick={() => showProjectToast('Scene saved', 'Scene details and continuity settings were saved.')}><Icon name="check" size={14} /> Save Scene</button></div>
  </section>
  <section class="panel takes-panel">
    <div class="takes-head"><h2>Takes for {currentScene?.name || 'Scene'} <span style="color:#747d96;font-size:10px">{state.takes.length} takes</span></h2><button class="button primary small" onclick={() => createTake()}><Icon name="magic" size={14} /> Generate Take</button></div>
    <div class="take-list">{#each state.takes as take (take.id)}<TakeRow {take} />{/each}</div>
    <div class="promotion-bar"><p>{state.promotedTake ? `Take ${state.promotedTake} is currently promoted for this scene.` : 'No take promoted yet.'}</p><div><button class="button primary small" onclick={promote}><Icon name="check" size={14} /> Promote Selected</button></div></div>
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
    <div class="transition-row"><label for="to-next-scene">To next scene</label><select id="to-next-scene" class="transition-select" value={state.transition} onchange={(e) => setTransition((e.currentTarget as HTMLSelectElement).value)}>{#each transitions as t (t)}<option>{t}</option>{/each}</select><ModelPicker id="transition" kind="transition" label="Transition model" /></div>
    <p style="color:#7f879f;font-size:9px;line-height:1.5;margin:10px 0 0">Continuity and transition controls are UI-only prototype settings and are not sent to a runner.</p>
  </section>
</div>
