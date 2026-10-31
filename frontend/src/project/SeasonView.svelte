<script lang="ts">
  import Icon from "$lib/components/Icon.svelte";
  import Tabs from "./Tabs.svelte";
  import ModelPicker from "./ModelPicker.svelte";
  import { state, createEpisode, createSeason, setState, prototype, triggerRenderEpisode, openSequencePlayer } from "./state.svelte.ts";
  import { showProjectToast } from "./toasts.svelte.ts";
</script>

<div class="page-head">
  <div>
    <h1>{state.seasons[0]?.name || "Season 1"}</h1>
    <p>Organize episodes to build your story, one chapter at a time.</p>
  </div>
  <div style="display:flex; gap:8px;">
    {#if state.episodes.length > 0}
      <button class="button secondary small" onclick={openSequencePlayer} title="Live playback of all scenes">
        <Icon name="clapper" size={14} /> Preview Sequence
      </button>
      <button class="button primary small" onclick={triggerRenderEpisode} disabled={state.renderingEpisode} title="Stitch all scene takes into final episode video">
        {#if state.renderingEpisode}
          ⏳ Rendering Episode...
        {:else}
          🎬 Final Render Episode
        {/if}
      </button>
    {/if}
    <button class="button secondary small" onclick={createSeason}>
      <Icon name="plus" size={15} /> Create Season
    </button>
  </div>
</div>
<Tabs active="seasons" />

<div class="season-list">
  {#if state.seasons.length > 0}
    {#each state.seasons as s (s.id)}
      <div class="season-row">
        <div class="season-art"></div>
        <div>
          <h3>{s.name || `Season ${s.number}`}</h3>
          <p>{state.episodes.length} {state.episodes.length === 1 ? "episode" : "episodes"} · {state.scenes.length} {state.scenes.length === 1 ? "scene" : "scenes"} · {state.takes.length} {state.takes.length === 1 ? "take" : "takes"}</p>
        </div>
        <button class="button secondary small" onclick={() => setState("pending")}>
          View Episodes
        </button>
      </div>
    {/each}
  {:else}
    <div class="season-row">
      <div class="season-art"></div>
      <div><h3>Season 1</h3><p>0 episodes · 0 scenes · 0 takes</p></div>
      <button class="icon-button" onclick={prototype}><Icon name="down" size={14} /></button>
    </div>
  {/if}
</div>

{#if state.episodes.length === 0}
  <section class="panel episode-empty">
    <div class="empty-icon" style="width:58px;height:58px"><Icon name="clapper" size={28} /></div>
    <h2>This season has no episodes yet</h2>
    <p>Episodes act like storyboards — each one organizes scenes, characters, and action into a focused chapter.</p>
    <div class="create-columns">
      <div class="create-card">
        <h3>Create Episode</h3>
        <p>Start with a blank episode and build it manually.</p>
        <button class="button primary" onclick={createEpisode}><Icon name="plus" size={15} /> Create Episode</button>
      </div>
      <div class="create-card">
        <h3>Create with AI <span class="pill">BETA</span></h3>
        <p>Let RTI draft an episode structure from your story or idea.</p>
        <ModelPicker id="episode" kind="story" label="Episode model" />
        <button class="button secondary" style="margin-top:10px" onclick={createEpisode}><Icon name="magic" size={15} /> Generate Episode</button>
      </div>
    </div>
    <div class="ingest-row">
      <div class="ingest-text">
        <h3>Have a script or outline?</h3>
        <p>Import your writing and let RTI split it into episodes and scenes.</p>
      </div>
      <div class="ingest-actions">
        <ModelPicker id="ingest" kind="story" label="Story model" />
        <button class="button secondary small" onclick={() => showProjectToast("Ready to ingest", "The selected file will be analyzed with the chosen model on a compatible runner.")}>Import Script or Text</button>
      </div>
    </div>
  </section>
{:else}
  <section class="panel" style="padding: 24px; margin-top: 16px;">
    <div class="section-head" style="display:flex; justify-content:space-between; align-items:center; margin-bottom: 16px;">
      <h2 style="font-size:16px; margin:0">Episodes in {state.seasons[0]?.name || "Season 1"} ({state.episodes.length})</h2>
      <button class="button primary small" onclick={createEpisode}><Icon name="plus" size={14} /> Add Episode</button>
    </div>
    <div class="season-list">
      {#each state.episodes as ep (ep.id)}
        <div class="season-row" style="cursor: pointer" role="button" tabindex="0" onclick={() => setState("pending")} onkeydown={(e) => { if (e.key === "Enter") setState("pending"); }}>
          <div class="season-art" style="background-image:url(/assets/scifi-city.png)"></div>
          <div>
            <h3>{ep.name || `Episode ${ep.number}`}</h3>
            <p>{state.scenes.length} {state.scenes.length === 1 ? "scene" : "scenes"} planned</p>
            {#if ep.render_status === 'completed' && ep.render_asset_id}
              <div style="margin-top: 6px; display: flex; align-items: center; gap: 8px;">
                <span style="font-size: 11px; color: #10b981; font-weight: 700;">✨ FINAL RENDER READY</span>
                <a
                  href={`/assets/${ep.render_asset_id}`}
                  download={ep.render_asset_id}
                  class="button primary small"
                  style="padding: 2px 8px; font-size: 11px; text-decoration: none;"
                  onclick={(e) => e.stopPropagation()}
                >
                  ⬇ Download Final Cut
                </a>
              </div>
            {/if}
          </div>
          <button class="button secondary small" onclick={(e) => { e.stopPropagation(); setState("pending"); }}>
            Open Scenes
          </button>
        </div>
      {/each}
    </div>
  </section>
{/if}
