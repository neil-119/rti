<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';

  interface Props {
    view: string;
  }
  let { view }: Props = $props();
</script>

<section class="panel compact-panel runner-panel" aria-labelledby="runner-heading">
  <div class="compact-heading">
    <div><span class="section-kicker">Local compute</span><h2 id="runner-heading">Runners</h2></div>
    {#if view !== 'new'}
      <a class="link-button" href="/runners">
        Manage <Icon name="arrow" size={14} />
      </a>
    {/if}
  </div>
  {#if view === 'new'}
    <div class="runner-empty">
      <div class="runner-empty-copy">
        <strong>No runners connected</strong>
        <p>Install RTI Runner on a computer to start creating locally.</p>
        <a class="button button-secondary button-small" href="/runners">
          <Icon name="download" size={17} /><span>Install Runner</span>
        </a>
      </div>
      <div class="runner-device-illustration" aria-hidden="true"><Icon name="monitor" size={48} /><span><Icon name="plus" size={19} /></span></div>
    </div>
  {:else}
    <div class="runner-summary">
      <div class="runner-count">
        <span class="online-orb"></span>
        <div><strong>2 runners online</strong><span>Both are ready for work</span></div>
      </div>
      <div class="runner-list">
        <div class="runner-row">
          <span class="runner-symbol"><Icon name="cpu" size={18} /></span>
          <div><strong>Studio Rig</strong><span>RTX 4090</span></div>
          <span class="runner-status">Ready</span>
        </div>
        <div class="runner-row">
          <span class="runner-symbol"><Icon name="cpu" size={18} /></span>
          <div><strong>Render Node</strong><span>RTX 3090</span></div>
          <span class="runner-status">Ready</span>
        </div>
      </div>
    </div>
  {/if}
</section>
