<script lang="ts">
  import AppShell from '$lib/components/AppShell.svelte';
  import Footer from '$lib/components/Footer.svelte';
  interface Props {
    title: string;
    description: string;
  }

  let { title, description }: Props = $props();
</script>

<AppShell>
  <p class="eyebrow">RTI STUDIO</p>
  <h1>{title}</h1>
  <p>{description}</p>
  <Footer />
</AppShell>

<style>
  .eyebrow { color: #91a9ff; font-size: .75rem; letter-spacing: .16em; }
  h1 { margin: 8px 0 12px; font-size: clamp(2rem, 5vw, 3.5rem); }
  p { color: #bac5df; line-height: 1.6; }
</style>
