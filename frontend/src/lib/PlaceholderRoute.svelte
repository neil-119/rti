<script lang="ts">
  import Footer from '$lib/components/Footer.svelte';
  interface Props {
    title: string;
    description: string;
  }

  let { title, description }: Props = $props();
  const links = [
    ['Home', '/'],
    ['Projects', '/projects'],
    ['Assets', '/assets'],
    ['Runners', '/runners'],
    ['Settings', '/settings'],
    ['Help', '/help'],
  ];
</script>

<div class="route-shell">
  <aside>
    <a class="brand" href="/">RTI</a>
    <nav>
      {#each links as [label, href] (href)}
        <a {href} aria-current={title === label ? 'page' : undefined}>{label}</a>
      {/each}
    </nav>
  </aside>
  <main>
    <p class="eyebrow">RTI STUDIO</p>
    <h1>{title}</h1>
    <p>{description}</p>
    <Footer />
  </main>
</div>

<style>
  .route-shell { min-height: 100vh; display: grid; grid-template-columns: 220px 1fr; background: #0e1018; color: #f1f4ff; }
  aside { padding: 28px 20px; border-right: 1px solid #2b3045; background: #131722; }
  .brand { display: block; margin-bottom: 32px; color: #ffffff; font-size: 1.5rem; font-weight: 800; text-decoration: none; }
  nav { display: grid; gap: 5px; }
  nav a { padding: 10px 12px; border-radius: 8px; color: #b8c1dc; text-decoration: none; }
  nav a[aria-current='page'], nav a:hover { background: #252d45; color: #fff; }
  main { max-width: 900px; padding: 64px; }
  .eyebrow { color: #91a9ff; font-size: .75rem; letter-spacing: .16em; }
  h1 { margin: 8px 0 12px; font-size: clamp(2rem, 5vw, 3.5rem); }
  p { color: #bac5df; line-height: 1.6; }
  @media (max-width: 700px) { .route-shell { grid-template-columns: 1fr; } aside { border-right: 0; border-bottom: 1px solid #2b3045; } nav { grid-template-columns: repeat(3, 1fr); } main { padding: 36px 24px; } }
</style>
