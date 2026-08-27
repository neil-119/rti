<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
</script>

<footer class="page-footer">
  <div class="footer-left">
    <span>RTI Studio</span>
  </div>
  <div class="footer-right">
    <span>RTI is free and open source software. Check out our <a
      href="https://github.com/neil-119/rti"
      target="_blank"
      rel="noopener noreferrer"
      class="github-footer-link"
    ><Icon name="github" size={14} /> GitHub</a>.</span>
  </div>
</footer>

<style>
  .page-footer {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 16px 24px;
    margin-top: 40px;
    border-top: 1px solid rgba(255, 255, 255, 0.06);
    color: var(--text-muted, #8892b0);
    font-size: 13px;
    font-weight: 500;
    flex-wrap: wrap;
    gap: 12px;
  }
  .footer-left span,
  .footer-right span {
    color: var(--text-muted, #8892b0);
  }
  .github-footer-link {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    color: #a5b4fc;
    text-decoration: none;
    font-weight: 600;
    transition: color 0.15s ease;
  }
  .github-footer-link:hover {
    color: #ffffff;
    text-decoration: underline;
  }
</style>
