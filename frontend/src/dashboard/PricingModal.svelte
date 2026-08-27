<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import { fade, scale } from 'svelte/transition';

  interface Props {
    open: boolean;
    onClose: () => void;
  }
  let { open, onClose }: Props = $props();
</script>

{#if open}
  <!-- svelte-ignore a11y_click_events_have_key_events -->
  <!-- svelte-ignore a11y_no_static_element_interactions -->
  <div class="modal-backdrop" transition:fade={{ duration: 150 }} onclick={onClose}>
    <div class="pricing-modal" transition:scale={{ duration: 150, start: 0.95 }} onclick={(e) => e.stopPropagation()}>
      <div class="pricing-header">
        <h2>Upgrade Options</h2>
        <button class="close-btn" type="button" onclick={onClose}>
          <Icon name="close" size={24} />
        </button>
      </div>
      
      <div class="pricing-grid">
        <div class="pricing-card current">
          <div class="card-kicker">Current Plan</div>
          <h3>2-Runner Unlimited</h3>
          <div class="price">Free</div>
          <p class="solo-dev-note" style="background: transparent; border: none; padding: 0; margin-bottom: 24px;">
            Unlimited local AI generation for up to two runners and zero hosting cloud.
          </p>
          <ul class="features">
            <li><Icon name="check" size={16} /><span>Up to 2 active runners</span></li>
            <li><Icon name="check" size={16} /><span>Unlimited local generation</span></li>
            <li><Icon name="check" size={16} /><span>Zero cloud hosting required</span></li>
            <li><Icon name="check" size={16} /><span>BYOK (bring your own keys) for premium models</span></li>
          </ul>
        </div>

        <div class="pricing-card premium">
          <div class="card-kicker">Premium</div>
          <h3>Patreon Tier</h3>
          <div class="price">$5<span>/mo</span></div>
          <p class="solo-dev-note">
            I am a solo developer and hosting isn't free. Your Patreon subs go directly towards time and money spent building RTI.
          </p>
          <ul class="features">
            <li><Icon name="check" size={16} /><span>Up to 8 active runners</span></li>
            <li><Icon name="check" size={16} /><span>Early access to new features</span></li>
          </ul>
          <a class="patreon-btn" href="https://patreon.com" target="_blank" rel="noopener noreferrer">
            <Icon name="heart" size={18} /> <span style="margin-left: 8px">Support on Patreon</span>
          </a>
        </div>
      </div>

      <div class="self-hosted-box">
        <div class="sh-content">
          <h4>Self-Hosted (100% Free)</h4>
          <p>
            RTI can be self-hosted with no runner limit completely for free, released under the permissive Apache v2 license.
          </p>
        </div>
        <a class="github-link" href="https://github.com/neil-119/rti" target="_blank" rel="noopener noreferrer">
          <Icon name="github" size={18} /><span>View on GitHub</span>
        </a>
      </div>
    </div>
  </div>
{/if}

<style>
  .modal-backdrop {
    position: fixed;
    inset: 0;
    z-index: 9999;
    background: rgba(2, 4, 10, 0.85);
    backdrop-filter: blur(12px);
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 24px;
  }

  .pricing-modal {
    width: 100%;
    max-width: 900px;
    background: #0b0f1c;
    border: 1px solid rgba(146, 157, 193, 0.17);
    border-radius: 24px;
    box-shadow: 0 40px 120px rgba(0, 0, 0, 0.6);
    overflow: hidden;
    position: relative;
    display: flex;
    flex-direction: column;
  }

  .pricing-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 24px 32px;
    border-bottom: 1px solid rgba(146, 157, 193, 0.1);
  }

  .pricing-header h2 {
    margin: 0;
    font-size: 20px;
    font-weight: 600;
    color: #f7f8fc;
  }

  .close-btn {
    background: none;
    border: none;
    color: #858ca5;
    cursor: pointer;
    padding: 8px;
    border-radius: 8px;
    transition: all 0.2s ease;
    display: flex;
    align-items: center;
    justify-content: center;
  }

  .close-btn:hover {
    color: #f7f8fc;
    background: rgba(146, 157, 193, 0.1);
  }

  .pricing-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0;
  }

  .pricing-card {
    padding: 40px 32px;
    display: flex;
    flex-direction: column;
  }

  .pricing-card.current {
    background: rgba(146, 157, 193, 0.02);
    border-right: 1px solid rgba(146, 157, 193, 0.1);
  }

  .pricing-card.premium {
    background: radial-gradient(100% 100% at 50% 0%, rgba(143, 77, 255, 0.08) 0%, transparent 100%), #0b0f1c;
    position: relative;
  }

  .card-kicker {
    font-size: 13px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 12px;
  }

  .current .card-kicker {
    color: #858ca5;
  }

  .premium .card-kicker {
    color: #a978ff;
  }

  .pricing-card h3 {
    margin: 0 0 16px 0;
    font-size: 28px;
    font-weight: 700;
    color: #f7f8fc;
  }

  .price {
    font-size: 42px;
    font-weight: 700;
    color: #f7f8fc;
    margin-bottom: 24px;
    display: flex;
    align-items: baseline;
    gap: 4px;
  }

  .solo-dev-note {
    font-size: 14px;
    line-height: 1.5;
    color: #c1c6d8;
    background: rgba(143, 77, 255, 0.1);
    border: 1px solid rgba(143, 77, 255, 0.2);
    padding: 16px;
    border-radius: 12px;
    margin-bottom: 24px;
  }

  .features {
    list-style: none;
    padding: 0;
    margin: 0 0 32px 0;
    display: flex;
    flex-direction: column;
    gap: 16px;
    flex-grow: 1;
  }

  .features li {
    display: flex;
    align-items: flex-start;
    gap: 12px;
    font-size: 15px;
    line-height: 1.5;
    color: #c1c6d8;
  }

  .current .features li {
    color: #858ca5;
  }

  .features li :global(svg) {
    flex-shrink: 0;
    color: #52e58d;
    margin-top: 3px;
  }

  .current .features li :global(svg) {
    color: #858ca5;
  }

  .patreon-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 100%;
    padding: 14px 24px;
    background: #8f4dff;
    color: #fff;
    font-size: 16px;
    font-weight: 600;
    border: none;
    border-radius: 12px;
    text-decoration: none;
    transition: all 0.2s ease;
    cursor: pointer;
  }

  .patreon-btn:hover {
    background: #a978ff;
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(143, 77, 255, 0.3);
  }

  .self-hosted-box {
    margin: 0;
    padding: 24px 32px;
    background: rgba(6, 8, 17, 0.5);
    border-top: 1px solid rgba(146, 157, 193, 0.1);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 24px;
  }

  .sh-content h4 {
    margin: 0 0 8px 0;
    font-size: 16px;
    font-weight: 600;
    color: #c1c6d8;
  }

  .sh-content p {
    margin: 0;
    font-size: 14px;
    line-height: 1.5;
    color: #858ca5;
  }

  .github-link {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 10px 16px;
    background: rgba(146, 157, 193, 0.1);
    color: #f7f8fc;
    font-size: 14px;
    font-weight: 500;
    border-radius: 8px;
    text-decoration: none;
    transition: all 0.2s ease;
    flex-shrink: 0;
    white-space: nowrap;
  }

  .github-link:hover {
    background: rgba(146, 157, 193, 0.2);
  }

  @media (max-width: 768px) {
    .pricing-grid {
      grid-template-columns: 1fr;
    }
    .pricing-card.current {
      border-right: none;
      border-bottom: 1px solid rgba(146, 157, 193, 0.1);
    }
    .self-hosted-box {
      flex-direction: column;
      align-items: flex-start;
    }
  }
</style>
