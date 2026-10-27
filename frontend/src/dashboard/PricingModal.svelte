<script lang="ts">
  import Icon from '$lib/components/Icon.svelte';
  import { supporterState } from '$lib/auth/session.svelte';
  import { fade, scale } from 'svelte/transition';

  interface Props {
    open: boolean;
    onClose: () => void;
  }
  let { open, onClose }: Props = $props();

  // Stub Patreon URL - can be updated once the live Patreon campaign is published
  const PATREON_URL = 'https://patreon.com/c/rti';
</script>

{#if open}
  <!-- svelte-ignore a11y_click_events_have_key_events -->
  <!-- svelte-ignore a11y_no_static_element_interactions -->
  <div class="modal-backdrop" transition:fade={{ duration: 150 }} onclick={onClose}>
    <div class="support-modal" transition:scale={{ duration: 150, start: 0.95 }} onclick={(e) => e.stopPropagation()}>
      <div class="support-header">
        <div>
          <h2>RTI is 100% Free & Open Source</h2>
          <p class="subtitle">No paywalls. No limits on runners. Zero subscriptions required.</p>
        </div>
        <button class="close-btn" type="button" onclick={onClose} aria-label="Close modal">
          <Icon name="close" size={24} />
        </button>
      </div>

      {#if supporterState.isSupporter}
        <div class="supporter-thankyou-banner">
          <Icon name="crown" size={24} />
          <div>
            <strong>Thank you for being an RTI Supporter!</strong>
            <p>Your Patreon contribution directly covers cloud signaling and server costs, keeping RTI free for the entire creative community.</p>
          </div>
        </div>
      {/if}
      
      <div class="support-grid">
        <!-- 100% Free for Everyone -->
        <div class="support-card free-tier">
          <div class="card-kicker">Free For Everyone</div>
          <h3>Free & Unrestricted</h3>
          <div class="price">$0<span>/forever</span></div>
          <p class="card-desc">
            RTI is built on the belief that creative AI tools should belong to creators, running locally on hardware you already own.
          </p>
          <ul class="features">
            <li><Icon name="check" size={16} /><span><strong>100% free software</strong> with zero paywalled features</span></li>
            <li><Icon name="check" size={16} /><span><strong>Self-hosted version does not cap limits</strong> — unlimited local generation</span></li>
            <li><Icon name="check" size={16} /><span><strong>Patreon-supported free cloud version</strong> is subject to reasonable usage limits</span></li>
            <li><Icon name="check" size={16} /><span><strong>No runner limits</strong> — connect as many machines as you want</span></li>
            <li><Icon name="check" size={16} /><span><strong>Direct WebRTC peer-to-peer</strong> with zero cloud tensor egress</span></li>
            <li><Icon name="check" size={16} /><span><strong>Permissive open-source</strong> license on GitHub</span></li>
          </ul>
        </div>

        <!-- Patreon Community Support -->
        <div class="support-card patreon-tier">
          <div class="card-kicker">Help Keep RTI Alive</div>
          <h3>(Optional) Support on Patreon</h3>
          <div class="price">Community<span>/donations</span></div>
          <p class="card-desc">
            RTI has zero corporate backing or cloud markups. However, running signaling servers and web infrastructure has real monthly costs.
          </p>
          <ul class="features patreon-features">
            <li><Icon name="check" size={16} /><span>💬 <strong>Members-Only Discord</strong> — Chat directly with developers and power users</span></li>
            <li><Icon name="check" size={16} /><span>🗳️ <strong>Feature & Model Voting</strong> — Have your say on which open-source models we integrate</span></li>
            <li><Icon name="check" size={16} /><span>⭐ <strong>Supporter Badge</strong> — Proudly showcased throughout the studio interface</span></li>
            <li><Icon name="check" size={16} /><span>🚀 <strong>Early Development Insights</strong> — Behind-the-scenes dev logs and sneak peeks</span></li>
          </ul>

          <div class="patreon-actions">
            <a class="patreon-btn" href={PATREON_URL} target="_blank" rel="noopener noreferrer">
              <Icon name="heart" size={18} />
              <span>(Optional) Support RTI on Patreon</span>
            </a>

            <button
              type="button"
              class="patreon-toggle-btn"
              onclick={() => supporterState.toggle()}
            >
              {supporterState.isSupporter ? '✓ Supporter Badge Active (Click to toggle)' : 'Already a patron? Activate Supporter Badge'}
            </button>
          </div>
        </div>
      </div>

      <div class="self-hosted-box">
        <div class="sh-content">
          <h4>Open Source & Community Driven</h4>
          <p>
            RTI Studio is free and open-source software. Check out our repository, contribute code, or run your own local stack.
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

  .support-modal {
    width: 100%;
    max-width: 920px;
    background: #0b0f1c;
    border: 1px solid rgba(146, 157, 193, 0.17);
    border-radius: 24px;
    box-shadow: 0 40px 120px rgba(0, 0, 0, 0.6);
    overflow: hidden;
    position: relative;
    display: flex;
    flex-direction: column;
    max-height: 90vh;
    overflow-y: auto;
  }

  .support-header {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    padding: 28px 32px 20px;
    border-bottom: 1px solid rgba(146, 157, 193, 0.1);
  }

  .support-header h2 {
    margin: 0 0 6px 0;
    font-size: 22px;
    font-weight: 700;
    color: #f7f8fc;
  }

  .subtitle {
    margin: 0;
    font-size: 14px;
    color: #929dc1;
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

  .supporter-thankyou-banner {
    display: flex;
    align-items: center;
    gap: 16px;
    margin: 20px 32px 0;
    padding: 16px 20px;
    background: linear-gradient(135deg, rgba(234, 179, 8, 0.15), rgba(249, 115, 22, 0.15));
    border: 1px solid rgba(234, 179, 8, 0.4);
    border-radius: 14px;
    color: #fef08a;
  }

  .supporter-thankyou-banner strong {
    display: block;
    font-size: 15px;
    margin-bottom: 4px;
  }

  .supporter-thankyou-banner p {
    margin: 0;
    font-size: 13px;
    color: rgba(254, 240, 138, 0.9);
    line-height: 1.4;
  }

  .support-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0;
  }

  .support-card {
    padding: 32px 32px;
    display: flex;
    flex-direction: column;
  }

  .support-card.free-tier {
    background: rgba(146, 157, 193, 0.02);
    border-right: 1px solid rgba(146, 157, 193, 0.1);
  }

  .support-card.patreon-tier {
    background: radial-gradient(100% 100% at 50% 0%, rgba(249, 115, 22, 0.08) 0%, rgba(143, 77, 255, 0.08) 100%), #0b0f1c;
    position: relative;
  }

  .card-kicker {
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-bottom: 8px;
  }

  .free-tier .card-kicker {
    color: #52e58d;
  }

  .patreon-tier .card-kicker {
    color: #f97316;
  }

  .support-card h3 {
    margin: 0 0 12px 0;
    font-size: 24px;
    font-weight: 700;
    color: #f7f8fc;
  }

  .price {
    font-size: 36px;
    font-weight: 700;
    color: #f7f8fc;
    margin-bottom: 16px;
    display: flex;
    align-items: baseline;
    gap: 4px;
  }

  .price span {
    font-size: 14px;
    color: #858ca5;
    font-weight: 500;
  }

  .card-desc {
    font-size: 13px;
    line-height: 1.5;
    color: #9aa4be;
    margin: 0 0 24px 0;
  }

  .features {
    list-style: none;
    padding: 0;
    margin: 0 0 24px 0;
    display: flex;
    flex-direction: column;
    gap: 14px;
    flex-grow: 1;
  }

  .features li {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    font-size: 14px;
    line-height: 1.45;
    color: #c1c6d8;
  }

  .features li :global(svg) {
    flex-shrink: 0;
    color: #52e58d;
    margin-top: 3px;
  }

  .patreon-features li :global(svg) {
    color: #f97316;
  }

  .patreon-actions {
    display: flex;
    flex-direction: column;
    gap: 10px;
    margin-top: auto;
  }

  .patreon-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    width: 100%;
    padding: 13px 20px;
    background: linear-gradient(135deg, #f97316, #e11d48);
    color: #fff;
    font-size: 15px;
    font-weight: 700;
    border: none;
    border-radius: 12px;
    text-decoration: none;
    transition: all 0.2s ease;
    cursor: pointer;
    box-shadow: 0 4px 16px rgba(249, 115, 22, 0.3);
  }

  .patreon-btn:hover {
    background: linear-gradient(135deg, #fb923c, #f43f5e);
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(249, 115, 22, 0.45);
  }

  .patreon-toggle-btn {
    background: transparent;
    border: 1px dashed rgba(249, 115, 22, 0.4);
    color: #fdba74;
    padding: 8px 12px;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }

  .patreon-toggle-btn:hover {
    background: rgba(249, 115, 22, 0.1);
    border-color: #f97316;
    color: #fff;
  }

  .self-hosted-box {
    margin: 0;
    padding: 20px 32px;
    background: rgba(6, 8, 17, 0.6);
    border-top: 1px solid rgba(146, 157, 193, 0.1);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
  }

  .sh-content h4 {
    margin: 0 0 4px 0;
    font-size: 15px;
    font-weight: 600;
    color: #c1c6d8;
  }

  .sh-content p {
    margin: 0;
    font-size: 13px;
    line-height: 1.4;
    color: #858ca5;
  }

  .github-link {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 9px 15px;
    background: rgba(146, 157, 193, 0.1);
    color: #f7f8fc;
    font-size: 13px;
    font-weight: 600;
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
    .support-grid {
      grid-template-columns: 1fr;
    }
    .support-card.free-tier {
      border-right: none;
      border-bottom: 1px solid rgba(146, 157, 193, 0.1);
    }
    .self-hosted-box {
      flex-direction: column;
      align-items: flex-start;
    }
  }
</style>
