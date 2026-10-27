<script lang="ts">
  
</script>

<svelte:head>
  <meta name="description" content="RTI turns the GPU you already own into a zero-configuration AI creative studio." />
  <title>RTI — Be your own studio</title>
</svelte:head>

<div class="site-shell">
  <header class="site-header" id="top">
    <a class="brand" href="#top" aria-label="RTI home">
      <span class="brand-mark">RTI</span>
      <span class="brand-tag">Real-time imagination</span>
    </a>
    <nav class="nav-links" aria-label="Primary navigation">
      <a href="#product">Product</a>
      <a href="#showcase">Showcase</a>
      <a href="#how">How it works</a>
      <a href="#pricing">Pricing</a>
    </nav>
    <a class="button button-small button-primary" href="/login">
      <span>Get Started</span>
      <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12h14m-5-5 5 5-5 5"/></svg>
    </a>
  </header>

  <main>
    <section class="hero" id="product">
      <img class="hero-art" src="/assets/hero-realms.png" alt="A creator standing between spectacular fantasy and science-fiction worlds" />
      <div class="hero-vignette"></div>
      <div class="hero-glow"></div>

      <div class="hero-copy">
        <div class="eyebrow"><span class="eyebrow-dot"></span> Local-first AI media creation</div>
        <h1>Be your<br/><span>own studio.</span></h1>
        <p class="hero-lede">Turn the GPU you already own into a creative engine for fantasy, sci-fi, action, and everything you can imagine.</p>
        <div class="hero-actions">
          <a class="button button-primary" href="/login">
            <span>Get Started</span>
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12h14m-5-5 5 5-5 5"/></svg>
          </a>
          <a class="button button-ghost" href="#showcase">
            <span>Explore showcase</span>
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12h14m-5-5 5 5-5 5"/></svg>
          </a>
        </div>
        <div class="hero-note">Free for compatible local generation. Premium cloud is always optional.</div>
      </div>

      <aside class="runner-card" aria-label="RTI Runner status preview">
        <div class="runner-card-top">
          <div>
            <span class="runner-label">Your studio</span>
            <strong>Studio PC</strong>
          </div>
          <span class="status-pill"><i></i> Ready</span>
        </div>
        <div class="runner-capabilities">
          <div class="capability-row"><span>Image generation</span><b>Ready</b></div>
          <div class="capability-row"><span>Image editing</span><b>Ready</b></div>
          <div class="capability-row"><span>Video generation</span><b class="warming">Optimizing</b></div>
        </div>
        <div class="runner-meter"><span style="width:74%"></span></div>
        <div class="runner-footer"><span>RTI selected the best local recipes for your hardware.</span></div>
      </aside>

      <div class="hero-proof">
        <div class="proof-item">
          <div class="proof-icon"><svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="4" width="18" height="13" rx="2"/><path d="M8 21h8M12 17v4"/></svg></div>
          <div><strong>Local-first</strong><span>Runs on your machine</span></div>
        </div>
        <div class="proof-item">
          <div class="proof-icon"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="m13 2-8 12h7l-1 8 8-12h-7z"/></svg></div>
          <div><strong>Zero setup</strong><span>Get creating in minutes</span></div>
        </div>
        <div class="proof-item">
          <div class="proof-icon"><svg viewBox="0 0 24 24" aria-hidden="true"><rect x="4" y="9" width="16" height="11" rx="2"/><path d="M8 9V6a4 4 0 0 1 8 0v3"/></svg></div>
          <div><strong>Own your outputs</strong><span>Your media stays yours</span></div>
        </div>
        <div class="proof-item">
          <div class="proof-icon"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="m12 3 1.5 5.5L19 10l-5.5 1.5L12 17l-1.5-5.5L5 10l5.5-1.5z"/><path d="m19 16 .7 2.3L22 19l-2.3.7L19 22l-.7-2.3L16 19l2.3-.7z"/></svg></div>
          <div><strong>Any genre</strong><span>Fantasy, sci-fi, action</span></div>
        </div>
      </div>
    </section>

    <section class="section showcase" id="showcase">
      <div class="section-heading centered">
        <div class="eyebrow">Showcase</div>
        <h2>Create blockbuster worlds.</h2>
        <p>From dragons to starships to cinematic action—build the scenes you used to only imagine.</p>
      </div>

      <div class="showcase-grid">
        <article class="showcase-card fantasy">
          <img src="/assets/fantasy-dragon.png" alt="Fantasy heroes facing a massive ember dragon" />
          <div class="showcase-gradient"></div>
          <div class="showcase-content">
            <div><span>Fantasy</span><h3>Fantasy worlds</h3></div>
            <div class="showcase-badge"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="m14 4 6 6M13 5l6 6M5 20l6-6M4 16l4 4M10 14 5-5"/></svg></div>
          </div>
        </article>
        <article class="showcase-card scifi">
          <img src="/assets/scifi-city.png" alt="A lone creator overlooking a neon science-fiction city and starships" />
          <div class="showcase-gradient"></div>
          <div class="showcase-content">
            <div><span>Sci-fi</span><h3>Sci-fi epics</h3></div>
            <div class="showcase-badge"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M4.5 16.5c-1.7-2.9 3.3-8.6 7.1-10.8 3.8-2.2 7.7-2.5 8.8-.5 1.1 2-1 5.3-4.8 7.5-3.8 2.2-8 3.2-9.4 1.4"/></svg></div>
          </div>
        </article>
        <article class="showcase-card adventure">
          <img src="/assets/adventure-beast.png" alt="Adventurers escaping a colossal beast in a jungle temple" />
          <div class="showcase-gradient"></div>
          <div class="showcase-content">
            <div><span>Action</span><h3>Adventure action</h3></div>
            <div class="showcase-badge"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 22c4 0 7-3 7-7 0-3-2-5-4-7 0 3-1 4-3 5 1-4-1-8-4-11 0 5-3 7-3 12 0 4 3 8 7 8z"/></svg></div>
          </div>
        </article>
      </div>

      <div class="section-action">
        <a class="button button-outline" href="#how">See how RTI works <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12h14m-5-5 5 5-5 5"/></svg></a>
      </div>
    </section>

    <section class="section process" id="how">
      <div class="section-heading split-heading">
        <div>
          <div class="eyebrow">How it works</div>
          <h2>From install to first frame—without the ML maze.</h2>
        </div>
        <p>RTI handles environments, weights, runtimes, and recipes behind the scenes. You stay focused on the shot.</p>
      </div>

      <div class="process-grid">
        <article class="process-card">
          <div class="step-number">01</div>
          <div class="process-icon"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3v11m0 0 4-4m-4 4-4-4M4 18v2h16v-2"/></svg></div>
          <h3>Install Runner</h3>
          <p>Download one trusted desktop service and pair it with the browser.</p>
        </article>
        <article class="process-card">
          <div class="step-number">02</div>
          <div class="process-icon"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h10M18 7h2M4 17h2M10 17h10M14 4v6M8 14v6"/></svg></div>
          <h3>Describe the vision</h3>
          <p>Choose a style, add references, and tell RTI what you want to create.</p>
        </article>
        <article class="process-card featured">
          <div class="step-number">03</div>
          <div class="process-icon"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="m12 3 1.4 5.6L19 10l-5.6 1.4L12 17l-1.4-5.6L5 10l5.6-1.4z"/><path d="m18 16 .8 2.2L21 19l-2.2.8L18 22l-.8-2.2L15 19l2.2-.8z"/></svg></div>
          <h3>Generate like a studio</h3>
          <p>RTI selects a verified recipe for your hardware, preserves every take, and gets to work.</p>
        </article>
      </div>
    </section>

    <section class="section studio-panel">
      <div class="studio-copy">
        <div class="eyebrow">Built for creators</div>
        <h2>Hollywood-grade imagination.<br/>Creator-owned workflow.</h2>
        <p>Iterate without watching credits disappear. Keep originals on your devices. Escalate to premium cloud only when it materially helps.</p>
        <a class="text-link" href="#how">See the local-first workflow <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12h14m-5-5 5 5-5 5"/></svg></a>
      </div>
      <div class="value-grid">
        <div class="value-card">
          <div class="value-icon"><svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="4" width="18" height="13" rx="2"/><path d="M8 21h8M12 17v4"/></svg></div>
          <h3>Run locally</h3>
          <p>Your GPU. Your data. No mandatory cloud upload.</p>
        </div>
        <div class="value-card">
          <div class="value-icon"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 20V10M10 20V4M16 20v-7M22 20v-3"/></svg></div>
          <h3>Scale when needed</h3>
          <p>Use premium cloud models only when the tradeoff makes sense.</p>
        </div>
        <div class="value-card">
          <div class="value-icon"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="m13 2-8 12h7l-1 8 8-12h-7z"/></svg></div>
          <h3>Create faster</h3>
          <p>Hardware-aware recipes and progressive capability downloads.</p>
        </div>
        <div class="value-card">
          <div class="value-icon"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3 4 6v6c0 5 3.5 8 8 9 4.5-1 8-4 8-9V6z"/><path d="m9 12 2 2 4-5"/></svg></div>
          <h3>Stay in control</h3>
          <p>Every output keeps its prompt, model, seed, and recipe provenance.</p>
        </div>
      </div>
    </section>

    <section class="section local-cloud" id="pricing">
      <div class="section-heading centered narrow">
        <div class="eyebrow">100% Free & Open Source</div>
        <h2>Creative AI belongs to creators. Zero paywalls, zero limits.</h2>
      </div>
      <div class="choice-card">
        <div class="choice-side local-side">
          <div class="choice-heading">
            <span class="choice-kicker">Free For Everyone</span>
            <strong>Included</strong>
          </div>
          <h3>Full Studio Features. No Paywalls.</h3>
          <ul>
            <li>Unlimited desktop runners connected</li>
            <li>Unlimited local AI generation (self-hosted version does not cap limits)</li>
            <li>Patreon-supported free cloud version subject to reasonable usage limits</li>
            <li>Direct peer-to-peer WebRTC streaming</li>
            <li>Zero subscriptions or locked features</li>
            <li>Permissive Apache v2 open-source license</li>
          </ul>
        </div>
        <div class="choice-divider"><span>or</span></div>
        <div class="choice-side cloud-side">
          <div class="choice-heading">
            <span class="choice-kicker">Community Funded</span>
            <strong>Patreon</strong>
          </div>
          <h3>Support Hosting & Join the Community</h3>
          <ul>
            <li>💬 Members-only Discord channel with devs</li>
            <li>🗳️ Vote on new features and ML models</li>
            <li>⭐ Cool Supporter badge in the app</li>
            <li>🚀 Behind-the-scenes dev logs & previews</li>
          </ul>
          <p style="margin-top: 20px; font-size: 13px; color: #858ca5; max-width: 320px; line-height: 1.45;">
            RTI is 100% free software, but signaling and hosting cost money. Your Patreon support keeps our infrastructure online and free for everyone.
          </p>
          <a class="button button-primary" style="margin-top: 16px; display: inline-flex; width: auto; background: linear-gradient(135deg, #f97316, #e11d48); border: none;" href="https://patreon.com/c/rti" target="_blank" rel="noopener noreferrer">
            Support on Patreon
          </a>
        </div>
      </div>
    </section>

    <section class="final-cta" id="download">
      <div class="cta-art"></div>
      <div class="cta-grid"></div>
      <div class="cta-copy">
        <div class="eyebrow">Your machine. Your media. Your studio.</div>
        <h2>Start building worlds.</h2>
        <p>Turn your PC into a zero-configuration AI creative studio.</p>
      </div>
      <div class="cta-action">
        <a class="button button-primary button-large" href="/login">Get started <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12h14m-5-5 5 5-5 5"/></svg></a>
        <span>Windows 10/11 · NVIDIA first · more platforms planned</span>
      </div>
    </section>
  </main>

  <footer class="site-footer">
    <div class="brand footer-brand"><span class="brand-mark">RTI</span><span>Your machine. Your studio. Your world.</span></div>
    <div class="footer-links">
      <a href="#product">Product</a>
      <a href="#showcase">Showcase</a>
      <a href="#how">How it works</a>
      <a href="#pricing">Pricing</a>
      <a href="https://github.com/neil-119/rti" target="_blank" rel="noopener noreferrer">GitHub</a>
    </div>
    <div class="footer-meta">© 2026 RTI · Free & Open Source</div>
  </footer>
</div>

<style>
:root {
  --bg: #050711;
  --bg-elev: #0a0e1c;
  --bg-soft: #0e1426;
  --panel: rgba(10, 14, 28, 0.88);
  --panel-strong: rgba(8, 11, 23, 0.96);
  --text: #f8fafc;
  --muted: #b7c0d3;
  --muted-2: #8791a8;
  --border: rgba(159, 173, 215, 0.22);
  --border-strong: rgba(176, 143, 255, 0.48);
  --violet: #9f4dff;
  --violet-2: #c175ff;
  --blue: #307cff;
  --cyan: #45d9ff;
  --orange: #ff7a2f;
  --green: #46e7a2;
  --shadow: 0 24px 80px rgba(0,0,0,.45);
  --radius-sm: 14px;
  --radius: 22px;
  --radius-lg: 32px;
  --content: 1240px;
}

* { box-sizing: border-box; }


a { color: inherit; text-decoration: none; }
svg { width: 1.2em; height: 1.2em; fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; }
.site-shell { overflow: hidden; }

.site-header {
  position: absolute;
  z-index: 20;
  top: 20px;
  left: 50%;
  transform: translateX(-50%);
  width: min(calc(100% - 48px), 1344px);
  min-height: 70px;
  display: grid;
  grid-template-columns: 1fr auto 1fr;
  align-items: center;
  gap: 24px;
  padding: 10px 12px 10px 22px;
  border: 1px solid rgba(205, 218, 255, .18);
  border-radius: 18px;
  background: rgba(4, 6, 14, .78);
  backdrop-filter: blur(18px) saturate(130%);
  box-shadow: 0 14px 46px rgba(0,0,0,.34);
}
.brand { display: inline-flex; align-items: center; gap: 14px; }
.brand-mark {
  font-size: 30px;
  line-height: 1;
  font-weight: 900;
  font-style: italic;
  letter-spacing: .08em;
  background: linear-gradient(110deg, #d598ff 0%, #9f4dff 35%, #4f8cff 68%, #ff7a78 100%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
  filter: drop-shadow(0 0 18px rgba(148, 76, 255, .35));
}
.brand-tag { color: var(--muted-2); font-size: 12px; letter-spacing: .05em; text-transform: uppercase; }
.nav-links { display: flex; align-items: center; gap: 34px; color: #dce3f4; font-size: 14px; }
.nav-links a { transition: color .2s ease, transform .2s ease; }
.nav-links a:hover { color: #fff; transform: translateY(-1px); }
.site-header > .button { justify-self: end; }

.button {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 12px;
  min-height: 52px;
  padding: 0 24px;
  border-radius: 12px;
  font-weight: 750;
  font-size: 15px;
  letter-spacing: -.01em;
  border: 1px solid transparent;
  transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease;
}
.button:hover { transform: translateY(-2px); }
.button-primary {
  color: white;
  background: linear-gradient(115deg, #a32dff 0%, #7647ef 45%, #1e7df8 100%);
  border-color: rgba(255,255,255,.23);
  box-shadow: 0 14px 36px rgba(76, 83, 255, .34), inset 0 1px 0 rgba(255,255,255,.24);
}
.button-primary:hover { box-shadow: 0 18px 46px rgba(86, 83, 255, .48), inset 0 1px 0 rgba(255,255,255,.3); }
.button-ghost {
  color: #f8fafc;
  background: rgba(9, 12, 25, .68);
  border-color: rgba(230, 235, 255, .24);
  backdrop-filter: blur(12px);
}
.button-ghost:hover, .button-outline:hover { border-color: rgba(184, 119, 255, .65); box-shadow: 0 12px 32px rgba(83, 47, 180, .18); }
.button-outline { color: #eef2ff; background: rgba(12, 17, 33, .75); border-color: rgba(152, 164, 205, .35); }
.button-small { min-height: 46px; padding: 0 18px; font-size: 13px; border-radius: 11px; }
.button-large { min-width: 300px; min-height: 64px; font-size: 17px; border-radius: 14px; }

.hero {
  position: relative;
  min-height: 920px;
  display: flex;
  align-items: center;
  padding: 150px max(48px, calc((100vw - var(--content)) / 2)) 170px;
  isolation: isolate;
  border-bottom: 1px solid rgba(166, 182, 226, .13);
}
.hero-art { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; object-position: 50% 50%; z-index: -4; filter: saturate(1.06) contrast(1.05); }
.hero-vignette {
  position: absolute; inset: 0; z-index: -3;
  background:
    linear-gradient(90deg, rgba(2,4,11,.96) 0%, rgba(3,5,12,.88) 20%, rgba(3,5,12,.42) 45%, rgba(3,5,12,.16) 67%, rgba(3,5,12,.42) 100%),
    linear-gradient(180deg, rgba(2,4,11,.40) 0%, transparent 25%, transparent 62%, rgba(4,6,15,.98) 100%);
}
.hero-glow {
  position: absolute; inset: 0; z-index: -2; pointer-events: none;
  background: radial-gradient(circle at 45% 58%, rgba(255, 116, 46, .13), transparent 28%), radial-gradient(circle at 72% 42%, rgba(74, 81, 255, .15), transparent 30%);
}
.hero-copy { width: min(610px, 48vw); position: relative; z-index: 2; margin-top: 12px; }
.eyebrow { display: inline-flex; align-items: center; gap: 10px; color: #c78fff; text-transform: uppercase; letter-spacing: .16em; font-size: 12px; font-weight: 800; }
.eyebrow-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--green); box-shadow: 0 0 18px rgba(70, 231, 162, .8); }
.hero h1 { margin: 22px 0 22px; font-size: clamp(74px, 7.3vw, 118px); line-height: .85; letter-spacing: -.065em; font-weight: 850; text-shadow: 0 6px 32px rgba(0,0,0,.42); }
.hero h1 span { background: linear-gradient(110deg, #fff 8%, #e5d4ff 42%, #9fc6ff 88%); -webkit-background-clip: text; background-clip: text; color: transparent; }
.hero-lede { max-width: 580px; margin: 0; color: #e7ebf5; font-size: clamp(19px, 1.65vw, 24px); line-height: 1.45; text-shadow: 0 3px 18px rgba(0,0,0,.55); }
.hero-actions { display: flex; flex-wrap: wrap; gap: 14px; margin-top: 34px; }
.hero-note { margin-top: 18px; color: #bac3d8; font-size: 13px; }

.runner-card {
  position: absolute;
  right: max(48px, calc((100vw - var(--content)) / 2));
  bottom: 182px;
  z-index: 3;
  width: 350px;
  padding: 20px;
  border-radius: 20px;
  border: 1px solid rgba(193, 205, 244, .24);
  background: linear-gradient(180deg, rgba(7,10,21,.83), rgba(7,9,20,.94));
  backdrop-filter: blur(18px) saturate(140%);
  box-shadow: 0 28px 84px rgba(0,0,0,.42), 0 0 54px rgba(70, 88, 255, .12);
}
.runner-card-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; }
.runner-card-top > div { display: grid; gap: 2px; }
.runner-label { color: #8e9ab6; font-size: 11px; text-transform: uppercase; letter-spacing: .12em; }
.runner-card-top strong { font-size: 20px; letter-spacing: -.02em; }
.status-pill { display: inline-flex; align-items: center; gap: 8px; padding: 7px 10px; border-radius: 999px; background: rgba(55, 219, 147, .12); border: 1px solid rgba(73, 231, 163, .25); color: #93f8cb; font-size: 12px; font-weight: 700; }
.status-pill i { width: 7px; height: 7px; border-radius: 50%; background: var(--green); box-shadow: 0 0 13px rgba(70, 231, 162, .95); }
.runner-capabilities { display: grid; gap: 12px; margin-top: 24px; }
.capability-row { display: flex; justify-content: space-between; gap: 16px; color: #b8c1d4; font-size: 13px; }
.capability-row b { color: #f5f7ff; font-weight: 700; }
.capability-row b.warming { color: #f4ba76; }
.runner-meter { height: 6px; margin-top: 18px; overflow: hidden; border-radius: 999px; background: rgba(255,255,255,.09); }
.runner-meter span { display: block; height: 100%; border-radius: inherit; background: linear-gradient(90deg, var(--violet), var(--blue), var(--cyan)); box-shadow: 0 0 20px rgba(76, 140, 255, .55); }
.runner-footer { margin-top: 14px; padding-top: 14px; border-top: 1px solid rgba(255,255,255,.08); color: #8f9ab1; font-size: 11px; line-height: 1.5; }

.hero-proof {
  position: absolute;
  z-index: 4;
  left: 50%;
  bottom: 38px;
  transform: translateX(-50%);
  width: min(calc(100% - 80px), var(--content));
  min-height: 108px;
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  align-items: center;
  padding: 18px 22px;
  border: 1px solid rgba(180, 193, 231, .22);
  border-radius: 22px;
  background: rgba(6, 9, 18, .86);
  backdrop-filter: blur(18px) saturate(130%);
  box-shadow: 0 24px 60px rgba(0,0,0,.34);
}
.proof-item { display: flex; align-items: center; gap: 14px; min-width: 0; padding: 0 22px; border-right: 1px solid rgba(255,255,255,.09); }
.proof-item:last-child { border-right: 0; }
.proof-icon { flex: 0 0 40px; width: 40px; height: 40px; display: grid; place-items: center; border-radius: 12px; color: #bd85ff; background: linear-gradient(180deg, rgba(165, 75, 255, .16), rgba(53, 86, 255, .08)); border: 1px solid rgba(183, 129, 255, .22); }
.proof-item > div:last-child { display: grid; gap: 2px; min-width: 0; }
.proof-item strong { color: #f5f7ff; font-size: 14px; }
.proof-item span { color: #98a3b9; font-size: 12px; white-space: nowrap; }

.section { padding: 120px max(48px, calc((100vw - var(--content)) / 2)); }
.section-heading { margin-bottom: 46px; }
.section-heading.centered { text-align: center; max-width: 860px; margin-left: auto; margin-right: auto; }
.section-heading.narrow { max-width: 980px; }
.section-heading h2, .studio-copy h2, .final-cta h2 { margin: 12px 0 16px; font-size: clamp(44px, 4.2vw, 66px); line-height: 1.03; letter-spacing: -.047em; }
.section-heading p, .studio-copy > p { margin: 0; color: var(--muted); font-size: 18px; line-height: 1.6; }

.showcase { position: relative; background: linear-gradient(180deg, #050711 0%, #080b16 48%, #050711 100%); }
.showcase::before { content: ""; position: absolute; inset: 10% 0 auto 0; height: 520px; background: radial-gradient(ellipse at center, rgba(82, 64, 223, .14), transparent 62%); pointer-events: none; }
.showcase-grid { position: relative; display: grid; grid-template-columns: repeat(3, 1fr); gap: 22px; }
.showcase-card { position: relative; aspect-ratio: .83; overflow: hidden; border-radius: 24px; border: 1px solid rgba(154, 167, 207, .25); background: var(--bg-soft); box-shadow: 0 22px 70px rgba(0,0,0,.34); isolation: isolate; }
.showcase-card::after { content: ""; position: absolute; inset: 0; border-radius: inherit; box-shadow: inset 0 0 0 1px rgba(255,255,255,.03); pointer-events: none; }
.showcase-card img { width: 100%; height: 100%; object-fit: cover; object-position: center; transition: transform .65s ease; }
.showcase-card:hover img { transform: scale(1.035); }
.showcase-card.fantasy img { object-position: 60% 50%; }
.showcase-card.scifi img { object-position: 54% 50%; }
.showcase-card.adventure img { object-position: 52% 50%; }
.showcase-gradient { position: absolute; inset: 35% 0 0; background: linear-gradient(180deg, transparent 0%, rgba(4,6,14,.12) 22%, rgba(4,6,14,.94) 84%, rgba(4,6,14,.99) 100%); }
.showcase-content { position: absolute; left: 0; right: 0; bottom: 0; z-index: 2; display: flex; align-items: flex-end; justify-content: space-between; gap: 18px; padding: 28px; }
.showcase-content span { color: #c4cbe0; text-transform: uppercase; letter-spacing: .14em; font-size: 11px; font-weight: 800; }
.showcase-content h3 { margin: 6px 0 0; font-size: 27px; letter-spacing: -.035em; }
.showcase-badge { flex: 0 0 48px; width: 48px; height: 48px; display: grid; place-items: center; border-radius: 15px; background: rgba(151, 58, 255, .18); border: 1px solid rgba(184, 112, 255, .28); color: #c98aff; backdrop-filter: blur(8px); }
.scifi .showcase-badge { color: #7fc2ff; background: rgba(46, 118, 255, .16); border-color: rgba(80, 159, 255, .3); }
.adventure .showcase-badge { color: #ffb36d; background: rgba(255, 109, 38, .15); border-color: rgba(255, 132, 73, .3); }
.section-action { display: flex; justify-content: center; margin-top: 34px; }

.process { background: #050711; }
.split-heading { display: grid; grid-template-columns: 1.15fr .85fr; gap: 80px; align-items: end; }
.split-heading p { padding-bottom: 8px; }
.process-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; }
.process-card { position: relative; min-height: 330px; padding: 30px; border: 1px solid var(--border); border-radius: 22px; background: linear-gradient(160deg, rgba(16, 21, 40, .95), rgba(8, 11, 23, .98)); box-shadow: 0 18px 50px rgba(0,0,0,.22); }
.process-card.featured { border-color: rgba(167, 100, 255, .44); background: radial-gradient(circle at 78% 10%, rgba(119, 56, 255, .19), transparent 40%), linear-gradient(160deg, rgba(19, 22, 49, .97), rgba(8, 11, 23, .98)); }
.step-number { position: absolute; right: 24px; top: 20px; color: rgba(220, 226, 255, .16); font-size: 54px; font-weight: 900; letter-spacing: -.06em; }
.process-icon { width: 64px; height: 64px; display: grid; place-items: center; border-radius: 19px; color: #d0a1ff; background: linear-gradient(180deg, rgba(146, 67, 255, .20), rgba(54, 81, 255, .08)); border: 1px solid rgba(186, 125, 255, .25); box-shadow: 0 18px 44px rgba(79, 44, 180, .16); }
.process-card h3 { margin: 44px 0 12px; font-size: 25px; letter-spacing: -.03em; }
.process-card p { margin: 0; color: var(--muted); font-size: 16px; }

.studio-panel { display: grid; grid-template-columns: .86fr 1.14fr; gap: 70px; align-items: center; background: radial-gradient(circle at 20% 55%, rgba(120, 54, 255, .10), transparent 28%), linear-gradient(180deg, #080b16, #050711); border-top: 1px solid rgba(255,255,255,.04); border-bottom: 1px solid rgba(255,255,255,.04); }
.studio-copy h2 { font-size: clamp(42px, 3.8vw, 60px); }
.text-link { display: inline-flex; align-items: center; gap: 10px; margin-top: 26px; color: #cda1ff; font-weight: 750; }
.value-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 16px; }
.value-card { min-height: 210px; padding: 24px; border-radius: 20px; border: 1px solid rgba(158, 172, 211, .20); background: rgba(10, 14, 28, .82); }
.value-icon { width: 46px; height: 46px; display: grid; place-items: center; border-radius: 14px; color: #b879ff; background: rgba(143, 67, 255, .12); }
.value-card:nth-child(2) .value-icon { color: #65b6ff; background: rgba(45, 115, 255, .12); }
.value-card:nth-child(3) .value-icon { color: #ff9963; background: rgba(255, 106, 45, .12); }
.value-card:nth-child(4) .value-icon { color: #62e6be; background: rgba(44, 199, 145, .12); }
.value-card h3 { margin: 24px 0 8px; font-size: 20px; letter-spacing: -.02em; }
.value-card p { margin: 0; color: #9da8be; font-size: 14px; }

.local-cloud { background: #050711; }
.choice-card { display: grid; grid-template-columns: 1fr 80px 1fr; border: 1px solid rgba(165, 179, 218, .24); border-radius: 28px; overflow: hidden; background: rgba(9, 13, 26, .86); box-shadow: var(--shadow); }
.choice-side { padding: 42px; }
.local-side { background: radial-gradient(circle at 0 0, rgba(136, 67, 255, .17), transparent 44%); }
.cloud-side { background: radial-gradient(circle at 100% 0, rgba(45, 123, 255, .17), transparent 44%); }
.choice-heading { display: flex; align-items: center; justify-content: space-between; gap: 20px; }
.choice-kicker { color: #c595ff; text-transform: uppercase; font-size: 12px; letter-spacing: .15em; font-weight: 850; }
.cloud-side .choice-kicker { color: #84c2ff; }
.choice-heading strong { padding: 7px 10px; border-radius: 999px; color: #9cf3d0; background: rgba(54, 214, 151, .10); border: 1px solid rgba(86, 230, 170, .20); font-size: 11px; text-transform: uppercase; letter-spacing: .08em; }
.cloud-side .choice-heading strong { color: #b8c6ff; background: rgba(79, 94, 255, .12); border-color: rgba(111, 127, 255, .22); }
.choice-side h3 { margin: 28px 0 24px; font-size: 31px; line-height: 1.15; letter-spacing: -.035em; }
.choice-side ul { display: grid; gap: 14px; padding: 0; margin: 0; list-style: none; color: #b6c0d4; }
.choice-side li { position: relative; padding-left: 26px; }
.choice-side li::before { content: "✓"; position: absolute; left: 0; color: #77e7ba; font-weight: 900; }
.choice-divider { display: grid; place-items: center; position: relative; }
.choice-divider::before { content: ""; position: absolute; top: 0; bottom: 0; width: 1px; background: rgba(255,255,255,.09); }
.choice-divider span { position: relative; z-index: 1; width: 40px; height: 40px; display: grid; place-items: center; border-radius: 50%; color: #9ca7bc; background: #090d1a; border: 1px solid rgba(255,255,255,.12); font-size: 12px; font-weight: 800; }
.time-estimate { display: flex; align-items: center; justify-content: space-between; gap: 24px; margin-top: 32px; padding-top: 24px; border-top: 1px solid rgba(255,255,255,.09); color: #97a3b9; font-size: 13px; }
.time-estimate strong { color: white; font-size: 18px; }

.final-cta { position: relative; min-height: 390px; margin: 0 max(24px, calc((100vw - 1320px)/2)) 0; padding: 64px 70px; border: 1px solid rgba(176, 190, 229, .30); border-radius: 30px; overflow: hidden; display: grid; grid-template-columns: 1.1fr .9fr; align-items: center; gap: 50px; background: #0a0e1d; isolation: isolate; box-shadow: 0 24px 80px rgba(0,0,0,.40); }
.cta-art { position: absolute; inset: 0; z-index: -3; background: linear-gradient(90deg, rgba(6,8,18,.88) 0%, rgba(6,8,18,.68) 42%, rgba(6,8,18,.22) 100%), url('assets/hero-realms.png') center 58%/cover no-repeat; filter: saturate(.9); }
.cta-grid { position: absolute; inset: 0; z-index: -2; opacity: .28; background-image: linear-gradient(rgba(255,255,255,.05) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,.05) 1px, transparent 1px); background-size: 44px 44px; mask-image: linear-gradient(90deg, transparent, black 65%); }
.final-cta h2 { font-size: clamp(50px, 4.8vw, 72px); }
.cta-copy p { max-width: 620px; margin: 0; color: #d6dcea; font-size: 18px; }
.cta-action { display: grid; justify-items: start; gap: 14px; }
.cta-action > span { color: #adb7ca; font-size: 12px; }

.site-footer { width: min(calc(100% - 96px), var(--content)); margin: 0 auto; min-height: 150px; display: grid; grid-template-columns: 1fr auto auto; align-items: center; gap: 36px; color: #8792a8; font-size: 13px; }
.footer-brand .brand-mark { font-size: 24px; }
.footer-brand > span:last-child { color: #7d889d; }
.footer-links { display: flex; gap: 28px; color: #a6b0c4; }
.footer-links a:hover { color: white; }
.footer-meta { white-space: nowrap; }

@media (max-width: 1120px) {
  .site-header { grid-template-columns: 1fr auto; }
  .nav-links { display: none; }
  .hero { min-height: 900px; align-items: flex-start; padding-top: 180px; }
  .hero-copy { width: min(680px, 70vw); }
  .runner-card { right: 48px; bottom: 178px; }
  .hero-proof { grid-template-columns: repeat(2, 1fr); }
  .proof-item { min-height: 52px; }
  .proof-item:nth-child(2) { border-right: 0; }
  .showcase-grid { grid-template-columns: repeat(2, 1fr); }
  .showcase-card:last-child { grid-column: 1 / -1; aspect-ratio: 1.9; }
  .studio-panel { grid-template-columns: 1fr; }
}

@media (max-width: 820px) {
  .site-header { width: calc(100% - 24px); top: 12px; padding-left: 16px; }
  .brand-tag { display: none; }
  .hero { min-height: 1020px; padding: 150px 22px 260px; }
  .hero-art { object-position: 57% center; }
  .hero-vignette { background: linear-gradient(90deg, rgba(2,4,11,.94), rgba(3,5,12,.58) 72%, rgba(3,5,12,.28)), linear-gradient(180deg, rgba(2,4,11,.42), transparent 38%, rgba(4,6,15,.98)); }
  .hero-copy { width: 100%; }
  .hero h1 { font-size: clamp(62px, 18vw, 88px); }
  .runner-card { position: absolute; left: 22px; right: 22px; bottom: 165px; width: auto; }
  .hero-proof { width: calc(100% - 32px); bottom: 18px; grid-template-columns: 1fr 1fr; padding: 10px; }
  .proof-item { padding: 8px; gap: 10px; }
  .proof-icon { display: none; }
  .proof-item span { white-space: normal; }
  .section { padding: 86px 22px; }
  .showcase-grid, .process-grid, .value-grid { grid-template-columns: 1fr; }
  .showcase-card, .showcase-card:last-child { grid-column: auto; aspect-ratio: 1.06; }
  .split-heading { grid-template-columns: 1fr; gap: 18px; }
  .studio-panel { gap: 42px; }
  .choice-card { grid-template-columns: 1fr; }
  .choice-divider { height: 64px; }
  .choice-divider::before { left: 0; right: 0; top: 50%; bottom: auto; width: auto; height: 1px; }
  .final-cta { margin: 0 12px; padding: 52px 26px; grid-template-columns: 1fr; }
  .site-footer { width: calc(100% - 44px); grid-template-columns: 1fr; gap: 18px; padding: 44px 0; }
  .footer-links { flex-wrap: wrap; }
}

@media (max-width: 520px) {
  .site-header > .button span { display: none; }
  .site-header > .button { width: 46px; padding: 0; }
  .hero-actions { display: grid; grid-template-columns: 1fr; }
  .button { width: 100%; }
  .hero-note { font-size: 12px; }
  .runner-card { padding: 16px; }
  .hero-proof { grid-template-columns: 1fr; }
  .proof-item { border-right: 0; border-bottom: 1px solid rgba(255,255,255,.08); }
  .proof-item:last-child { border-bottom: 0; }
  .hero { min-height: 1180px; padding-bottom: 400px; }
  .section-heading h2, .studio-copy h2, .final-cta h2 { font-size: 40px; }
  .choice-side { padding: 28px 22px; }
  .button-large { min-width: 0; }
}

</style>

