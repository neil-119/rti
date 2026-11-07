<script lang="ts">
  import { browser } from '$app/environment';
  import { base, resolve } from '$app/paths';
  import { page } from '$app/state';
  import {
    authState,
    loginWithEmailAndPassword,
    signupWithEmailAndPassword,
    loginWithGoogle,
  } from '../../lib/auth/firebase.svelte';
  import { safeTarget } from '../../lib/auth/safeTarget';
  import { createRtiApiClient } from '$lib/api/rti';
  import Footer from '$lib/components/Footer.svelte';

  let email = $state('');
  let password = $state('');
  let submitting = $state(false);
  let submittingGoogle = $state(false);
  let formError = $state<string | null>(null);
  let runnerExchanging = $state(false);
  let runnerExchangeAttempted = $state(false);
  let mode = $state<'login' | 'signup'>('login');

  const intended = $derived(safeTarget(page.url.searchParams.get('next')));

  function validateRunnerCallback(raw: string | null): URL | null {
    if (!raw) return null;
    try {
      const url = new URL(raw);
      if (url.protocol !== 'http:') return null;
      if (url.port !== '13337') return null;
      if (url.pathname !== '/auth/callback') return null;
      if (url.username || url.password || url.hash) return null;
      const host = url.hostname;
      const isLoopback = host === '127.0.0.1' || host === 'localhost' || host === '::1';
      const isPrivateIp = /^192\.168\.\d+\.\d+$/.test(host) ||
                          /^10\.\d+\.\d+\.\d+$/.test(host) ||
                          /^172\.(1[6-9]|2[0-9]|3[0-1])\.\d+\.\d+$/.test(host);
      if (!isLoopback && !isPrivateIp) return null;
      return url;
    } catch {
      return null;
    }
  }

  function retryRunnerExchange() {
    runnerExchangeAttempted = false;
    formError = null;
  }

  $effect(() => {
    if (browser && !authState.initializing && authState.user && !runnerExchanging && !runnerExchangeAttempted) {
      const user = authState.user;
      const rawRunnerCallback = page.url.searchParams.get('runner_callback');
      if (rawRunnerCallback) {
        const loopbackUrl = validateRunnerCallback(rawRunnerCallback);
        if (!loopbackUrl) {
          runnerExchangeAttempted = true;
          formError = 'Invalid runner callback URL. Only local runner callback port 13337 (/auth/callback) is permitted.';
          return;
        }

        const codeChallenge = page.url.searchParams.get('code_challenge');
        if (
          !codeChallenge ||
          codeChallenge.length < 43 ||
          codeChallenge.length > 128 ||
          !/^[a-zA-Z0-9_-]+$/.test(codeChallenge)
        ) {
          runnerExchangeAttempted = true;
          formError = 'Invalid or missing PKCE code_challenge parameter.';
          return;
        }

        const stateParam = page.url.searchParams.get('state');
        if (
          !stateParam ||
          stateParam.length < 16 ||
          stateParam.length > 128 ||
          !/^[a-zA-Z0-9_-]+$/.test(stateParam)
        ) {
          runnerExchangeAttempted = true;
          formError = 'Invalid or missing state parameter. A secure 16-128 character state is required.';
          return;
        }

        runnerExchanging = true;
        runnerExchangeAttempted = true;
        const api = createRtiApiClient();
        api
          .createRunnerCode(codeChallenge, stateParam, user.refreshToken || '')
          .then(({ code }) => {
            const redirectUrl = new URL(loopbackUrl.href);
            redirectUrl.searchParams.set('code', code);
            redirectUrl.searchParams.set('state', stateParam);
            window.location.assign(redirectUrl.toString());
          })
          .catch((err) => {
            runnerExchanging = false;
            formError = `Failed to generate secure runner authorization code: ${err instanceof Error ? err.message : String(err)}`;
          });
        return;
      }

      // A full navigation is intentional after Firebase changes identity. It
      // reloads all tenant-scoped state and prefixes the validated local target
      // with SvelteKit's configured base path.
      window.location.assign(`${base}${intended}`);
    }
  });

  async function handleEmailSubmit(event: SubmitEvent) {
    event.preventDefault();
    formError = null;
    submitting = true;
    try {
      if (mode === 'signup') {
        await signupWithEmailAndPassword(email, password);
      } else {
        await loginWithEmailAndPassword(email, password);
      }
    } catch {
      formError = authState.authError ?? (mode === 'signup' ? 'Sign-up failed.' : 'Sign-in failed. Please try again.');
    } finally {
      submitting = false;
    }
  }

  async function handleGoogle() {
    formError = null;
    submittingGoogle = true;
    try {
      await loginWithGoogle();
    } catch (error: unknown) {
      const code = (error as { code?: unknown } | null)?.code;
      if (code !== 'auth/popup-closed-by-user') {
        formError = authState.authError ?? 'Sign-in failed. Please try again.';
      }
    } finally {
      submittingGoogle = false;
    }
  }
</script>

<svelte:head><title>{mode === 'signup' ? 'Create Account' : 'Sign in'} · RTI Studio</title></svelte:head>

<div class="login-shell">
  <div class="login-card">
    <a class="brand" href={resolve('/')}>RTI</a>
    <p class="eyebrow">RTI STUDIO</p>
    <h1>{mode === 'signup' ? 'Create an account' : 'Sign in'}</h1>
    <p class="intro">
      {mode === 'signup' 
        ? 'Get started with your RTI Studio workspace.' 
        : 'Sign in to access your RTI Studio workspace.'}
    </p>

    <button class="google" type="button" disabled={submittingGoogle || authState.initializing} onclick={handleGoogle}>
      {#if submittingGoogle}
        Signing in…
      {:else}
        Continue with Google
      {/if}
    </button>

    <div class="divider"><span>or</span></div>

    <form onsubmit={handleEmailSubmit}>
      <label>
        Email
        <input
          type="email"
          bind:value={email}
          autocomplete="email"
          placeholder="you@example.com"
          required
          disabled={submitting || authState.initializing}
        />
      </label>
      <label>
        Password
        <input
          type="password"
          bind:value={password}
          autocomplete={mode === 'signup' ? 'new-password' : 'current-password'}
          placeholder="Your password"
          required
          disabled={submitting || authState.initializing}
        />
      </label>
      {#if formError || authState.authError}
        <div class="error-container">
          <p class="error" role="alert">{formError || authState.authError}</p>
          {#if runnerExchangeAttempted && !runnerExchanging && page.url.searchParams.get('runner_callback')}
            <button type="button" class="retry-button" onclick={retryRunnerExchange}>
              Retry Runner Authentication
            </button>
          {/if}
        </div>
      {/if}
      <button class="submit" type="submit" disabled={submitting || authState.initializing}>
        {#if submitting}
          {mode === 'signup' ? 'Creating account…' : 'Signing in…'}
        {:else if authState.initializing}
          Checking session…
        {:else}
          {mode === 'signup' ? 'Create account' : 'Sign in'}
        {/if}
      </button>
      <div style="text-align: center; margin-top: 12px; font-size: 13px;">
        {#if mode === 'login'}
          <span style="color: var(--text-muted);">Don't have an account?</span>
          <button type="button" class="text-button" style="padding: 4px; min-height: 0" onclick={() => { mode = 'signup'; formError = null; }}>Sign up</button>
        {:else}
          <span style="color: var(--text-muted);">Already have an account?</span>
          <button type="button" class="text-button" style="padding: 4px; min-height: 0" onclick={() => { mode = 'login'; formError = null; }}>Sign in</button>
        {/if}
      </div>
    </form>
    <Footer />
  </div>
</div>

<style>
  .login-shell {
    min-height: 100vh;
    display: grid;
    place-items: center;
    padding: 24px;
    background:
      radial-gradient(circle at 80% 10%, rgba(80, 47, 176, 0.22), transparent 26rem),
      radial-gradient(circle at 15% 90%, rgba(0, 130, 255, 0.14), transparent 30rem),
      #050711;
    color: #f7f8fc;
    font-family: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  }
  .login-card {
    width: 100%;
    max-width: 420px;
    padding: 40px 36px;
    border: 1px solid rgba(146, 157, 193, 0.17);
    border-radius: 22px;
    background: rgba(11, 15, 28, 0.9);
    box-shadow: 0 24px 80px rgba(0, 0, 0, 0.35);
  }
  .brand {
    display: block;
    margin-bottom: 28px;
    color: #ffffff;
    font-size: 1.75rem;
    font-weight: 800;
    text-decoration: none;
  }
  .eyebrow {
    margin: 0 0 6px;
    color: #91a9ff;
    font-size: 0.75rem;
    letter-spacing: 0.16em;
  }
  h1 {
    margin: 0 0 8px;
    font-size: 2rem;
    font-weight: 700;
  }
  .intro {
    margin: 0 0 28px;
    color: #b8c1dc;
    line-height: 1.6;
  }
  button {
    width: 100%;
    padding: 12px 16px;
    border: 0;
    border-radius: 12px;
    font: inherit;
    font-weight: 600;
    cursor: pointer;
  }
  button:disabled {
    cursor: not-allowed;
    opacity: 0.6;
  }
  .google {
    background: #ffffff;
    color: #1f2430;
  }
  .google:hover {
    background: #ececf1;
  }
  .divider {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 20px 0;
    color: #858ca5;
    font-size: 0.8rem;
  }
  .divider::before,
  .divider::after {
    content: '';
    height: 1px;
    flex: 1;
    background: rgba(146, 157, 193, 0.17);
  }
  form {
    display: grid;
    gap: 16px;
  }
  label {
    display: grid;
    gap: 6px;
    color: #c1c6d8;
    font-size: 0.875rem;
  }
  input {
    padding: 12px 14px;
    border: 1px solid rgba(146, 157, 193, 0.22);
    border-radius: 12px;
    background: #0a0e1c;
    color: #f7f8fc;
    font: inherit;
  }
  input:focus-visible {
    outline: 2px solid #a978ff;
    outline-offset: 2px;
  }
  .error {
    margin: 0;
    color: #ff7a8a;
    font-size: 0.875rem;
    line-height: 1.5;
  }
  .submit {
    margin-top: 4px;
    background: #8f4dff;
    color: #ffffff;
  }
  .submit:hover {
    background: #a978ff;
  }
  @media (max-width: 480px) {
    .login-card {
      padding: 32px 24px;
    }
  }
</style>
