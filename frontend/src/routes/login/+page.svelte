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
  import Footer from '$lib/components/Footer.svelte';

  let email = $state('');
  let password = $state('');
  let submitting = $state(false);
  let submittingGoogle = $state(false);
  let formError = $state<string | null>(null);
  let mode = $state<'login' | 'signup'>('login');

  const intended = $derived(safeTarget(page.url.searchParams.get('next')));

  $effect(() => {
    if (browser && !authState.initializing && authState.user) {
      const user = authState.user;
      const runnerCallback = page.url.searchParams.get('runner_callback');
      if (runnerCallback) {
        user.getIdToken().then(token => {
          const refreshToken = user.refreshToken || '';
          window.location.assign(`${runnerCallback}?token=${token}&refresh_token=${refreshToken}`);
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
        <p class="error" role="alert">{formError || authState.authError}</p>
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
