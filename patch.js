const fs = require('fs');
const file = 'frontend/src/routes/login/+page.svelte';
let content = fs.readFileSync(file, 'utf8');

const replacement = 
  $effect(() => {
    if (browser && !authState.initializing && authState.user) {
      const runnerCallback = page.url.searchParams.get('runner_callback');
      if (runnerCallback) {
        authState.user.getIdToken().then(token => {
          // user._delegate.refreshToken contains the refresh token in modular SDK, or just user.refreshToken
          const refreshToken = authState.user.refreshToken || (authState.user._delegate && authState.user._delegate.refreshToken) || '';
          window.location.assign(\\?token=\&refresh_token=\\);
        });
        return;
      }

      // A full navigation is intentional after Firebase changes identity. It
      // reloads all tenant-scoped state and prefixes the validated local target
      // with SvelteKit's configured base path.
      window.location.assign(\\\\);
    }
  });
;

content = content.replace(/\\(\(\) => \{[\s\S]*?\}\);\n/, replacement.trim() + '\n');
fs.writeFileSync(file, content);
