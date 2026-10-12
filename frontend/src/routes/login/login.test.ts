import { describe, it, expect, vi } from 'vitest';

describe('login runner authorization code exchange state logic', () => {
  it('prevents retry loops when createRunnerCode rejects (including 429/network errors)', async () => {
    let runnerExchanging = false;
    let runnerExchangeAttempted = false;
    let postCallCount = 0;
    let formError: string | null = null;

    const mockApi = {
      createRunnerCode: vi.fn(async () => {
        postCallCount++;
        throw new Error('429 Too Many Requests: Rate limit exceeded');
      }),
    };

    // Simulated reaction runner
    function triggerEffect() {
      // Replicates: if (browser && !authState.initializing && authState.user && !runnerExchanging && !runnerExchangeAttempted)
      if (!runnerExchanging && !runnerExchangeAttempted) {
        runnerExchanging = true;
        runnerExchangeAttempted = true;
        mockApi
          .createRunnerCode()
          .then(() => {
            // success navigation
          })
          .catch((err: Error) => {
            runnerExchanging = false;
            formError = `Failed to generate secure runner authorization code: ${err.message}`;
          });
      }
    }

    // First trigger
    triggerEffect();
    expect(runnerExchanging).toBe(true);
    expect(runnerExchangeAttempted).toBe(true);
    expect(postCallCount).toBe(1);

    // Wait for promise rejection to settle
    await Promise.resolve();
    await Promise.resolve();

    expect(runnerExchanging).toBe(false);
    expect(runnerExchangeAttempted).toBe(true);
    expect(formError).toContain('429 Too Many Requests');

    // Subsequent re-evaluations (e.g. from state change or effect re-execution) must NOT trigger another request!
    triggerEffect();
    triggerEffect();
    expect(postCallCount).toBe(1);

    // Explicit user retry resets attempt state and re-triggers
    function retryRunnerExchange() {
      runnerExchangeAttempted = false;
      formError = null;
    }

    retryRunnerExchange();
    expect(runnerExchangeAttempted).toBe(false);
    expect(formError).toBeNull();

    triggerEffect();
    expect(postCallCount).toBe(2);
    expect(runnerExchanging).toBe(true);
  });
});
