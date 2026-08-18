import { describe, it, expect, beforeEach } from 'vitest';
import { sessionState, fetchSession, selectTenant, clearSession } from './session.svelte.js';
import type { RtiApiClient } from '../api/rti.js';

describe('session.svelte.ts', () => {
  beforeEach(() => {
    clearSession();
  });

  it('fetchSession handles single tenant', async () => {
    const mockApi = {
      getSession: async () => ({
        uid: 'user1',
        memberships: [{ tenant_id: 't1', role: 'admin' }]
      })
    } as RtiApiClient;

    await fetchSession(mockApi);
    
    expect(sessionState.data?.uid).toBe('user1');
    expect(sessionState.selectedTenantId).toBe('t1');
  });

  it('fetchSession handles multiple tenants without selection', async () => {
    const mockApi = {
      getSession: async () => ({
        uid: 'user1',
        memberships: [
          { tenant_id: 't1', role: 'admin' },
          { tenant_id: 't2', role: 'member' }
        ]
      })
    } as RtiApiClient;

    await fetchSession(mockApi);
    
    expect(sessionState.selectedTenantId).toBeNull();
  });

  it('selectTenant updates state on valid tenant', async () => {
    const mockApi = {
      getSession: async () => ({
        uid: 'user1',
        memberships: [
          { tenant_id: 't1', role: 'admin' },
          { tenant_id: 't2', role: 'member' }
        ]
      })
    } as RtiApiClient;

    await fetchSession(mockApi);
    selectTenant('t2');
    
    expect(sessionState.selectedTenantId).toBe('t2');
  });

  it('selectTenant throws on invalid tenant', async () => {
    const mockApi = {
      getSession: async () => ({
        uid: 'user1',
        memberships: [
          { tenant_id: 't1', role: 'admin' }
        ]
      })
    } as RtiApiClient;

    await fetchSession(mockApi);
    
    expect(() => selectTenant('t2')).toThrow('Invalid tenant selection');
  });
  
  it('clearSession resets state', async () => {
    sessionState.selectedTenantId = 't1';
    sessionState.data = { uid: 'u1', memberships: [] };
    clearSession();
    expect(sessionState.selectedTenantId).toBeNull();
    expect(sessionState.data).toBeNull();
  });
});
