import type { RtiApiClient, SessionResponse } from '../api/rti';

export const sessionState = $state({
  data: null as SessionResponse | null,
  selectedTenantId: null as string | null,
  loading: false,
  error: null as string | null,
});

function getInitialSupporter(): boolean {
  if (typeof window !== 'undefined' && typeof window.localStorage !== 'undefined' && window.localStorage) {
    try {
      return window.localStorage.getItem('rti_patreon_supporter') === 'true';
    } catch {
      return false;
    }
  }
  return false;
}

export const supporterState = $state({
  isSupporter: getInitialSupporter(),
  setSupporter(value: boolean) {
    this.isSupporter = value;
    if (typeof window !== 'undefined' && typeof window.localStorage !== 'undefined' && window.localStorage) {
      try {
        window.localStorage.setItem('rti_patreon_supporter', String(value));
      } catch {}
    }
  },
  toggle() {
    this.setSupporter(!this.isSupporter);
  },
  reset() {
    this.isSupporter = false;
    if (typeof window !== 'undefined' && typeof window.localStorage !== 'undefined' && window.localStorage) {
      try {
        window.localStorage.removeItem('rti_patreon_supporter');
      } catch {}
    }
  }
});

export async function fetchSession(apiClient: RtiApiClient) {
  sessionState.loading = true;
  sessionState.error = null;
  try {
    const data = await apiClient.getSession();
    sessionState.data = data;
    
    if (data.memberships.length === 1) {
      sessionState.selectedTenantId = data.memberships[0].tenant_id;
    } else if (data.memberships.length > 1) {
      if (!data.memberships.find(m => m.tenant_id === sessionState.selectedTenantId)) {
        sessionState.selectedTenantId = null;
      }
    } else {
      sessionState.selectedTenantId = null;
    }
  } catch (e: unknown) {
    sessionState.error = e instanceof Error ? e.message : String(e);
  } finally {
    sessionState.loading = false;
  }
}

export async function bootstrapTenant(apiClient: RtiApiClient, name: string) {
  sessionState.loading = true;
  sessionState.error = null;
  try {
    await apiClient.createTenant({ name });
    await fetchSession(apiClient);
  } catch (e: unknown) {
    sessionState.error = e instanceof Error ? e.message : String(e);
    sessionState.loading = false;
  }
}

export function selectTenant(tenantId: string) {
  if (sessionState.data?.memberships.some(m => m.tenant_id === tenantId)) {
    sessionState.selectedTenantId = tenantId;
  } else {
    throw new Error("Invalid tenant selection");
  }
}

export function clearSession() {
  sessionState.data = null;
  sessionState.selectedTenantId = null;
  sessionState.error = null;
  sessionState.loading = false;
  supporterState.reset();
}
