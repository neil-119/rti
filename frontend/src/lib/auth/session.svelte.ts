import type { RtiApiClient, SessionResponse } from '../api/rti';

function getInitialTenant(): string | null {
  if (typeof window !== 'undefined' && typeof window.localStorage !== 'undefined' && window.localStorage) {
    try {
      return window.localStorage.getItem('rti_selected_tenant_id');
    } catch {
      return null;
    }
  }
  return null;
}

export const sessionState = $state({
  data: null as SessionResponse | null,
  selectedTenantId: getInitialTenant(),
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
    
    const persisted = getInitialTenant();
    if (data.memberships.length > 0) {
      if (persisted && data.memberships.some(m => m.tenant_id === persisted)) {
        sessionState.selectedTenantId = persisted;
      } else if (sessionState.selectedTenantId && data.memberships.some(m => m.tenant_id === sessionState.selectedTenantId)) {
        // Retain current valid selection
      } else {
        sessionState.selectedTenantId = data.memberships[0].tenant_id;
      }
      if (typeof window !== 'undefined' && window.localStorage && sessionState.selectedTenantId) {
        try {
          window.localStorage.setItem('rti_selected_tenant_id', sessionState.selectedTenantId);
        } catch {}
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
    if (typeof window !== 'undefined' && window.localStorage) {
      try {
        window.localStorage.setItem('rti_selected_tenant_id', tenantId);
      } catch {}
    }
  } else {
    throw new Error("Invalid tenant selection");
  }
}

export function clearSession() {
  sessionState.data = null;
  sessionState.selectedTenantId = null;
  sessionState.error = null;
  sessionState.loading = false;
  if (typeof window !== 'undefined' && window.localStorage) {
    try {
      window.localStorage.removeItem('rti_selected_tenant_id');
    } catch {}
  }
  supporterState.reset();
}
