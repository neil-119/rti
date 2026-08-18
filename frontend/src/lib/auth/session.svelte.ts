import type { RtiApiClient } from '../api/rti';

export type TenantMembership = {
  tenant_id: string;
  role: string;
  tenant_name?: string;
};

export type SessionResponse = {
  uid: string;
  memberships: TenantMembership[];
};

export const sessionState = $state({
  data: null as SessionResponse | null,
  selectedTenantId: null as string | null,
  loading: false,
  error: null as string | null,
});

export async function fetchSession(apiClient: RtiApiClient) {
  sessionState.loading = true;
  sessionState.error = null;
  try {
    const data = await apiClient.getSession() as SessionResponse;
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
}
