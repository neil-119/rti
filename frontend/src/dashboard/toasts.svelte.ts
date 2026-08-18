export interface DashboardToast {
  id: number;
  message: string;
  visible: boolean;
}

let nextId = 0;

export const dashboardToasts = $state<DashboardToast[]>([]);

export function showDashboardToast(message: string): void {
  const id = nextId++;
  const toast: DashboardToast = { id, message, visible: false };
  dashboardToasts.push(toast);
  requestAnimationFrame(() => {
    if (dashboardToasts.some((t) => t.id === id)) toast.visible = true;
  });
  window.setTimeout(() => {
    toast.visible = false;
    window.setTimeout(() => {
      const index = dashboardToasts.findIndex((t) => t.id === id);
      if (index !== -1) dashboardToasts.splice(index, 1);
    }, 240);
  }, 2600);
}
