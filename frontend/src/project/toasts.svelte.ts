export interface ProjectToast {
  id: number;
  title: string;
  message: string;
}

let nextId = 0;

export const projectToasts = $state<ProjectToast[]>([]);

export function showProjectToast(title: string, message: string): void {
  const id = nextId++;
  projectToasts.push({ id, title, message });
  window.setTimeout(() => {
    const index = projectToasts.findIndex((t) => t.id === id);
    if (index !== -1) projectToasts.splice(index, 1);
  }, 3000);
}
