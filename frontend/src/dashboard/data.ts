import type { CreationOption, Project } from './types';

export const defaultProjects: Project[] = [
  {
    title: "Dragon's Fall",
    type: 'Video',
    updated: 'Updated 2 hours ago',
    meta: 'Scene 12 of 18',
    progress: 72,
    image: '/assets/fantasy-dragon.png',
    position: '58% 54%',
  },
  {
    title: 'Neon Uprising',
    type: 'Video',
    updated: 'Updated yesterday',
    meta: 'Rough cut',
    progress: 48,
    image: '/assets/scifi-city.png',
    position: '48% 50%',
  },
  {
    title: 'Lost Expedition',
    type: 'Image series',
    updated: 'Updated yesterday',
    meta: '24 selected takes',
    progress: 86,
    image: '/assets/adventure-beast.png',
    position: '50% 58%',
  },
  {
    title: 'Starfall',
    type: 'Sequence',
    updated: 'Updated 3 days ago',
    meta: '6 shots',
    progress: 31,
    image: '/assets/hero-realms.png',
    position: '75% 50%',
  },
  {
    title: 'Kingdom of Ash',
    type: 'Video',
    updated: 'Updated 5 days ago',
    meta: 'Draft 3',
    progress: 64,
    image: '/assets/fantasy-dragon.png',
    position: '22% 50%',
  },
];

export const creationOptions: CreationOption[] = [
  { icon: 'image', title: 'Image', text: 'Generate still images' },
  { icon: 'video', title: 'Video', text: 'Create cinematic clips' },
  { icon: 'audio', title: 'Audio', text: 'Generate voice and sound' },
  { icon: 'sequence', title: 'Sequence', text: 'Assemble a shot sequence' },
];

export function loadStoredProjects(): Project[] {
  try {
    const raw = JSON.parse(localStorage.getItem('rti.projects') || '[]');
    if (!Array.isArray(raw)) return [];
    return raw.map((project: Record<string, unknown>) => ({
      title: String(project.title || 'Untitled project'),
      type: String(project.type || 'Project'),
      updated: String(project.updated || 'Created recently'),
      meta: String(project.meta || 'Ready to create'),
      progress: Number.isFinite(project.progress) ? (project.progress as number) : 0,
      image: String(project.image || '/assets/hero-realms.png'),
      position: String(project.position || '50% 50%'),
    }));
  } catch {
    return [];
  }
}

export function dashboardProjects(): Project[] {
  return [...loadStoredProjects(), ...defaultProjects].slice(0, 8);
}
