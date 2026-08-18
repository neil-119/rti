import { modelCatalog, modelStateDefaults, validStates } from './data.js';
import type { ModelKind, ProjectState } from './types.js';
import { showProjectToast } from './toasts.svelte.ts';
import { replaceState } from '$app/navigation';
import type { Project, Season, Episode, Scene, Take } from '../lib/api/rti';

export const state = $state({
  currentState: 'takes' as ProjectState,
  projectName: 'Eclipse Protocol',
  projectId: null as string | null,
  assistantOpen: true,
  selectedTake: null as string | null,
  promotedTake: null as string | null,
  continueFromPrevious: true,
  transition: 'Cross dissolve',
  sceneModal: null as null | 'assets' | 'scratch',
  assetSelection: new Set<string>(),
  modelState: { ...modelStateDefaults },
  loading: false,
  project: null as Project | null,
  seasons: [] as Season[],
  episodes: [] as Episode[],
  scenes: [] as Scene[],
  takes: [] as Take[],
});

export async function initProject(search: URLSearchParams, projectName?: string): Promise<void> {
  const requested = (search.get('state') || search.get('view') || 'takes').toLowerCase();
  state.currentState = validStates.includes(requested) ? (requested as ProjectState) : 'takes';
  state.projectName = projectName || search.get('project') || 'Eclipse Protocol';
  
  state.loading = true;
  try {
    const { RtiApiClient } = await import('../lib/api/rti');
    const api = new RtiApiClient(import.meta.env.VITE_API_BASE_URL || 'http://localhost:8080');
    
    // Simplistic load for now based on what we have
    const projects = await api.listProjects();
    const proj = projects.find(p => p.name === state.projectName) || projects[0];
    
    if (proj) {
      state.project = proj;
      state.projectId = proj.id;
      state.projectName = proj.name;
      
      state.seasons = await api.listSeasons(proj.id);
      if (state.seasons.length > 0) {
        state.episodes = await api.listEpisodes(state.seasons[0].id);
        if (state.episodes.length > 0) {
          state.scenes = await api.listScenes(state.episodes[0].id);
          if (state.scenes.length > 0) {
            state.takes = await api.listTakes(state.scenes[0].id);
            if (state.takes.length > 0) {
              state.selectedTake = state.takes[0].id;
              state.promotedTake = state.takes[0].id;
            }
          }
        }
      }
    }
  } catch (err) {
    console.error('Failed to load project from API:', err);
  } finally {
    state.loading = false;
  }
}

export function selectedModelName(id: keyof typeof state.modelState): string {
  const value = state.modelState[id];
  for (const choices of Object.values(modelCatalog)) {
    for (const choice of choices) {
      if (choice.modelId === value) return choice.displayName.replace('RTI Auto — ', 'Auto · ').replace('RTI Auto - ', 'Auto · ');
    }
  }
  return 'Auto';
}

export function setModel(id: string, value: string): void {
  state.modelState[id] = value;
  showProjectToast('Model updated', `${selectedModelName(id as keyof typeof state.modelState)} will be used for this task.`);
}

export function setTransition(value: string): void {
  state.transition = value;
  showProjectToast('Transition updated', `${value} will be used between this scene and the next.`);
}

export function setState(next: ProjectState): void {
  state.currentState = next;
  syncUrl();
}

export function syncUrl(): void {
  const next = new URLSearchParams(window.location.search);
  next.set('state', state.currentState);
  if (state.projectName !== 'Eclipse Protocol') next.set('project', state.projectName);
  replaceState(`${window.location.pathname}?${next.toString()}`, {});
}

export function prototype(): void {
  showProjectToast('Prototype link', 'This destination will be connected in a later pass.');
}

export async function createSeason(): Promise<void> {
  try {
    if (!state.projectId) throw new Error('No project ID');
    const { RtiApiClient } = await import('../lib/api/rti');
    const api = new RtiApiClient(import.meta.env.VITE_API_BASE_URL || 'http://localhost:8080');
    const newSeason = await api.createSeason({
      project_id: state.projectId,
      name: `Season ${state.seasons.length + 1}`,
      season_number: state.seasons.length + 1
    });
    state.seasons = [...state.seasons, newSeason];
    setState('season');
    showProjectToast('Season created', `Season ${newSeason.season_number} is ready. Add your first episode when you are ready.`);
  } catch (e) {
    showProjectToast('Error', 'Failed to create season.');
  }
}

export async function createEpisode(): Promise<void> {
  try {
    if (state.seasons.length === 0) throw new Error('No season');
    const { RtiApiClient } = await import('../lib/api/rti');
    const api = new RtiApiClient(import.meta.env.VITE_API_BASE_URL || 'http://localhost:8080');
    const newEp = await api.createEpisode({
      season_id: state.seasons[0].id,
      name: `Episode ${state.episodes.length + 1}`,
      episode_number: state.episodes.length + 1
    });
    state.episodes = [...state.episodes, newEp];
    setState('pending');
    showProjectToast('Episode created', `Episode ${newEp.episode_number} is ready with a starter scene plan.`);
  } catch (e) {
    showProjectToast('Error', 'Failed to create episode.');
  }
}

export function selectTake(id: string): void {
  state.selectedTake = id;
}

export function promote(): void {
  state.promotedTake = state.selectedTake;
  showProjectToast('Take promoted', `Take ${state.selectedTake} is now the scene's promoted take.`);
}

export function toggleContinuity(): void {
  state.continueFromPrevious = !state.continueFromPrevious;
  showProjectToast(
    'Continuity updated',
    state.continueFromPrevious
      ? 'New takes can use the previous promoted scene as visual context.'
      : 'This scene will generate independently from the previous scene.',
  );
}

export function sceneFromAssets(): void {
  state.sceneModal = 'assets';
  state.assetSelection.clear();
}

export function sceneFromScratch(): void {
  state.sceneModal = 'scratch';
}

export function closeModal(): void {
  state.sceneModal = null;
}

export function toggleAsset(id: string): void {
  if (state.assetSelection.has(id)) state.assetSelection.delete(id);
  else state.assetSelection.add(id);
}

export async function createFromAssets(): Promise<void> {
  if (!state.assetSelection.size) {
    showProjectToast('Choose an asset', 'Select at least one asset from your runners.');
    return;
  }
  const count = state.assetSelection.size;
  closeModal();

  try {
    if (state.episodes.length === 0) throw new Error('No episode');
    // First create a scene
    const { RtiApiClient } = await import('../lib/api/rti');
    const api = new RtiApiClient(import.meta.env.VITE_API_BASE_URL || 'http://localhost:8080');
    
    const newScene = await api.createScene({
      episode_id: state.episodes[0].id,
      name: `Scene from assets`,
      scene_number: state.scenes.length + 1
    });
    state.scenes = [...state.scenes, newScene];

    const newTake = await api.createTake({
      scene_id: newScene.id,
      take_number: 1,
      status: 'Queued',
      assets: Array.from(state.assetSelection),
      model: selectedModelName('sceneCreate')
    } as any);
    
    state.takes = [...state.takes, newTake];
    
    showProjectToast(
      'Scene created',
      `RTI created a scene draft using ${count} local asset${count === 1 ? '' : 's'} and ${selectedModelName('sceneCreate')}.`,
    );
  } catch (error) {
    showProjectToast('Error', 'Failed to create scene from assets.');
  }
}

export async function createScene(): Promise<void> {
  closeModal();
  try {
    if (state.episodes.length === 0) throw new Error('No episode');
    const { RtiApiClient } = await import('../lib/api/rti');
    const api = new RtiApiClient(import.meta.env.VITE_API_BASE_URL || 'http://localhost:8080');
    const newScene = await api.createScene({
      episode_id: state.episodes[0].id,
      name: `Scene ${state.scenes.length + 1}`,
      scene_number: state.scenes.length + 1
    });
    state.scenes = [...state.scenes, newScene];
    showProjectToast('Scene created', 'A new scene was added to Episode 1 via the backend.');
  } catch (error) {
    showProjectToast('Error', 'Failed to create scene.');
  }
}

export async function createTake(): Promise<void> {
  try {
    if (state.scenes.length === 0) throw new Error('No scene');
    const { RtiApiClient } = await import('../lib/api/rti');
    const api = new RtiApiClient(import.meta.env.VITE_API_BASE_URL || 'http://localhost:8080');
    const newTake = await api.createTake({
      scene_id: state.scenes[0].id,
      take_number: state.takes.length + 1,
      status: 'Queued',
      model: selectedModelName('takes')
    } as any);
    state.takes = [...state.takes, newTake];
    showProjectToast('Take queued', `A new take is queued using ${selectedModelName('takes')}.`);
  } catch (e) {
    showProjectToast('Error', 'Failed to create take.');
  }
}

export function toggleAssistant(): void {
  state.assistantOpen = !state.assistantOpen;
}
