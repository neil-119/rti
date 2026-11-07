import { validSteps, suggestions } from './data.js';
import type { Step } from './data.js';
import type { CreatedProject, ResolvedThumbnail, Suggestion, Team } from './types.js';
import { goto } from '$app/navigation';
import { resolve } from '$app/paths';
import { createRtiApiClient } from '$lib/api/rti';

let initGeneration = 0;

export interface WizardToast {
  id: number;
  title: string;
  message: string;
  kind: 'success' | 'error';
}

let nextToastId = 0;
export const toasts = $state<WizardToast[]>([]);

export const state = $state({
  step: 'basics' as Step,
  maxReached: 0,
  projectName: '',
  description: '',
  teams: [] as Team[],
  teamsLoading: false,
  selectedTeamIds: [] as string[],
  ownerTeamId: null as string | null,
  thumbnailMode: 'auto' as 'upload' | 'auto',
  selectedSuggestion: null as number | null,
  uploadedDataUrl: null as string | null,
  uploadedName: '',
  modalOpen: false,
  newTeamName: '',
  newTeamDescription: '',
  newTeamIcon: 'star',
  createdProject: null as CreatedProject | null,
});

export async function initWizard(search: URLSearchParams): Promise<void> {
  const generation = ++initGeneration;
  const isDemo = ['1', 'true', 'yes', 'on'].includes((search.get('demo') || '').toLowerCase());
  const requestedStep = (search.get('step') || 'basics').toLowerCase();

  state.step = (validSteps as readonly string[]).includes(requestedStep) ? (requestedStep as Step) : 'basics';
  state.maxReached = Math.max(0, (validSteps as readonly string[]).indexOf(requestedStep));
  state.projectName = isDemo ? 'Eclipse Protocol' : '';
  state.description = isDemo
    ? 'A sci-fi thriller set in a world where humanity fights to survive beneath a dying sun.'
    : '';
  state.teams = [];
  state.teamsLoading = true;
  state.selectedTeamIds = [];
  state.ownerTeamId = null;
  state.thumbnailMode = isDemo ? 'upload' : 'auto';
  state.selectedSuggestion = isDemo ? 0 : null;
  state.uploadedDataUrl = null;
  state.uploadedName = '';
  state.modalOpen = false;
  state.newTeamName = '';
  state.newTeamDescription = '';
  state.newTeamIcon = 'users';
  state.createdProject = null;

  try {
    const teams = await createRtiApiClient().listTeams();
    if (generation !== initGeneration) return;
    state.teams = teams.map((team, index) => ({
      id: team.id,
      name: team.name,
      description: team.description || 'Project collaborator',
      icon: ['clapper', 'spark', 'shield', 'users'][index % 4],
    }));
    if (isDemo) {
      state.ownerTeamId = state.teams[0]?.id || null;
      state.selectedTeamIds = state.ownerTeamId ? [state.ownerTeamId] : [];
    }
  } catch (error) {
    if (generation === initGeneration) {
      showToast(
        'Teams could not be loaded',
        error instanceof Error ? error.message : 'Failed to load teams from RTI.',
        'error',
      );
    }
  } finally {
    if (generation === initGeneration) state.teamsLoading = false;
  }
}

export function basicsValid(): boolean {
  return state.projectName.trim().length > 0 && state.projectName.length <= 80 && state.description.length <= 300;
}

export function teamsValid(): boolean {
  return state.selectedTeamIds.length > 0 && (state.ownerTeamId !== null) && state.selectedTeamIds.includes(state.ownerTeamId);
}

export function hashString(value: string): number {
  let hash = 0;
  const input = value || 'RTI Project';
  for (let i = 0; i < input.length; i += 1) {
    hash = (hash << 5) - hash + input.charCodeAt(i);
    hash |= 0;
  }
  return Math.abs(hash);
}

function autoThumbnail(): Suggestion {
  const seed = `${state.projectName}|${state.description}`;
  return suggestions[hashString(seed) % suggestions.length];
}

export function resolvedThumbnail(): ResolvedThumbnail {
  if (state.thumbnailMode === 'upload') {
    if (state.uploadedDataUrl) {
      return {
        src: state.uploadedDataUrl,
        position: 'center',
        label: state.uploadedName || 'Uploaded image',
        kind: 'Uploaded',
      };
    }
    if (state.selectedSuggestion !== null) {
      const suggestion = suggestions[state.selectedSuggestion];
      return { ...suggestion, label: suggestion.title, kind: 'Selected' };
    }
  }
  const generated = autoThumbnail();
  return { ...generated, label: 'Deterministic bundled preview', kind: 'Automatic' };
}

export function setStep(step: Step, replace = false): void {
  if (!(validSteps as readonly string[]).includes(step)) return;
  state.step = step;
  const index = (validSteps as readonly string[]).indexOf(step);
  state.maxReached = Math.max(state.maxReached, Math.min(index, 3));

  const nextParams = new URLSearchParams(window.location.search);
  nextParams.set('step', step);
  const url = `${window.location.pathname}?${nextParams.toString()}`;
  if (replace) window.history.replaceState({}, '', url);
  else window.history.pushState({}, '', url);
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

export function showToast(title: string, message: string, kind: 'success' | 'error' = 'success'): void {
  const id = nextToastId++;
  toasts.push({ id, title, message, kind });
  window.setTimeout(() => {
    const index = toasts.findIndex((t) => t.id === id);
    if (index !== -1) toasts.splice(index, 1);
  }, 3600);
}

export function openTeamModal(): void {
  state.modalOpen = true;
  state.newTeamName = '';
  state.newTeamDescription = '';
  state.newTeamIcon = 'users';
}

export function closeTeamModal(): void {
  state.modalOpen = false;
}

export async function createTeam(): Promise<boolean> {
  const name = state.newTeamName.trim();
  if (!name) return false;

  try {
    const created = await createRtiApiClient().createTeam({
      name,
      description: state.newTeamDescription.trim() || undefined,
    });
    const team: Team = {
      id: created.id,
      name: created.name,
      description: created.description || 'Project collaborator',
      icon: state.newTeamIcon,
    };
    state.teams.push(team);
    state.selectedTeamIds.push(team.id);
    if (!state.ownerTeamId) state.ownerTeamId = team.id;
    state.modalOpen = false;
    showToast(
      'Team created',
      `${team.name} was added to the project${state.ownerTeamId === team.id ? ' and set as owner' : ''}.`,
    );
    return true;
  } catch (error) {
    showToast(
      'Team creation failed',
      error instanceof Error ? error.message : 'RTI could not create the team.',
      'error',
    );
    return false;
  }
}

export function toggleTeam(teamId: string, selected: boolean): void {
  if (selected) {
    state.selectedTeamIds = [teamId];
    state.ownerTeamId = teamId;
  } else {
    state.selectedTeamIds = [];
    state.ownerTeamId = null;
  }
}

export function setOwner(teamId: string): void {
  state.selectedTeamIds = [teamId];
  state.ownerTeamId = teamId;
}

export function handleFile(file: File | undefined): void {
  if (!file) return;
  const allowed = ['image/png', 'image/jpeg', 'image/webp'];
  if (!allowed.includes(file.type)) {
    showToast('Unsupported image', 'Choose a JPG, PNG, or WebP file.', 'error');
    return;
  }
  if (file.size > 5 * 1024 * 1024) {
    showToast('Image is too large', 'Choose an image smaller than 5 MB.', 'error');
    return;
  }

  const reader = new FileReader();
  reader.onload = () => {
    state.uploadedDataUrl = String(reader.result);
    state.uploadedName = file.name;
    state.selectedSuggestion = null;
    state.thumbnailMode = 'upload';
    showToast('Thumbnail uploaded', `${file.name} will be used for this project.`);
  };
  reader.onerror = () => showToast('Upload failed', 'The image could not be read. Try another file.', 'error');
  reader.readAsDataURL(file);
}

export function validateBasics(withError = false): boolean {
  const valid = basicsValid();
  if (!valid && withError) showToast('Project name is required', 'Give your project a name before continuing.', 'error');
  return valid;
}

export function validateTeams(withError = false): boolean {
  const valid = teamsValid();
  if (!valid && withError) {
    showToast('Team access is incomplete', 'Select at least one team and mark one selected team as the owner.', 'error');
  }
  return valid;
}

export function goToProjects(): void {
  goto(resolve('/'));
}
