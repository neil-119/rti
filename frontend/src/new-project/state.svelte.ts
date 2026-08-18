import { validSteps, suggestions, initialTeams } from './data.js';
import type { Step } from './data.js';
import type { CreatedProject, ResolvedThumbnail, Suggestion, Team } from './types.js';
import { goto } from '$app/navigation';
import { resolve } from '$app/paths';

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

export function initWizard(search: URLSearchParams): void {
  const isDemo = ['1', 'true', 'yes', 'on'].includes((search.get('demo') || '').toLowerCase());
  const startWithNoTeams = (search.get('teams') || '').toLowerCase() === 'empty';
  const requestedStep = (search.get('step') || 'basics').toLowerCase();

  const teams = startWithNoTeams ? [] : initialTeams.map((team) => ({ ...team }));
  const demoSelected = startWithNoTeams ? [] : teams.map((team) => team.id);

  state.step = (validSteps as readonly string[]).includes(requestedStep) ? (requestedStep as Step) : 'basics';
  state.maxReached = Math.max(0, (validSteps as readonly string[]).indexOf(requestedStep));
  state.projectName = isDemo ? 'Eclipse Protocol' : '';
  state.description = isDemo
    ? 'A sci-fi thriller set in a world where humanity fights to survive beneath a dying sun.'
    : '';
  state.teams = teams;
  state.selectedTeamIds = isDemo ? demoSelected : [];
  state.ownerTeamId = isDemo && demoSelected.length ? demoSelected[0] : null;
  state.thumbnailMode = isDemo ? 'upload' : 'auto';
  state.selectedSuggestion = isDemo ? 0 : null;
  state.uploadedDataUrl = null;
  state.uploadedName = '';
  state.modalOpen = false;
  state.newTeamName = '';
  state.newTeamDescription = '';
  state.newTeamIcon = 'star';
  state.createdProject = null;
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
  return { ...generated, label: 'Generated from project details', kind: 'Automatic' };
}

export function dashboardImagePath(thumb: ResolvedThumbnail): string {
  if (thumb.src.startsWith('data:')) return thumb.src;
  const file = thumb.src.split('/').pop() || '';
  const mapped: Record<string, string> = {
    'realms-collide.png': 'hero-realms.png',
    'realms-collide.webp': 'hero-realms.png',
    'scifi-city.png': 'scifi-city.png',
    'scifi-city.webp': 'scifi-city.png',
    'fantasy-dragon.png': 'fantasy-dragon.png',
    'fantasy-dragon.webp': 'fantasy-dragon.png',
    'adventure-beast.png': 'adventure-beast.png',
    'adventure-beast.webp': 'adventure-beast.png',
  };
  return `/assets/${mapped[file] || 'hero-realms.png'}`;
}

export function saveProjectForDashboard(): CreatedProject {
  const thumb = resolvedThumbnail();
  const selectedTeams = state.teams.filter((team) => state.selectedTeamIds.includes(team.id));
  const project: CreatedProject = {
    id: `project-${Date.now().toString(36)}`,
    title: state.projectName.trim() || 'Untitled project',
    description: state.description.trim(),
    type: 'Project',
    updated: 'Created just now',
    meta: `${selectedTeams.length} team${selectedTeams.length === 1 ? '' : 's'}`,
    progress: 0,
    image: dashboardImagePath(thumb),
    position: thumb.position || '50% 50%',
    teamIds: [...state.selectedTeamIds],
    ownerTeamId: state.ownerTeamId,
    createdAt: new Date().toISOString(),
  };
  let projects: CreatedProject[] = [];
  try {
    const parsed = JSON.parse(localStorage.getItem('rti.projects') || '[]');
    if (Array.isArray(parsed)) projects = parsed;
    localStorage.setItem('rti.projects', JSON.stringify([project, ...projects].slice(0, 12)));
  } catch {
    project.image = '/assets/hero-realms.png';
    try {
      localStorage.setItem('rti.projects', JSON.stringify([project]));
    } catch {
      /* ignore storage failures */
    }
  }
  state.createdProject = project;
  return project;
}

export function slugify(value: string): string {
  return (
    String(value)
      .toLowerCase()
      .trim()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/(^-|-$)/g, '') || `team-${Date.now()}`
  );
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
  state.newTeamIcon = 'star';
}

export function closeTeamModal(): void {
  state.modalOpen = false;
}

export function createTeam(): void {
  const name = state.newTeamName.trim();
  if (!name) return;

  let id = slugify(name);
  let suffix = 2;
  while (state.teams.some((team) => team.id === id)) {
    id = `${slugify(name)}-${suffix}`;
    suffix += 1;
  }

  const team: Team = {
    id,
    name,
    description: state.newTeamDescription.trim() || 'Project collaborator',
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
}

export function toggleTeam(teamId: string, selected: boolean): void {
  if (selected) {
    if (!state.selectedTeamIds.includes(teamId)) state.selectedTeamIds.push(teamId);
    if (!state.ownerTeamId) state.ownerTeamId = teamId;
  } else {
    state.selectedTeamIds = state.selectedTeamIds.filter((id) => id !== teamId);
    if (state.ownerTeamId === teamId) state.ownerTeamId = state.selectedTeamIds[0] || null;
  }
}

export function setOwner(teamId: string): void {
  if (!state.selectedTeamIds.includes(teamId)) state.selectedTeamIds.push(teamId);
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
