import { defaultCharacters, localAssets, modelCatalog, modelStateDefaults, validStates } from './data.js';
import type { ModelKind, ProjectState } from './types.js';
import { showProjectToast } from './toasts.svelte.ts';
import { replaceState } from '$app/navigation';
import { resolve } from '$app/paths';
import { SvelteSet } from 'svelte/reactivity';
import type { Character, CharacterAsset, CharacterAssetCreate, CharacterAssetUpdate, CharacterCreate, CharacterUpdate, Project, Season, Episode, Scene, Take } from '../lib/api/rti';
import { createRtiApiClient, RtiApiError } from '../lib/api/rti';

let projectLoadGeneration = 0;
let sceneLoadGeneration = 0;

export const state = $state({
  currentState: 'takes' as ProjectState,
  projectName: 'Eclipse Protocol',
  projectId: null as string | null,
  selectedSceneId: null as string | null,
  assistantOpen: true,
  selectedTake: null as string | null,
  promotedTake: null as string | null,
  promotedTakesByScene: {} as Record<string, string>,
  sequencePlayerOpen: false,
  renderingEpisode: false,
  continueFromPrevious: true,
  transition: 'Cross dissolve',
  sceneModal: null as null | 'assets' | 'scratch',
  assetSelection: new SvelteSet<string>(),
  characters: [...defaultCharacters] as Character[],
  selectedCharacterId: null as string | null,
  characterModalOpen: false,
  modelState: { ...modelStateDefaults },
  loading: false,
  error: null as string | null,
  project: null as Project | null,
  takeGenSettings: {
    characterId: null as string | null,
    attachedCharacterAssetIds: [] as string[],
    referenceText: null as string | null,
    enableVideo: false,
    enableSpeech: false,
    videoAmbientAudio: true,
    lipSync: true,
    speechSpeed: 1.0,
    duration: '0:05',
    res: '720p',
    aspectRatio: 'landscape' as 'landscape' | 'portrait',
    quality: 'production' as 'preview' | 'production',
    modelId: 'wan-2.1',
    quant: 'fp16',
    prompt: '',
    speechPrompt: '',
    voiceMode: 'preset' as 'preset' | 'design' | 'clone',
    voiceId: 'US_Stella',
    voiceDescription: '',
    referenceAudio: null as string | null,
    intentMode: 't2v' as 't2v' | 'continuation' | 'reference',
    selectedReferenceAssetId: null as string | null,
    selectedReferenceAssetIds: [] as string[],
    firstFrame: null as string | null,
    audio: true,
    audioDuration: 'match',
  },
  seasons: [] as Season[],
  episodes: [] as Episode[],
  scenes: [] as Scene[],
  takes: [] as Take[],
});

export interface CreateTakeOptions {
  customPrompt?: string;
  customSpeechPrompt?: string;
  duration?: string;
  res?: string;
  quality?: 'preview' | 'production';
  modelId?: string;
  quant?: string;
  intentMode?: 't2v' | 'continuation' | 'reference';
  firstFrame?: string | null;
  references?: string[];
  audio?: boolean;
  audioDuration?: string;
  enableVideo?: boolean;
  enableSpeech?: boolean;
  videoAmbientAudio?: boolean;
  voiceId?: string;
  voiceDescription?: string;
  referenceAudio?: string | null;
  speechSpeed?: number;
}

export function getPreviousScene(): Scene | null {
  if (!state.selectedSceneId || state.scenes.length <= 1) return null;
  const currIdx = state.scenes.findIndex((s) => s.id === state.selectedSceneId);
  if (currIdx > 0) {
    return state.scenes[currIdx - 1];
  }
  return null;
}

export function setTakeIntent(mode: 't2v' | 'continuation' | 'reference'): void {
  state.takeGenSettings.intentMode = mode;
  if (mode === 'continuation') {
    state.continueFromPrevious = true;
    if (state.takeGenSettings.modelId === 'auto-video' || !['wan-2.1', 'ltx-video', 'minimax-h3', 'minimax-h3-fastvideo'].includes(state.takeGenSettings.modelId)) {
      setTakeModel('wan-2.1');
      setTakeQuant('fp16');
    }
    const prevScene = getPreviousScene();
    if (prevScene) {
      showProjectToast('Scene Continuation Mode', `Continuing from Scene ${prevScene.number}: "${prevScene.name}". Model set to ${state.takeGenSettings.modelId.toUpperCase()}.`);
    } else {
      showProjectToast('Scene 1 Active', 'First scene in episode. Generating new opening sequence.');
    }
  } else if (mode === 'reference') {
    state.continueFromPrevious = false;
    if (!['wan-2.1', 'ltx-video', 'minimax-h3', 'minimax-h3-fast', 'minimax-h3-fastvideo'].includes(state.takeGenSettings.modelId)) {
      setTakeModel('wan-2.1');
      setTakeQuant('fp16');
    }
    showProjectToast('Reference Guidance Active', `Model routed to ${state.takeGenSettings.modelId.toUpperCase()} with visual cross-attention.`);
  } else {
    state.continueFromPrevious = false;
    showProjectToast('Fresh Scene Mode', 'Text-to-Video generation from description.');
  }
}

export function setTakeReference(assetId: string | null): void {
  if (!assetId) {
    state.takeGenSettings.selectedReferenceAssetId = null;
    state.takeGenSettings.selectedReferenceAssetIds = [];
    showProjectToast('Reference Cleared', 'All reference images removed.');
    return;
  }
  const current = state.takeGenSettings.selectedReferenceAssetIds || [];
  const idx = current.indexOf(assetId);
  if (idx >= 0) {
    // Deselect
    state.takeGenSettings.selectedReferenceAssetIds = current.filter((id) => id !== assetId);
    state.takeGenSettings.selectedReferenceAssetId = state.takeGenSettings.selectedReferenceAssetIds[0] || null;
    showProjectToast('Reference Removed', `Deselected ${assetId}.`);
  } else {
    // Select (up to 4 references)
    if (current.length >= 4) {
      showProjectToast('Maximum References', 'Up to 4 visual references supported simultaneously.');
      return;
    }
    const next = [...current, assetId];
    state.takeGenSettings.selectedReferenceAssetIds = next;
    state.takeGenSettings.selectedReferenceAssetId = next[0];
    const asset = localAssets.find((a) => a.id === assetId);
    const name = asset ? asset.name : assetId;
    showProjectToast('Reference Attached', `Added "${name}" (${next.length}/4 references).`);
  }
}

export async function addCustomReferenceAsset(file: File): Promise<string> {
  // Validate file size (max 10MB)
  if (file.size > 10 * 1024 * 1024) {
    showProjectToast('Upload Failed', 'Reference image exceeds 10MB limit.');
    throw new Error('Reference image exceeds 10MB limit.');
  }

  // Validate MIME type
  if (!file.type.startsWith('image/')) {
    showProjectToast('Upload Failed', 'Only image files are supported as visual references.');
    throw new Error('Only image files are supported.');
  }

  // Sanitize filename and create clean asset reference identifier (no data:, no traversal)
  const ext = file.name.split('.').pop()?.toLowerCase() || 'png';
  const cleanName = file.name.replace(/\.[^/.]+$/, '').replace(/[^a-zA-Z0-9_.-]/g, '_');
  const assetRef = `ref_${Date.now()}_${cleanName}.${ext}`;
  const id = `upload-${Date.now()}`;

  // Create lightweight browser object URL for instant UI preview
  const previewUrl = URL.createObjectURL(file);

  const newAsset = {
    id,
    name: file.name.replace(/\.[^/.]+$/, ''),
    image: previewUrl,
    assetRef,
    pos: '50% 50%',
    location: 'User Upload · Enclave Staged',
  };

  localAssets.unshift(newAsset);
  setTakeReference(id);
  showProjectToast('Image Uploaded', `Uploaded "${newAsset.name}" for reference conditioning.`);
  return id;
}

export function setTakeDuration(d: string): void {
  state.takeGenSettings.duration = d;
}

export function setTakeRes(r: string): void {
  state.takeGenSettings.res = r;
}

export function setTakeAspectRatio(ar: 'landscape' | 'portrait'): void {
  state.takeGenSettings.aspectRatio = ar;
  // Automatically adjust resolution identifier to preserve ratio
  const current = state.takeGenSettings.res;
  if (ar === 'portrait') {
    if (!current.includes('portrait')) {
      if (current.includes('360p')) state.takeGenSettings.res = '360p_portrait';
      else if (current.includes('480p')) state.takeGenSettings.res = '480p_portrait';
      else if (current.includes('1080p')) state.takeGenSettings.res = '1080p_portrait';
      else state.takeGenSettings.res = '720p_portrait';
    }
  } else {
    if (current.includes('portrait')) {
      if (current.includes('360p')) state.takeGenSettings.res = '360p';
      else if (current.includes('480p')) state.takeGenSettings.res = '480p';
      else if (current.includes('1080p')) state.takeGenSettings.res = '1080p';
      else state.takeGenSettings.res = '720p';
    }
  }
}

export function setTakeQuality(q: 'preview' | 'production'): void {
  state.takeGenSettings.quality = q;
}

export function setTakeModel(m: string): void {
  state.takeGenSettings.modelId = m;
  state.modelState.takes = m;
  // Set default quantization for chosen model
  if (m === 'ltx-video') {
    state.takeGenSettings.quant = 'bf16';
  } else if (m === 'wan-2.1') {
    state.takeGenSettings.quant = 'fp16';
  } else if (m === 'minimax-h3') {
    state.takeGenSettings.quant = 'int8';
  } else if (m === 'minimax-h3-fastvideo') {
    state.takeGenSettings.quant = 'int8';
  }
}

export function setTakeQuant(q: string): void {
  state.takeGenSettings.quant = q;
}

export function setTakePrompt(p: string): void {
  state.takeGenSettings.prompt = p;
}

export function setTakeEnableVideo(v: boolean): void {
  state.takeGenSettings.enableVideo = v;
}

export function setTakeEnableSpeech(s: boolean): void {
  state.takeGenSettings.enableSpeech = s;
}

export function setTakeVideoAmbientAudio(a: boolean): void {
  state.takeGenSettings.videoAmbientAudio = a;
}

export function setTakeLipSync(ls: boolean): void {
  state.takeGenSettings.lipSync = ls;
}

export function setTakeSpeechPrompt(sp: string): void {
  state.takeGenSettings.speechPrompt = sp;
}

export function setTakeVoiceMode(vm: 'preset' | 'design' | 'clone'): void {
  state.takeGenSettings.voiceMode = vm;
}

export function setTakeVoiceId(vid: string): void {
  state.takeGenSettings.voiceId = vid;
}

export function setTakeVoiceDescription(vd: string): void {
  state.takeGenSettings.voiceDescription = vd;
}

export function setTakeReferenceAudio(ra: string | null): void {
  state.takeGenSettings.referenceAudio = ra;
}

export function setTakeSpeechSpeed(speed: number): void {
  state.takeGenSettings.speechSpeed = speed;
}

export function setTakeAudio(a: boolean): void {
  state.takeGenSettings.audio = a;
}

export function setTakeAudioDuration(ad: string): void {
  state.takeGenSettings.audioDuration = ad;
}

export async function createTake(opts?: CreateTakeOptions | string): Promise<void> {
  const options: CreateTakeOptions = typeof opts === 'string' ? { customPrompt: opts } : (opts ?? {});
  try {
    const sceneId = state.selectedSceneId ?? state.scenes[0]?.id;
    if (!sceneId) throw new Error('No scene');
    const api = createRtiApiClient();

    const enableVideo = options.enableVideo !== undefined ? options.enableVideo : state.takeGenSettings.enableVideo;
    const enableSpeech = options.enableSpeech !== undefined ? options.enableSpeech : state.takeGenSettings.enableSpeech;

    if (!enableVideo && !enableSpeech) {
      throw new Error('Please select at least one modality (Video or Speech) to generate a take.');
    }

    const videoAmbientAudio = options.videoAmbientAudio !== undefined ? options.videoAmbientAudio : state.takeGenSettings.videoAmbientAudio;
    const targetModelId = enableVideo
      ? (options.modelId || state.takeGenSettings.modelId || state.modelState.takes || 'wan-2.1')
      : 'ming-3.0-tts-0.5b';

    const currentScene = state.scenes.find((s) => s.id === sceneId);
    const prompt = options.customPrompt !== undefined ? options.customPrompt : (state.takeGenSettings.prompt || currentScene?.description || 'Cinematic shot');
    const speechPrompt = options.customSpeechPrompt !== undefined ? options.customSpeechPrompt : state.takeGenSettings.speechPrompt;
    const voiceId = options.voiceId || state.takeGenSettings.voiceId;
    const voiceDescription = options.voiceDescription || state.takeGenSettings.voiceDescription;
    const referenceAudio = options.referenceAudio !== undefined ? options.referenceAudio : state.takeGenSettings.referenceAudio;
    const speechSpeed = options.speechSpeed !== undefined ? options.speechSpeed : (state.takeGenSettings.speechSpeed || 1.0);

    const duration = options.duration || state.takeGenSettings.duration || '0:05';
    const res = options.res || state.takeGenSettings.res || '720p';
    const quality = options.quality || state.takeGenSettings.quality || 'production';
    const quant = options.quant || state.takeGenSettings.quant || 'fp16';

    const intentMode = options.intentMode || state.takeGenSettings.intentMode || (state.continueFromPrevious ? 'continuation' : 't2v');
    let firstFrame = options.firstFrame ?? state.takeGenSettings.firstFrame;
    let references = options.references ?? [];

    if (intentMode === 'continuation') {
      const prevScene = getPreviousScene();
      if (prevScene) {
        firstFrame = firstFrame || prevScene.image || '/assets/scifi-city.png';
      }
    } else if (intentMode === 'reference') {
      const ids = state.takeGenSettings.selectedReferenceAssetIds?.length
        ? state.takeGenSettings.selectedReferenceAssetIds
        : (state.takeGenSettings.selectedReferenceAssetId ? [state.takeGenSettings.selectedReferenceAssetId] : []);
      if (ids.length > 0) {
        references = ids
          .map((id) => {
            const found = localAssets.find((a) => a.id === id);
            if (found) {
              return found.assetRef || found.image;
            }
            return id;
          })
          .filter((ref): ref is string => Boolean(ref) && !ref.startsWith('blob:') && !ref.startsWith('data:'));
      }
    }

    if (firstFrame && (firstFrame.startsWith('blob:') || firstFrame.startsWith('data:'))) {
      const found = localAssets.find((a) => a.image === firstFrame);
      if (found?.assetRef) {
        firstFrame = found.assetRef;
      }
    }

    const audio = videoAmbientAudio;
    const audioDuration = options.audioDuration || state.takeGenSettings.audioDuration || 'match';

    const newTake = await api.createTake({
      scene_id: sceneId,
      take_number: state.takes.length + 1,
      model_id: targetModelId,
      prompt: enableVideo ? prompt : undefined,
      duration,
      res,
      quality,
      quant,
      audio,
      audio_duration: audioDuration !== 'match' ? audioDuration : undefined,
      enable_video: enableVideo,
      enable_speech: enableSpeech,
      video_ambient_audio: videoAmbientAudio,
      speech_prompt: enableSpeech ? (speechPrompt || undefined) : undefined,
      voice_id: enableSpeech ? (voiceId || undefined) : undefined,
      voice_description: enableSpeech && state.takeGenSettings.voiceMode === 'design' ? (voiceDescription || undefined) : undefined,
      reference_audio: enableSpeech && state.takeGenSettings.voiceMode === 'clone' ? (referenceAudio || undefined) : undefined,
      lip_sync: enableVideo && enableSpeech ? state.takeGenSettings.lipSync : undefined,
      speed: enableSpeech && speechSpeed !== 1.0 ? speechSpeed : undefined,
      first_frame: firstFrame || undefined,
      references: references.length > 0 ? references : undefined,
      continuation: intentMode === 'continuation',
      character_id: state.takeGenSettings.characterId || undefined,
      character_asset_ids: state.takeGenSettings.attachedCharacterAssetIds.length > 0 ? state.takeGenSettings.attachedCharacterAssetIds : undefined,
      idempotency_key: crypto.randomUUID()
    });
    state.takes = [...state.takes, newTake];
    const qualityBadge = quality === 'preview' ? '⚡ PREVIEW' : '🎬 PRODUCTION';
    const speedBadge = enableSpeech && speechSpeed !== 1.0 ? ` (${speechSpeed}x Method 1 Tempo)` : '';
    const modalityBadge = enableVideo && enableSpeech
      ? ` · 🎬 Video + 🎙️ Speech${speedBadge}`
      : enableVideo
        ? ' · 🎬 Video Only'
        : ` · 🎙️ Speech Only${speedBadge}`;
    showProjectToast(
      `${qualityBadge} Take Queued`,
      `Queued Take ${newTake.take_number} (${duration}, ${res}${modalityBadge}) with ${targetModelId.toUpperCase()}.`,
    );

    // Poll for completion
    pollTakeStatus(newTake.id);
  } catch (e) {
    showProjectToast(
      e instanceof RtiApiError && e.status === 409 ? 'Active runner required' : 'Error',
      e instanceof RtiApiError && e.status === 409
        ? 'Register and connect a runner with this Firebase account before queueing a take.'
        : 'Failed to create take.',
    );
  }
}

export async function initProject(search: URLSearchParams, projectId: string): Promise<void> {
  const generation = ++projectLoadGeneration;
  const requested = (search.get('state') || search.get('view') || 'takes').toLowerCase();
  state.currentState = validStates.includes(requested) ? (requested as ProjectState) : 'takes';
  state.error = null;
  state.project = null;
  state.projectId = projectId;
  state.selectedSceneId = null;
  state.seasons = [];
  state.episodes = [];
  state.scenes = [];
  state.takes = [];
  state.selectedTake = null;
  state.promotedTake = null;
  state.loading = true;
  try {
    const api = createRtiApiClient();
    
    const project = await api.getProject(projectId);
    if (generation !== projectLoadGeneration) return;
    state.project = project;
    state.projectId = project.id;
    state.projectName = project.name;
    await loadCharacters(project.id);
    if (generation !== projectLoadGeneration) return;
      
      state.seasons = await api.listSeasons(project.id);
      if (generation !== projectLoadGeneration) return;
      if (state.seasons.length > 0) {
        state.episodes = await api.listEpisodes(state.seasons[0].id);
        if (generation !== projectLoadGeneration) return;
        if (state.episodes.length > 0) {
          state.scenes = await api.listScenes(state.episodes[0].id);
          if (generation !== projectLoadGeneration) return;
          if (state.scenes.length > 0) {
            state.selectedSceneId = state.scenes[0].id;
            state.takes = await api.listTakes(state.selectedSceneId);
            if (generation !== projectLoadGeneration) return;
            if (state.takes.length > 0) {
              state.selectedTake = state.takes[0].id;
              state.promotedTake = state.takes[0].id;
            }
          }
        }
      }
  } catch (err) {
    if (generation === projectLoadGeneration) {
      state.error = err instanceof Error ? err.message : 'Failed to load project';
    }
  } finally {
    if (generation === projectLoadGeneration) state.loading = false;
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
  showProjectToast(
    'Prototype preference updated',
    `${selectedModelName(id as keyof typeof state.modelState)} is a UI preview and is not sent to a runner yet.`,
  );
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
  if (!state.projectId) return;
  const next = new URLSearchParams(window.location.search);
  next.set('state', state.currentState);
  if (state.projectName !== 'Eclipse Protocol') next.set('project', state.projectName);
  replaceState(
    resolve(`/projects/[projectId]?${next.toString()}`, { projectId: state.projectId }),
    {},
  );
}

export function prototype(): void {
  showProjectToast('Prototype link', 'This destination will be connected in a later pass.');
}

export async function createSeason(): Promise<void> {
  try {
    if (!state.projectId) throw new Error('No project ID');
    const api = createRtiApiClient();
    const newSeason = await api.createSeason({
      project_id: state.projectId,
      name: `Season ${state.seasons.length + 1}`,
      number: state.seasons.length + 1
    });
    state.seasons = [...state.seasons, newSeason];
    setState('season');
    showProjectToast('Season created', `Season ${newSeason.number} is ready. Add your first episode when you are ready.`);
  } catch (e) {
    showProjectToast('Error', 'Failed to create season.');
  }
}

export async function createEpisode(): Promise<void> {
  try {
    if (state.seasons.length === 0) throw new Error('No season');
    const api = createRtiApiClient();
    const newEp = await api.createEpisode({
      season_id: state.seasons[0].id,
      name: `Episode ${state.episodes.length + 1}`,
      number: state.episodes.length + 1
    });
    state.episodes = [...state.episodes, newEp];
    setState('pending');
    showProjectToast('Episode created', `Episode ${newEp.number} is ready with a starter scene plan.`);
  } catch (e) {
    showProjectToast('Error', 'Failed to create episode.');
  }
}

export function selectTake(id: string): void {
  state.selectedTake = id;
}

export async function selectScene(id: string): Promise<void> {
  if (!state.scenes.some((scene) => scene.id === id)) return;
  const generation = ++sceneLoadGeneration;
  state.selectedSceneId = id;
  state.selectedTake = null;
  state.promotedTake = null;
  try {
    const takes = await createRtiApiClient().listTakes(id);
    if (generation !== sceneLoadGeneration || state.selectedSceneId !== id) return;
    state.takes = takes;
    state.selectedTake = state.takes[0]?.id ?? null;
    state.promotedTake = state.selectedTake;
    setState('takes');
  } catch (error) {
    if (generation !== sceneLoadGeneration || state.selectedSceneId !== id) return;
    showProjectToast(
      'Scene could not be loaded',
      error instanceof Error ? error.message : 'Failed to load scene takes.',
    );
  }
}

export function promote(): void {
  if (state.selectedTake) {
    state.promotedTake = state.selectedTake;
    if (state.selectedSceneId) {
      state.promotedTakesByScene[state.selectedSceneId] = state.selectedTake;
    }
    showProjectToast('Take promoted', `Take ${state.selectedTake} is now the scene's promoted take.`);
  }
}

export function openSequencePlayer(): void {
  state.sequencePlayerOpen = true;
}

export function closeSequencePlayer(): void {
  state.sequencePlayerOpen = false;
}

export async function triggerRenderEpisode(): Promise<void> {
  const currentEp = state.episodes[0];
  if (!currentEp) {
    showProjectToast('Render Failed', 'No active episode found.');
    return;
  }
  state.renderingEpisode = true;
  try {
    const api = createRtiApiClient();
    const sceneTakes = state.promotedTakesByScene;
    const res = await api.renderEpisode(currentEp.id, state.transition?.toLowerCase() || 'cut', sceneTakes);
    showProjectToast('🎬 Final Render Queued', `Rendering Episode ${currentEp.number} (${res.scenes_count} scenes) on runner.`);
    pollEpisodeRenderStatus(currentEp.id);
  } catch (err) {
    state.renderingEpisode = false;
    showProjectToast('Render Error', err instanceof Error ? err.message : 'Failed to queue final render.');
  }
}

async function pollEpisodeRenderStatus(episodeId: string): Promise<void> {
  const api = createRtiApiClient();
  for (let i = 0; i < 60; i++) {
    await new Promise((r) => setTimeout(r, 2000));
    try {
      const episodes = await api.listEpisodes();
      const updated = episodes.find((e) => e.id === episodeId);
      if (updated) {
        const idx = state.episodes.findIndex((e) => e.id === episodeId);
        if (idx !== -1) {
          state.episodes[idx] = updated;
        }
        if (updated.render_status === 'completed') {
          state.renderingEpisode = false;
          showProjectToast('✨ Episode Render Complete!', `Episode ${updated.number} final video is ready!`);
          break;
        } else if (updated.render_status === 'failed') {
          state.renderingEpisode = false;
          showProjectToast('Render Failed', `Episode ${updated.number} render failed.`);
          break;
        }
      }
    } catch {
      // transient poll error
    }
  }
  state.renderingEpisode = false;
}

export function toggleContinuity(): void {
  state.continueFromPrevious = !state.continueFromPrevious;
  if (state.continueFromPrevious) {
    setTakeIntent('continuation');
  } else {
    setTakeIntent('t2v');
  }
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
    const api = createRtiApiClient();
    
    const newScene = await api.createScene({
      episode_id: state.episodes[0].id,
      name: `Scene from assets`,
      number: state.scenes.length + 1
    });
    state.scenes = [...state.scenes, newScene];

    showProjectToast(
      'Scene metadata created',
      `${count} selected asset reference${count === 1 ? ' was' : 's were'} not attached because asset transfer is not implemented yet.`,
    );
  } catch (error) {
    showProjectToast('Error', 'Failed to create scene from assets.');
  }
}

export async function createScene(): Promise<void> {
  closeModal();
  try {
    if (state.episodes.length === 0) throw new Error('No episode');
    const api = createRtiApiClient();
    const newScene = await api.createScene({
      episode_id: state.episodes[0].id,
      name: `Scene ${state.scenes.length + 1}`,
      number: state.scenes.length + 1
    });
    state.scenes = [...state.scenes, newScene];
    showProjectToast('Scene created', 'A new scene was added to Episode 1 via the backend.');
  } catch (error) {
    showProjectToast('Error', 'Failed to create scene.');
  }
}

export async function updateSceneName(sceneId: string, newName: string): Promise<void> {
  const trimmed = newName.trim();
  if (!trimmed) return;
  try {
    const api = createRtiApiClient();
    const updated = await api.updateScene(sceneId, { name: trimmed });
    const idx = state.scenes.findIndex((s) => s.id === sceneId);
    if (idx !== -1) {
      state.scenes[idx] = { ...state.scenes[idx], name: updated.name };
    }
    showProjectToast('Scene Updated', `Scene renamed to "${trimmed}".`);
  } catch (error) {
    showProjectToast('Error', 'Failed to rename scene.');
  }
}


async function pollTakeStatus(takeId: string): Promise<void> {
  const api = createRtiApiClient();
  const startProjGen = projectLoadGeneration;
  const startSceneGen = sceneLoadGeneration;
  const startSceneId = state.selectedSceneId;
  for (let i = 0; i < 30; i++) {
    await new Promise((r) => setTimeout(r, 2000));
    if (
      projectLoadGeneration !== startProjGen ||
      sceneLoadGeneration !== startSceneGen ||
      state.selectedSceneId !== startSceneId
    ) {
      break;
    }
    try {
      const updated = await api.getTake(takeId);
      if (
        projectLoadGeneration !== startProjGen ||
        sceneLoadGeneration !== startSceneGen ||
        state.selectedSceneId !== startSceneId
      ) {
        break;
      }
      const idx = state.takes.findIndex((t) => t.id === takeId);
      if (idx !== -1) {
        state.takes[idx] = updated;
      }
      const st = (updated.status || '').toLowerCase();
      if (st === 'completed' || st === 'ready' || st === 'failed') {
        if (st === 'completed' || st === 'ready') {
          showProjectToast('✨ Generation Complete', `Take ${updated.take_number ?? takeId} is ready for playback!`);
        }
        break;
      }
    } catch {
      // transient error, retry
    }
  }
}

export function toggleAssistant(): void {
  state.assistantOpen = !state.assistantOpen;
}

export function toggleCharacterModal(open?: boolean): void {
  state.characterModalOpen = open !== undefined ? open : !state.characterModalOpen;
}

export async function loadCharacters(projectId?: string): Promise<void> {
  try {
    const api = createRtiApiClient();
    const fetched = await api.listCharacters(projectId);
    if (fetched && fetched.length > 0) {
      state.characters = fetched;
    } else {
      state.characters = [...defaultCharacters];
    }
  } catch {
    state.characters = [...defaultCharacters];
  }
}

export function selectTakeCharacter(characterId: string | null): void {
  state.selectedCharacterId = characterId;
  state.takeGenSettings.characterId = characterId;
  if (!characterId) {
    state.takeGenSettings.attachedCharacterAssetIds = [];
    showProjectToast('Character Cleared', 'Deselected character and removed character references.');
    return;
  }
  const char = state.characters.find((c) => c.id === characterId);
  if (!char) return;

  // Auto-attach default character assets
  const defaultImg = char.assets.find((a) => a.kind === 'image' && a.is_default) || char.assets.find((a) => a.kind === 'image');
  const defaultAudio = char.assets.find((a) => a.kind === 'audio' && a.is_default) || char.assets.find((a) => a.kind === 'audio');

  state.takeGenSettings.attachedCharacterAssetIds = [];
  if (defaultImg) {
    attachCharacterAssetToTake(char, defaultImg, false);
  }
  if (defaultAudio) {
    attachCharacterAssetToTake(char, defaultAudio, false);
  }

  showProjectToast('Character Selected', `Active character set to "${char.name}".`);
}

export function attachCharacterAssetToTake(char: Character, asset: CharacterAsset, showToast = true): void {
  if (!state.takeGenSettings.attachedCharacterAssetIds.includes(asset.id)) {
    state.takeGenSettings.attachedCharacterAssetIds = [...state.takeGenSettings.attachedCharacterAssetIds, asset.id];
  }
  state.takeGenSettings.characterId = char.id;
  state.selectedCharacterId = char.id;

  if (asset.kind === 'image') {
    state.takeGenSettings.intentMode = 'reference';
    state.takeGenSettings.enableVideo = true;
    if (!state.takeGenSettings.selectedReferenceAssetIds.includes(asset.url)) {
      if (state.takeGenSettings.selectedReferenceAssetIds.length >= 4) {
        state.takeGenSettings.selectedReferenceAssetIds = [
          ...state.takeGenSettings.selectedReferenceAssetIds.slice(1),
          asset.url,
        ];
      } else {
        state.takeGenSettings.selectedReferenceAssetIds = [
          ...state.takeGenSettings.selectedReferenceAssetIds,
          asset.url,
        ];
      }
      state.takeGenSettings.selectedReferenceAssetId = state.takeGenSettings.selectedReferenceAssetIds[0];
    }
    if (showToast) {
      showProjectToast('Reference Image Attached', `Attached "${asset.name}" (${asset.tags.map((t) => '#' + t).join(' ')}) from ${char.name}.`);
    }
  } else if (asset.kind === 'audio') {
    state.takeGenSettings.enableSpeech = true;
    state.takeGenSettings.voiceMode = 'clone';
    state.takeGenSettings.referenceAudio = asset.url;
    state.takeGenSettings.referenceText = asset.reference_text || null;
    if (asset.reference_text && !state.takeGenSettings.speechPrompt) {
      state.takeGenSettings.speechPrompt = asset.reference_text;
    }
    if (showToast) {
      showProjectToast('Reference Voice Attached', `Attached "${asset.name}" (${asset.tags.map((t) => '#' + t).join(' ')}) from ${char.name}.`);
    }
  }
}

export function detachCharacterAssetFromTake(assetId: string): void {
  state.takeGenSettings.attachedCharacterAssetIds = state.takeGenSettings.attachedCharacterAssetIds.filter((id) => id !== assetId);
  for (const c of state.characters) {
    const a = c.assets.find((item) => item.id === assetId);
    if (a) {
      if (a.kind === 'image') {
        state.takeGenSettings.selectedReferenceAssetIds = state.takeGenSettings.selectedReferenceAssetIds.filter((url) => url !== a.url);
        state.takeGenSettings.selectedReferenceAssetId = state.takeGenSettings.selectedReferenceAssetIds[0] || null;
      } else if (a.kind === 'audio' && state.takeGenSettings.referenceAudio === a.url) {
        state.takeGenSettings.referenceAudio = null;
        state.takeGenSettings.referenceText = null;
      }
      showProjectToast('Asset Detached', `Removed "${a.name}" from take.`);
      break;
    }
  }
}

export async function saveCharacter(data: CharacterCreate | CharacterUpdate, id?: string): Promise<Character> {
  const api = createRtiApiClient();
  let saved: Character;
  try {
    if (id) {
      saved = await api.updateCharacter(id, data as CharacterUpdate);
      state.characters = state.characters.map((c) => (c.id === id ? saved : c));
    } else {
      saved = await api.createCharacter(data as CharacterCreate);
      state.characters = [saved, ...state.characters];
    }
  } catch {
    if (id) {
      state.characters = state.characters.map((c) => (c.id === id ? { ...c, ...data } : c));
      saved = state.characters.find((c) => c.id === id)!;
    } else {
      saved = {
        id: `char-${Date.now()}`,
        name: (data as CharacterCreate).name,
        description: (data as CharacterCreate).description,
        avatar_url: (data as CharacterCreate).avatar_url,
        default_prompt_prefix: (data as CharacterCreate).default_prompt_prefix,
        assets: [],
        created_at: new Date().toISOString(),
      };
      state.characters = [saved, ...state.characters];
    }
  }
  showProjectToast('Character Saved', `Character "${saved.name}" updated.`);
  return saved;
}

export async function addAssetToCharacter(characterId: string, assetData: CharacterAssetCreate): Promise<Character> {
  const api = createRtiApiClient();
  try {
    const updated = await api.addCharacterAsset(characterId, assetData);
    state.characters = state.characters.map((c) => (c.id === characterId ? updated : c));
    showProjectToast('Asset Added', `Added "${assetData.name}" to character.`);
    return updated;
  } catch {
    const char = state.characters.find((c) => c.id === characterId);
    if (char) {
      const newAsset: CharacterAsset = {
        id: `asset-${Date.now()}`,
        ...assetData,
        created_at: new Date().toISOString(),
      };
      const updated: Character = {
        ...char,
        assets: [...char.assets, newAsset],
      };
      state.characters = state.characters.map((c) => (c.id === characterId ? updated : c));
      showProjectToast('Asset Added (Local)', `Added "${assetData.name}" to character.`);
      return updated;
    }
    throw new Error('Character not found');
  }
}

export async function deleteAssetFromCharacter(characterId: string, assetId: string): Promise<void> {
  const api = createRtiApiClient();
  try {
    const updated = await api.deleteCharacterAsset(characterId, assetId);
    state.characters = state.characters.map((c) => (c.id === characterId ? updated : c));
  } catch {
    const char = state.characters.find((c) => c.id === characterId);
    if (char) {
      const updated = {
        ...char,
        assets: char.assets.filter((a) => a.id !== assetId),
      };
      state.characters = state.characters.map((c) => (c.id === characterId ? updated : c));
    }
  }
  detachCharacterAssetFromTake(assetId);
  showProjectToast('Asset Removed', 'Removed asset from character.');
}
