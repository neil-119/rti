import type { LocalAsset, ModelDescriptor, ModelKind, Scene, Take } from './types';

export const validStates = ['empty', 'season', 'pending', 'takes'];

export const modelCatalog: Record<ModelKind, ModelDescriptor[]> = {
  story: [
    { provider: 'RTI', modelId: 'auto-story', displayName: 'RTI Auto — Story', capabilityTags: ['Recommended', 'local-first'], readinessState: 'installed' },
    { provider: 'RTI', modelId: 'story-fast', displayName: 'Local Story 8B', runtimeRequirements: 'Fast · 8–10 GB VRAM', readinessState: 'installed' },
    { provider: 'RTI', modelId: 'story-quality', displayName: 'Local Story 14B', runtimeRequirements: 'Higher quality · 16+ GB VRAM', readinessState: 'not-installed' },
    { provider: 'Cloud', modelId: 'story-cloud', displayName: 'Premium Story', capabilityTags: ['Cloud credits'], readinessState: 'unsupported' },
  ],
  storyboard: [
    { provider: 'RTI', modelId: 'auto-board', displayName: 'RTI Auto — Storyboard', capabilityTags: ['Recommended', 'local-first'], readinessState: 'installed' },
    { provider: 'RTI', modelId: 'board-fast', displayName: 'Storyboard 8B', capabilityTags: ['Fast planning'], readinessState: 'installed' },
    { provider: 'RTI', modelId: 'board-quality', displayName: 'Storyboard 14B', capabilityTags: ['More detailed breakdowns'], readinessState: 'not-installed' },
    { provider: 'Cloud', modelId: 'board-cloud', displayName: 'Premium Storyboard', capabilityTags: ['Cloud credits'], readinessState: 'future-download' },
  ],
  video: [
    { provider: 'Wan', modelId: 'wan-2.1', displayName: 'Wan 2.1 Video (1.3B)', capabilityTags: ['SafeTensors', 'Native I2V', 'References', 'FP16/BF16'], readinessState: 'installed', runtimeRequirements: 'FP16 · 1.3B DiT + VAE', supportsFirstFrame: true, supportsReferences: true, recommendedFor: ['t2v', 'continuation', 'reference'] },
    { provider: 'Lightricks', modelId: 'ltx-video', displayName: 'LTX-Video (2B)', capabilityTags: ['SafeTensors', 'Fast 3D DiT', 'First-Frame I2V', 'References'], readinessState: 'installed', runtimeRequirements: 'BF16 · 2B DiT + Causal VAE', supportsFirstFrame: true, supportsReferences: true, recommendedFor: ['t2v', 'continuation', 'reference'] },
    { provider: 'MiniMax', modelId: 'minimax-h3', displayName: 'MiniMax H3 (Hailuo 3)', capabilityTags: ['SafeTensors', 'Cinematic DiT', 'Continuation', 'INT8/FP8/FP16'], readinessState: 'installed', runtimeRequirements: 'INT8 Quant · 19.5 GB VRAM', supportsFirstFrame: true, supportsReferences: false, recommendedFor: ['t2v', 'continuation'] },
    { provider: 'RTI', modelId: 'auto-video', displayName: 'RTI Auto — Video', capabilityTags: ['Auto-Intent Routing', 'Best compatible local recipe'], readinessState: 'installed', supportsFirstFrame: true, supportsReferences: true, recommendedFor: ['t2v', 'continuation', 'reference'] },
    { provider: 'RTI', modelId: 'video-fast', displayName: 'Local Video — Fast', capabilityTags: ['Lower latency'], readinessState: 'installed' },
    { provider: 'RTI', modelId: 'video-quality', displayName: 'Local Video — Quality', capabilityTags: ['Best local quality'], readinessState: 'future-download' },
    { provider: 'Cloud', modelId: 'video-cloud', displayName: 'Premium Video', capabilityTags: ['Cloud credits'], readinessState: 'unsupported' },
  ],
  transition: [
    { provider: 'RTI', modelId: 'auto-transition', displayName: 'RTI Auto — Transition', capabilityTags: ['Best compatible bridge model'], readinessState: 'installed' },
    { provider: 'RTI', modelId: 'transition-fast', displayName: 'Local Transition — Fast', capabilityTags: ['Quick bridge generation'], readinessState: 'installed' },
    { provider: 'RTI', modelId: 'transition-quality', displayName: 'Local Transition — Quality', capabilityTags: ['Smoother continuity'], readinessState: 'not-installed' },
    { provider: 'Cloud', modelId: 'transition-cloud', displayName: 'Premium Transition', capabilityTags: ['Cloud credits'], readinessState: 'unsupported' },
  ],
};

export const modelStateDefaults: Record<string, string> = {
  assistant: 'auto-story',
  ingest: 'auto-story',
  episode: 'auto-story',
  scenes: 'auto-board',
  takes: 'minimax-h3',
  sceneCreate: 'minimax-h3',
  transition: 'auto-transition',
};

export const scenes: Scene[] = [
  { id: 1, name: 'The Arrival', slug: 'INT. ORBITAL HAB — MORNING', desc: 'A lone operator wakes in a dim habitat module. Alarms blink softly. The station hums with quiet tension.', shots: 7, takes: 1, status: 'Pending', image: '/assets/scifi-city.png', pos: '46% 48%' },
  { id: 2, name: 'First Contact', slug: 'EXT. STATION EXTERIOR — CONTINUOUS', desc: "Pan across the station's solar arrays as a shadow grazes the hull. Distant flare from the eclipse.", shots: 6, takes: 3, status: 'Queued', image: '/assets/hero-realms.png', pos: '72% 52%' },
  { id: 3, name: 'The Discovery', slug: 'INT. COMMAND DECK — DAY', desc: 'Crew monitors indicate anomalies. The lead makes a call. Tension escalates.', shots: 8, takes: 2, status: 'Queued', image: '/assets/scifi-city.png', pos: '56% 72%' },
  { id: 4, name: 'Ruins at Dusk', slug: 'EXT. ECLIPSE VIEW — CONTINUOUS', desc: 'Totality. The world falls silent. A ring of fire crowns the darkened sky.', shots: 7, takes: 1, status: 'Pending', image: '/assets/hero-realms.png', pos: '35% 56%' },
];

export const takes: Take[] = [
  { id: 1, name: 'Wide Establishing', desc: 'Wide shot revealing the scale of the observatory ruins under a moody dusk sky.', duration: '00:08', res: '1080p', time: 'May 8, 2:36 PM', image: '/assets/hero-realms.png', pos: '28% 56%', status: 'Ready' },
  { id: 2, name: 'Two-Shot Entrance', desc: 'Mira and Kael walk through the broken archway into the ruins.', duration: '00:06', res: '1080p', time: 'May 8, 2:40 PM', image: '/assets/adventure-beast.png', pos: '53% 60%', status: 'Ready' },
  { id: 3, name: 'Mira Close-Up', desc: 'Mira scans the horizon, concerned as the eclipse light fades.', duration: '00:04', res: '1080p', time: 'May 8, 2:45 PM', image: '/assets/fantasy-dragon.png', pos: '18% 45%', status: 'Ready' },
  { id: 4, name: 'Kael Close-Up', desc: 'Kael listens to his device, picking up a faint signal.', duration: '00:04', res: '1080p', time: 'Generating', image: '/assets/scifi-city.png', pos: '63% 42%', status: 'Generating' },
  { id: 5, name: 'Detail — Ancient Inscription', desc: 'Close-up of an eroded inscription on stone.', duration: '00:05', res: '1080p', time: 'Queued', image: '/assets/adventure-beast.png', pos: '42% 42%', status: 'Queued' },
  { id: 6, name: 'Wide — Storm Approaching', desc: 'Wide shot as clouds gather on the horizon.', duration: '00:05', res: '1080p', time: 'Queued', image: '/assets/hero-realms.png', pos: '75% 49%', status: 'Queued' },
];

export const localAssets: LocalAsset[] = [
  { id: 'a1', name: 'Observatory establishing', image: '/assets/hero-realms.png', pos: '26% 58%', location: 'Studio Rig · Original' },
  { id: 'a2', name: 'Character reference', image: '/assets/fantasy-dragon.png', pos: '17% 46%', location: 'Studio Rig · Original' },
  { id: 'a3', name: 'Station exterior', image: '/assets/scifi-city.png', pos: '58% 52%', location: 'Render Node · Original' },
  { id: 'a4', name: 'Ruins plate', image: '/assets/adventure-beast.png', pos: '49% 58%', location: 'Studio Rig · Original' },
  { id: 'a5', name: 'Eclipse sky', image: '/assets/hero-realms.png', pos: '78% 35%', location: 'Render Node · Original' },
  { id: 'a6', name: 'Atmosphere plate', image: '/assets/scifi-city.png', pos: '34% 40%', location: 'Studio Rig · Original' },
];
