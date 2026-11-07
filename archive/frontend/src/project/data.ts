import type { Character, LocalAsset, ModelDescriptor, ModelKind, Scene, Take } from './types';

export const validStates = ['empty', 'season', 'pending', 'takes'];

export const modelCatalog: Record<ModelKind, ModelDescriptor[]> = {
  story: [
    { provider: 'RTI', modelId: 'auto-story', displayName: 'RTI Auto — Story', subtitle: 'Auto-routes to the best reasoning model available based on active runner capacity.', capabilityTags: ['Recommended', 'local-first'], readinessState: 'installed', tier: 'auto' },
    { provider: 'RTI', modelId: 'story-fast', displayName: 'Local Story 8B', subtitle: 'Low-latency 8B LLM for snappy dialogue iterations and beat brainstorming.', runtimeRequirements: 'Fast · 8–10 GB VRAM', readinessState: 'installed', tier: 'prototyping' },
    { provider: 'RTI', modelId: 'story-quality', displayName: 'Local Story 14B', subtitle: 'Deep 14B model for nuanced story arcs, character subtext, and continuity.', runtimeRequirements: 'Higher quality · 16+ GB VRAM', readinessState: 'not-installed', tier: 'production' },
    { provider: 'Cloud', modelId: 'story-cloud', displayName: 'Premium Story', subtitle: 'Cloud-backed frontier model for complex multi-episode series bible generation.', capabilityTags: ['Cloud credits'], readinessState: 'unsupported', tier: 'production' },
  ],
  storyboard: [
    { provider: 'RTI', modelId: 'auto-board', displayName: 'RTI Auto — Storyboard', subtitle: 'Automatically pairs prompt parsing with storyboard layout generators.', capabilityTags: ['Recommended', 'local-first'], readinessState: 'installed', tier: 'auto' },
    { provider: 'RTI', modelId: 'board-fast', displayName: 'Storyboard 8B', subtitle: 'Instant 4-step storyboard draft generation for rapid scene planning.', capabilityTags: ['Fast planning'], readinessState: 'installed', tier: 'prototyping' },
    { provider: 'RTI', modelId: 'board-quality', displayName: 'Storyboard 14B', subtitle: 'High-resolution storyboard compositions with consistent lighting and framing.', capabilityTags: ['More detailed breakdowns'], readinessState: 'not-installed', tier: 'production' },
    { provider: 'Cloud', modelId: 'board-cloud', displayName: 'Premium Storyboard', subtitle: 'Premium cloud generation with multi-character consistency layers.', capabilityTags: ['Cloud credits'], readinessState: 'future-download', tier: 'production' },
  ],
  video: [
    { provider: 'RTI', modelId: 'auto-video', displayName: 'RTI Auto — Video Engine', subtitle: 'Automatically routes to the highest-quality model fittable in VRAM (falls back to fast draft if busy).', capabilityTags: ['Auto-Intent Routing', 'Best compatible local recipe'], readinessState: 'installed', supportsFirstFrame: true, supportsReferences: true, recommendedFor: ['t2v', 'continuation', 'reference'], tier: 'auto' },
    { provider: 'Wan', modelId: 'wan-2.1', displayName: 'Wan 2.1 — Fast Prototyping (1.3B)', subtitle: 'Fast generation (~60s), but Wan 2.1 1.3B often produces distorted videos or duplicate objects (useful for quick prototyping).', capabilityTags: ['SafeTensors', 'Fast Prototyping', '1.3B DiT'], readinessState: 'installed', runtimeRequirements: 'FP16 · 1.3B DiT + VAE · 8 GB VRAM', supportsFirstFrame: true, supportsReferences: true, recommendedFor: ['t2v', 'continuation', 'reference'], tier: 'prototyping' },
    { provider: 'Wan', modelId: 'wan-2.1-quality', displayName: 'Wan 2.1 — Studio Quality (14B)', subtitle: 'Full 14B parameter spatio-temporal attention for photorealistic motion, physical consistency, and object permanence.', capabilityTags: ['SafeTensors', 'Studio Quality', '14B DiT'], readinessState: 'installed', runtimeRequirements: 'FP8 / BF16 · 14B DiT + VAE · 24–32 GB VRAM (RTX 5090 optimal)', supportsFirstFrame: true, supportsReferences: true, recommendedFor: ['t2v', 'continuation', 'reference'], tier: 'production' },
    { provider: 'Lightricks', modelId: 'ltx-video-fast', displayName: 'LTX-Video — Rapid Motion Draft (2B)', subtitle: 'Sub-10s turnaround for rapid camera angle, blocking, and choreography iterations.', capabilityTags: ['SafeTensors', 'Fast 3D DiT', 'Rapid Draft'], readinessState: 'installed', runtimeRequirements: 'BF16 · 2B DiT · 10 GB VRAM', supportsFirstFrame: true, supportsReferences: true, recommendedFor: ['t2v', 'continuation', 'reference'], tier: 'prototyping' },
    { provider: 'Lightricks', modelId: 'ltx-video', displayName: 'LTX-Video — High-Fidelity Cinema (2B STG-A)', subtitle: 'Multi-block spatial-temporal guidance and FP32 causal VAE decode for crisp cinematic takes.', capabilityTags: ['SafeTensors', 'STG-A Guidance', 'FP32 VAE'], readinessState: 'installed', runtimeRequirements: 'BF16 · 2B DiT + Causal VAE · 16 GB VRAM', supportsFirstFrame: true, supportsReferences: true, recommendedFor: ['t2v', 'continuation', 'reference'], tier: 'production' },
    { provider: 'MiniMax', modelId: 'minimax-h3-fast', displayName: 'MiniMax H3 — Fast Draft (INT8 Pruned)', subtitle: 'Rapid 20-step Euler flow-matching for fast scene blocking and prompt verification.', capabilityTags: ['SafeTensors', 'Fast Draft', 'INT8 Pruned'], readinessState: 'installed', runtimeRequirements: 'INT8 Quant · 16 GB VRAM', supportsFirstFrame: true, supportsReferences: true, recommendedFor: ['t2v', 'continuation', 'reference'], tier: 'prototyping' },
    { provider: 'MiniMax', modelId: 'minimax-h3', displayName: 'MiniMax H3 — Studio Cinema (31.7 GB)', subtitle: 'Maximum parameter resolution for rich textures, cinematic lighting, and detailed character motion.', capabilityTags: ['SafeTensors', 'Studio Quality', 'INT8 ConvRot Unpruned'], readinessState: 'installed', runtimeRequirements: 'INT8 ConvRot Unpruned · 31.7 GB (RTX 5090 optimal)', supportsFirstFrame: true, supportsReferences: true, recommendedFor: ['t2v', 'continuation', 'reference'], tier: 'production' },
    { provider: 'FastVideo', modelId: 'minimax-h3-fastvideo', displayName: 'MiniMax H3 FastVideo (8-Step Distilled)', subtitle: 'Optimized 8-step DMD2 flow matching with Video Sparse Attention (VSA) for 5x faster generation and synchronized audio.', capabilityTags: ['SafeTensors', 'FastVideo', '8-Step DMD2', 'VSA Sparse Attention'], readinessState: 'installed', runtimeRequirements: 'INT8 / BF16 · 16–24 GB VRAM', supportsFirstFrame: true, supportsReferences: true, recommendedFor: ['t2v', 'continuation', 'reference'], tier: 'prototyping' },
    { provider: 'RTI', modelId: 'video-fast', displayName: 'Local Video — Fast', subtitle: 'Low-latency draft generation pipeline for rapid storyboard checks.', capabilityTags: ['Lower latency'], readinessState: 'installed', tier: 'prototyping' },
    { provider: 'RTI', modelId: 'video-quality', displayName: 'Local Video — Quality', subtitle: 'Highest-fidelity local diffusion pipeline with full multi-step guidance.', capabilityTags: ['Best local quality'], readinessState: 'future-download', tier: 'production' },
    { provider: 'Cloud', modelId: 'video-cloud', displayName: 'Premium Video', subtitle: 'Frontier cloud video generation pipeline for ultra-high-resolution rendering.', capabilityTags: ['Cloud credits'], readinessState: 'unsupported', tier: 'production' },
  ],
  transition: [
    { provider: 'RTI', modelId: 'auto-transition', displayName: 'RTI Auto — Transition', subtitle: 'Auto-computes latent morphing or scene bridge frames between takes.', capabilityTags: ['Best compatible bridge model'], readinessState: 'installed', tier: 'auto' },
    { provider: 'RTI', modelId: 'transition-fast', displayName: 'Local Transition — Fast', subtitle: 'Quick cut bridge generation with fast optical flow matching.', capabilityTags: ['Quick bridge generation'], readinessState: 'installed', tier: 'prototyping' },
    { provider: 'RTI', modelId: 'transition-quality', displayName: 'Local Transition — Quality', subtitle: 'Seamless cross-take cinematic continuity and motion smoothing.', capabilityTags: ['Smoother continuity'], readinessState: 'not-installed', tier: 'production' },
    { provider: 'Cloud', modelId: 'transition-cloud', displayName: 'Premium Transition', subtitle: 'Cloud neural inpainting for complex spatial camera perspective shifts.', capabilityTags: ['Cloud credits'], readinessState: 'unsupported', tier: 'production' },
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

export const defaultCharacters: Character[] = [
  {
    id: 'char-trump',
    name: 'Donald Trump',
    description: 'Cartoon 90s anime aesthetic, blonde hair, blue navy suit and red tie.',
    avatar_url: '/assets/trump_cartoon_pokemon_ref.png',
    default_prompt_prefix: 'Cartoon 90s anime style, Donald Trump in colourful anime aesthetic',
    assets: [
      {
        id: 'asset-trump-img-1',
        kind: 'image',
        name: 'Anime Pitch Stance',
        url: '/assets/trump_cartoon_pokemon_ref.png',
        tags: ['anime', 'action', 'suit', 'windup'],
        is_default: true,
      },
      {
        id: 'asset-trump-img-2',
        kind: 'image',
        name: 'Close-up Cel Portrait',
        url: '/assets/trump_cartoon_pokemon_ref.png',
        tags: ['anime', 'closeup', 'portrait', 'speaking'],
        is_default: false,
      },
      {
        id: 'asset-trump-audio-1',
        kind: 'audio',
        name: 'Pokemon Shout',
        url: '/assets/trump_pokemon_8s_audio.wav',
        tags: ['shout', 'battle', 'reference-speech'],
        reference_text: 'I choose you! Go!',
        is_default: true,
      },
      {
        id: 'asset-trump-audio-2',
        kind: 'audio',
        name: 'Presidential Statement',
        url: '/assets/trump_jayney_overwatch.wav',
        tags: ['calm', 'dialogue', 'speech'],
        reference_text: 'Jayney, Jayney, this is your President Trump talking.',
        is_default: false,
      },
    ],
  },
  {
    id: 'char-pikachu',
    name: 'Pikachu',
    description: 'Electric Pokémon, bright yellow fur, red cheek pouches, lightning bolt tail.',
    avatar_url: '/assets/adventure-beast.png',
    default_prompt_prefix: 'Cartoon 90s anime style, energetic anime Pikachu',
    assets: [
      {
        id: 'asset-pika-img-1',
        kind: 'image',
        name: 'Battle Jump Pose',
        url: '/assets/adventure-beast.png',
        tags: ['anime', 'action', 'electric', 'jump'],
        is_default: true,
      },
      {
        id: 'asset-pika-audio-1',
        kind: 'audio',
        name: 'Pikachu Battle Cry',
        url: '/assets/pikachu_cry.wav',
        tags: ['shout', 'battle', 'sound-effect'],
        reference_text: 'Pika-chuuu!',
        is_default: true,
      },
    ],
  },
  {
    id: 'char-mira',
    name: 'Mira (Astronaut)',
    description: 'Lead orbital surveyor in pressurized EVA flight suit.',
    avatar_url: '/assets/fantasy-dragon.png',
    default_prompt_prefix: 'Cinematic film still, Mira in orbital habitat suit',
    assets: [
      {
        id: 'asset-mira-img-1',
        kind: 'image',
        name: 'Observatory Survey Reference',
        url: '/assets/fantasy-dragon.png',
        tags: ['cinematic', 'portrait', 'eva-suit'],
        is_default: true,
      },
      {
        id: 'asset-mira-audio-1',
        kind: 'audio',
        name: 'Radio Check',
        url: '/assets/mira_radio.wav',
        tags: ['whisper', 'radio', 'dialogue'],
        reference_text: 'Command deck, do you read me? Picking up anomaly.',
        is_default: true,
      },
    ],
  },
];

