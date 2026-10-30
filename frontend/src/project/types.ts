export type ProjectState = 'empty' | 'season' | 'pending' | 'takes';

export interface Scene {
  id: number;
  name: string;
  slug: string;
  desc: string;
  shots: number;
  takes: number;
  status: string;
  image: string;
  pos: string;
}

export interface Take {
  id: number;
  name: string;
  desc: string;
  duration: string;
  res: string;
  time: string;
  image: string;
  pos: string;
  status: string;
  references?: string[];
  first_frame?: string;
  continuation?: boolean;
}

export interface LocalAsset {
  id: string;
  name: string;
  image: string;
  pos: string;
  location: string;
  assetRef?: string;
}

export type ModelKind = 'story' | 'storyboard' | 'video' | 'transition';

export type ModelReadinessState = 'installed' | 'not-installed' | 'unsupported' | 'future-download';

export interface ModelDescriptor {
  provider: string;
  modelId: string;
  displayName: string;
  subtitle?: string;
  version?: string;
  capabilityTags?: string[];
  runtimeRequirements?: string;
  licenseStatus?: string;
  sizeEstimate?: string;
  readinessState: ModelReadinessState;
  supportsFirstFrame?: boolean;
  supportsReferences?: boolean;
  recommendedFor?: ('t2v' | 'continuation' | 'reference')[];
  tier?: 'prototyping' | 'production' | 'auto';
  limitations?: string;
}
