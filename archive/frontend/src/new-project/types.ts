export interface Suggestion {
  title: string;
  src: string;
  position: string;
}

export interface Team {
  id: string;
  name: string;
  description: string;
  icon: string;
}

export interface ResolvedThumbnail {
  src: string;
  position: string;
  label: string;
  kind: 'Uploaded' | 'Selected' | 'Automatic';
}

export interface CreatedProject {
  id: string;
  title: string;
  description: string;
  type: string;
  updated: string;
  meta: string;
  progress: number;
  image: string;
  position: string;
  teamIds: string[];
  ownerTeamId: string | null;
  createdAt: string;
}
