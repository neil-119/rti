import type { Suggestion } from './types';

export const validSteps = ['basics', 'teams', 'thumbnail', 'review', 'success'] as const;
export type Step = (typeof validSteps)[number];

export const suggestions: Suggestion[] = [
  { title: 'Solar Eclipse', src: '/assets/realms-collide.webp', position: '30% 50%' },
  { title: 'Citadel at Dusk', src: '/assets/scifi-city.webp', position: '54% 47%' },
  { title: 'Ember Dragon', src: '/assets/fantasy-dragon.webp', position: '52% 45%' },
  { title: 'Lost Expedition', src: '/assets/adventure-beast.webp', position: '52% 53%' },
];

export const stepMeta: { id: Step; label: string; detail: string }[] = [
  { id: 'basics', label: 'Basics', detail: 'Name and purpose' },
  { id: 'teams', label: 'Teams', detail: 'Access and owner' },
  { id: 'thumbnail', label: 'Thumbnail', detail: 'Optional artwork' },
  { id: 'review', label: 'Review', detail: 'Confirm details' },
];

export const iconChoices = ['star', 'spark', 'orbit', 'triangle', 'aperture'];
