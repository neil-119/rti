import { describe, it, expect } from 'vitest';
import { intelligentMatch, normalizeSearchText } from './search';

describe('Intelligent Search', () => {
  it('normalizes text with symbols and separators', () => {
    expect(normalizeSearchText('hello_world_123.mov')).toBe('hello world 123 mov');
    expect(normalizeSearchText('take-01-scene-02.mp4')).toBe('take 01 scene 02 mp4');
  });

  it('matches partial strings and case-insensitivity', () => {
    expect(intelligentMatch('reaper2.jpg', 'reaper')).toBe(true);
    expect(intelligentMatch('reaper2.jpg', 'REAPER')).toBe(true);
    expect(intelligentMatch('reaper2.jpg', '2.jpg')).toBe(true);
  });

  it('matches symbol-separated words from space-separated query (user scenario)', () => {
    // "hello_world_123.mov" searched as "hello world"
    expect(intelligentMatch('hello_world_123.mov', 'hello world')).toBe(true);
    expect(intelligentMatch('hello-world-123.mov', 'hello world')).toBe(true);
    expect(intelligentMatch('hello.world.123.mov', 'hello world')).toBe(true);
    expect(intelligentMatch('hello_world_123.mov', 'world 123')).toBe(true);
    expect(intelligentMatch('hello_world_123.mov', 'helloworld')).toBe(true);
  });

  it('matches multi-token queries across filename parts', () => {
    expect(intelligentMatch('damaged_bmw_side_profile.png', 'bmw profile')).toBe(true);
    expect(intelligentMatch('damaged_bmw_side_profile.png', 'damaged profile')).toBe(true);
  });

  it('correctly rejects non-matching queries', () => {
    expect(intelligentMatch('reaper2.jpg', 'ferrari')).toBe(false);
    expect(intelligentMatch('hello_world_123.mov', 'goodbye')).toBe(false);
  });

  it('performs distributed map/reduce search across multiple runner partitions', async () => {
    const { distributedMapReduceSearch } = await import('./search');

    const partitions = [
      {
        runnerId: 'runner-1',
        runnerName: 'Desktop Rig 1',
        fetchItems: async () => [
          { id: 'intro_scene.mp4' },
          { id: 'background_music.mp3' },
          { id: 'hello_world_clip.mov' },
        ],
      },
      {
        runnerId: 'runner-2',
        runnerName: 'Desktop Rig 2',
        fetchItems: async () => [
          { id: 'hello_world_123.mov' },
          { id: 'outro_sequence.mov' },
        ],
      },
    ];

    const results = await distributedMapReduceSearch(partitions, 'hello world');
    expect(results.length).toBe(2);
    expect(results[0].item.id).toMatch(/hello_world/);
    expect(results[1].item.id).toMatch(/hello_world/);
    expect(results.map((r) => r.runnerId)).toEqual(expect.arrayContaining(['runner-1', 'runner-2']));
  });
});
