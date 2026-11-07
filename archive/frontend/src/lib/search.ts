/**
 * Normalizes text for search by lowercasing and replacing non-alphanumeric symbols with spaces.
 */
export function normalizeSearchText(text: string): string {
  return (text || '').toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
}

export interface SearchMatchResult {
  matched: boolean;
  score: number;
}

/**
 * Calculates a match score for ranking: higher score = stronger match.
 */
export function scoreIntelligentMatch(target: string, query: string): SearchMatchResult {
  if (!query || !query.trim()) return { matched: true, score: 0 };
  if (!target) return { matched: false, score: 0 };

  const rawTarget = target.toLowerCase();
  const rawQuery = query.toLowerCase().trim();

  // 1. Exact match
  if (rawTarget === rawQuery) return { matched: true, score: 1000 };

  // 2. Prefix match
  if (rawTarget.startsWith(rawQuery)) return { matched: true, score: 800 };

  // 3. Substring match
  if (rawTarget.includes(rawQuery)) return { matched: true, score: 600 };

  // 4. Normalized space/symbol match
  const normTarget = normalizeSearchText(target);
  const normQuery = normalizeSearchText(query);
  if (normTarget === normQuery) return { matched: true, score: 500 };
  if (normTarget.includes(normQuery)) return { matched: true, score: 400 };

  // 5. Compact alphanumeric match (ignores all dots, hyphens, underscores)
  const compactTarget = rawTarget.replace(/[^a-z0-9]/g, '');
  const compactQuery = rawQuery.replace(/[^a-z0-9]/g, '');
  if (compactTarget && compactQuery && compactTarget.includes(compactQuery)) {
    return { matched: true, score: 300 };
  }

  // 6. Token match: all query words exist in target
  const tokens = normQuery.split(/\s+/).filter(Boolean);
  if (tokens.length > 0 && tokens.every((tok) => normTarget.includes(tok) || compactTarget.includes(tok))) {
    return { matched: true, score: 200 };
  }

  // 7. Fuzzy character sub-sequence in order
  if (compactQuery.length >= 2) {
    let qIdx = 0;
    for (let tIdx = 0; tIdx < compactTarget.length && qIdx < compactQuery.length; tIdx++) {
      if (compactTarget[tIdx] === compactQuery[qIdx]) {
        qIdx++;
      }
    }
    if (qIdx === compactQuery.length) return { matched: true, score: 100 };
  }

  return { matched: false, score: 0 };
}

/**
 * Intelligent search matcher supporting partial strings, symbols, tokens, and fuzzy matching.
 */
export function intelligentMatch(target: string, query: string): boolean {
  return scoreIntelligentMatch(target, query).matched;
}

export interface RunnerPartition<T> {
  runnerId: string;
  runnerName: string;
  fetchItems: () => Promise<T[]>;
}

export interface MappedSearchResult<T> {
  item: T;
  runnerId: string;
  runnerName: string;
  score: number;
}

/**
 * Distributed Map/Reduce search operation across multiple runner asset partitions.
 * Map: Filter and score items concurrently per runner partition.
 * Reduce: Flatten, deduplicate, and sort by relevance score descending.
 */
export async function distributedMapReduceSearch<T extends { id: string; name?: string }>(
  partitions: Array<RunnerPartition<T>>,
  query: string
): Promise<Array<MappedSearchResult<T>>> {
  if (!query || !query.trim()) return [];

  // Map step: parallel search computation on each runner partition
  const mapPromises = partitions.map(async (partition) => {
    try {
      const items = await partition.fetchItems();
      const mapped: Array<MappedSearchResult<T>> = [];
      for (const item of items) {
        const targetName = item.name || item.id;
        const res = scoreIntelligentMatch(targetName, query);
        if (res.matched) {
          mapped.push({
            item,
            runnerId: partition.runnerId,
            runnerName: partition.runnerName,
            score: res.score,
          });
        }
      }
      return mapped;
    } catch {
      return [];
    }
  });

  const mappedBatches = await Promise.all(mapPromises);

  // Reduce step: aggregate and sort globally by score descending
  const seen = new Set<string>();
  const reduced: Array<MappedSearchResult<T>> = [];

  for (const batch of mappedBatches) {
    for (const res of batch) {
      const key = `${res.runnerId}:${res.item.id}`;
      if (!seen.has(key)) {
        seen.add(key);
        reduced.push(res);
      }
    }
  }

  reduced.sort((a, b) => b.score - a.score);
  return reduced;
}
