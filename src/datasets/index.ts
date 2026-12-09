/**
 * BrowserGNN by Dr. Lee
 * Dataset Loaders
 *
 * Provides loaders for common GNN benchmark datasets.
 * Includes both synthetic versions for quick testing and
 * fetch functions for loading real datasets.
 */

export { Planetoid, CoraDataset, CiteseerDataset, PubMedDataset } from './planetoid';
export { KarateClub } from './karate';
export type { DatasetInfo, CitationNetworkData } from './planetoid';
