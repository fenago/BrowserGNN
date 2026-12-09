/**
 * BrowserGNN by Dr. Lee
 * Dataset Loaders
 *
 * - KarateClub: the real Zachary network, bundled.
 * - CoraDataset, CiteseerDataset, PubMedDataset: synthetic random graphs of a similar
 *   size, generated on the device. They are not the real citation networks.
 *
 * Nothing here uses the network.
 */

export { Planetoid, CoraDataset, CiteseerDataset, PubMedDataset } from './planetoid';
export { KarateClub } from './karate';
export type { DatasetInfo, CitationNetworkData } from './planetoid';
