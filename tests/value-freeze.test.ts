/**
 * Value test: Module.freeze() (0.6.0) together with the Trainer.
 *
 * A frozen layer's weights must be bit-for-bit unchanged after training, while the
 * other layer's weights change and the loss falls.
 */
import { describe, it, expect } from 'vitest';
import { GCNConv, ReLU, GNNModel, Trainer, Adam } from '../src';
import { karateGraph, KARATE_LABELS, KARATE_N } from './fixtures/karate';
import { lcg, seedParameters } from './value-helpers';

function build(freezeWhen: 'before' | 'after' | 'never') {
  const conv1 = new GCNConv({ inChannels: KARATE_N, outChannels: 8 });
  const conv2 = new GCNConv({ inChannels: 8, outChannels: 2 });
  seedParameters([conv1, conv2], lcg(11));
  if (freezeWhen === 'before') conv1.freeze();
  const model = new GNNModel().addLayer(conv1).addLayer(new ReLU()).addLayer(conv2);
  if (freezeWhen === 'after') conv1.freeze();
  return { conv1, conv2, model };
}

async function trainFor(model: GNNModel, epochs: number) {
  const trainer = new Trainer({
    optimizer: new Adam(model.getVariables(), { lr: 0.05 }), maxEpochs: epochs, patience: epochs,
  });
  const mask = new Array<boolean>(KARATE_N).fill(true);
  return trainer.train(model, karateGraph(), KARATE_LABELS, mask);
}

const weights = (l: GCNConv) => Array.from(l.namedParameters().get('weight')!.tensor.data);

describe('freeze() and the Trainer', () => {
  it('a layer frozen before it is added to the model keeps its exact weights; the other layer learns', async () => {
    const { conv1, conv2, model } = build('before');
    const w1 = weights(conv1);
    const w2 = weights(conv2);
    const history = await trainFor(model, 30);
    expect(weights(conv1)).toEqual(w1);
    expect(weights(conv2)).not.toEqual(w2);
    expect(history[history.length - 1]!.loss).toBeLessThan(0.95 * history[0]!.loss);
    expect(conv1.numTrainableParameters()).toBe(0);
    expect(conv1.numParameters()).toBe(KARATE_N * 8 + 8);
  });

  it('a layer frozen after it was added keeps its exact weights too', async () => {
    const { conv1, model } = build('after');
    const w1 = weights(conv1);
    await trainFor(model, 30);
    expect(weights(conv1)).toEqual(w1);
  });

  it('without freeze() the first layer does change (the check above is not vacuous)', async () => {
    const { conv1, model } = build('never');
    const w1 = weights(conv1);
    await trainFor(model, 30);
    expect(weights(conv1)).not.toEqual(w1);
  });
});
