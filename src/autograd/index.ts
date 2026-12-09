/**
 * BrowserGNN by Dr. Lee
 * Autograd Module - Automatic Differentiation for Training
 */

export { Variable, type BackwardFn, type GradNode } from './variable';
export {
  crossEntropyLoss,
  mseLoss,
  binaryCrossEntropyLoss,
  nllLoss,
  l1Loss,
  smoothL1Loss,
  contrastiveLoss,
  tripletMarginLoss,
  infoNCELoss,
} from './loss';
export {
  Optimizer,
  SGD,
  Adam,
  Adagrad,
  RMSprop,
  LRScheduler,
  StepLR,
  ExponentialLR,
  CosineAnnealingLR,
  type ParamGroup,
} from './optim';
export {
  Trainer,
  GNNModel,
  type TrainerConfig,
  type TrainingMetrics,
  type TrainableLayer,
} from './trainer';
