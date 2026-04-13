## Using Trainer in This Toolkit
The `Trainer` initiates with a [`ProvenanceShiftDataset`](dataset.md) and a `TrainConfig`. 
The only calling method is `train()`, which starts a training based on the configuration.

### TrainConfig
The currently available params of `TrainConfig` include:

- `algorithm`: algorithm name to be trained (default to 'ERM')
- `model_id`: huggingface model ID (default to 'google-bert/bert-base-uncased')
- `hparams`: JSON-serialized hparams dict
- `dataset`: dataset to be trained
- `root`: path to dataset
- `steps`: number of training steps
- `output_dir`: output path
- `checkpoint_freq`: checkpoint and evaluate every N steps.
- `save_model_every_checkpoint`: save model weights in every checkpoint
- `skip_model_save`: skip saving model weights
- `hparams_seed`: seed for random hparams (0 means "default hparams")
- `trial_seed`: trial number (used for seeding split_dataset and random_hparams).
- `seed`: meta seed for everything else
- `es_criteria`: default to "IIDWorstAccuracy"
- `es_patience`: early stop patience. Default to 2.
- `algorithm_dict`: path to a pre-trained algorithm.
- `batch_size`: batch size for each provenance/domain
- `num_workers`: worker number for dataset processing
- `wandb`: use wand to log the training
- `train_size`: number/proportion of the train set. Default to 0.6
- `validation_size`: number/proportion of the validation set. Default to 0.2
- `test_size`: number/proportion of the test set. Default to 0.2
- `n_test_env`: number of test distributions under provenance shift. Default to 10
- `alpha_train`: sampling the train set to a distribution with $\alpha^{tr}$.
- `alpha_test`. sampling the test set to a distribution with $\alpha^{te}$.
- `pz`: sampling the dataset to a distribution with $P(Z)$.
- `py`: sampling the dataset to a distribution with $P(Y)$.

`TrainConfig` can take and store additional params which are not listed above, by inheriting from `Dict`. Initialize `TrainConfig` with additional params, which will be stored in the object.


### Trainer Output
The training results of each checkpoint will be stored in a `result.jsonl` in `output_path`. Each line in `result.jsonl` represents evaluation results of one checkpoint. Keys in each line include

- `args`: the dictionary Trainer config
- `epoch`: epoch at checkpointing 
- `step`: step at checkpointing 
- `loss`: averaged train loss between checkpoints
- `mem_gb`: peak GPU usage between checkpoints
- `step_time`: averaged time for each update step
- `{subset}_{metric}_{average method}`: metric of a subset using an averaged method (macro, micro, and worst) over provenances. For example, `train_f1_micro` represents the micro-averaged f1 score in the train set.
- `{subset}_{provenance}_{metric}`: metric of a specific provenance. For example, `train_1_acc` represents the accuracy score in provenance `1` in the train set, and `test_3_0_f1` represents the f1 score in provenance `0` in the third shifted test set.

Along with the result JSON, `Trainer` supplies files including `out.txt` recording logs, `err.txt` recording error logs, and `done` indicating the training has successfully completed.