import pandas as pd
import numpy as np

from tqdm import tqdm

from contextlib import nullcontext
import torch
from torch import nn
from transformers import (
    Trainer,
    TrainingArguments,
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainerCallback,
    default_data_collator,
)
from sklearn.metrics import average_precision_score

from typing import Optional, Literal


class train_config:
    def __init__(
        self,
        quantization=False,
        max_seq_length=512,
        num_train_epochs=3,
        runs=1,
        lr=1e-4,
        warmup_ratio=0.1,
        batch_size=8,
        device="cuda:0",
        profiler=False,
    ):
        self.quantization = quantization
        self.max_seq_length = max_seq_length
        self.num_train_epochs = num_train_epochs
        self.runs = runs
        self.lr = lr
        self.warmup_ratio = warmup_ratio
        self.per_device_train_batch_size = batch_size
        self.per_device_eval_batch_size = batch_size
        self.device = device
        self.profiler = profiler


## Define metric
def compute_metrics_twoLevels(eval_pred):
    # compute AUPRC, based on only two levels of Y
    predictions, labels = eval_pred
    probabilities = nn.functional.softmax(torch.FloatTensor(predictions), dim=-1)[:, 1]

    auprc = average_precision_score(y_true=labels, y_score=probabilities)

    return {"auprc": auprc}


# class train_config:
#     def __init__(self):
#         self.quantization: bool = False

# class RoBERTaModel:
#     def __init__(
#         self,
#         model_name: str,
#         y_Categories: list,
#         z_category: list,
#         toPredict: Literal["Target", "Source"],
#         batchSize: int = 8,
#         device: str = "cuda",
#         random_seed: int = 222,
#     ):
#         self.config = {}

#         globalconfig = train_config()
#         globalconfig.model_name = model_name
#         globalconfig.max_seq_length = 512
#         globalconfig.num_train_epochs = 3
#         globalconfig.runs = 1
#         globalconfig.lr = 1e-4
#         globalconfig.warmup_ratio = 0.1
#         globalconfig.per_device_train_batch_size = batchSize
#         globalconfig.per_device_eval_batch_size = batchSize
#         globalconfig.profiler = False
#         globalconfig.device = device

#         self.y_Categories = y_Categories
#         self.z_category = z_category

#         self.random_seed = random_seed

#         self.tokenizer = AutoTokenizer.from_pretrained(
#             globalconfig.model_name, use_fast=False
#         )

#         if toPredict == "Target":
#             label2id = {
#                 z: idx for idx, z in zip(range(len(y_Categories)), y_Categories)
#             }
#             id2label = {
#                 idx: z for idx, z in zip(range(len(y_Categories)), y_Categories)
#             }
#         elif toPredict == "Source":
#             label2id = {z: idx for idx, z in zip(range(len(z_category)), z_category)}
#             id2label = {idx: z for idx, z in zip(range(len(z_category)), z_category)}

#         ## Initialize model
#         torch.manual_seed(random_seed)
#         torch.cuda.manual_seed(random_seed)
#         torch.cuda.manual_seed_all(random_seed)

#         self.model = AutoModelForSequenceClassification.from_pretrained(
#             globalconfig.model_name,
#             num_labels=len(label2id),
#             id2label=id2label,
#             label2id=label2id,
#             use_safetensors=False,
#         )

#     def train(self, tokenized_train, tokenized_test, outputdir, save_model=False):

#         self.model.train()

#         ## Profiler

#         enable_profiler = self.globalconfig.profiler
#         output_dir = self.globalconfig.output_dir

#         config = {
#             "learning_rate": self.globalconfig.lr,
#             "num_train_epochs": self.globalconfig.num_train_epochs,
#             "gradient_accumulation_steps": 2,
#             "per_device_train_batch_size": self.globalconfig.per_device_train_batch_size,
#             "per_device_eval_batch_size": self.globalconfig.per_device_eval_batch_size,
#             "gradient_checkpointing": False,
#             "warmup_ratio": self.globalconfig.warmup_ratio,
#         }

#         # Set up profiler
#         if enable_profiler:
#             # wait, warmup, active, repeat = 1, 1, 2, 1
#             wait, warmup, active, repeat = 10, 10, 100, 1
#             total_steps = (wait + warmup + active) * (1 + repeat)
#             schedule = torch.profiler.schedule(
#                 wait=wait, warmup=warmup, active=active, repeat=repeat
#             )
#             profiler = torch.profiler.profile(
#                 schedule=schedule,
#                 on_trace_ready=torch.profiler.tensorboard_trace_handler(
#                     f"{output_dir}/logs/tensorboard"
#                 ),
#                 record_shapes=True,
#                 profile_memory=True,
#                 with_stack=True,
#             )

#             class ProfilerCallback(TrainerCallback):
#                 def __init__(self, profiler):
#                     self.profiler = profiler

#                 def on_step_end(self, *args, **kwargs):
#                     self.profiler.step()

#             profiler_callback = ProfilerCallback(profiler)
#         else:
#             profiler = nullcontext()

#         # Define training args
#         training_args = TrainingArguments(
#             output_dir=output_dir,
#             overwrite_output_dir=True,
#             logging_dir=f"{output_dir}/logs",
#             logging_strategy="steps",
#             logging_steps=10,
#             save_strategy="no",
#             optim="adamw_torch",
#             max_steps=total_steps if enable_profiler else -1,
#             **{k: v for k, v in config.items()},
#         )

#         with profiler:
#             # Create Trainer instance
#             trainer = Trainer(
#                 model=self.model,
#                 args=training_args,
#                 train_dataset=tokenized_train,
#                 eval_dataset=tokenized_test,
#                 data_collator=default_data_collator,
#                 tokenizer=self.tokenizer,
#                 compute_metrics=compute_metrics_twoLevels,
#                 callbacks=[profiler_callback] if enable_profiler else [],
#             )

#             # Start training
#             ret_train = trainer.train()
#             ret_eval = trainer.evaluate()

#         # save metrics
#         # ret = c
#         ret = {}
#         ret.update(ret_eval)
#         ret.update(ret_train.metrics)
#         trainer.save_metrics(split="all", metrics=ret)

#         ret_code = 1

#         if save_model:
#             self.model.save_pretrained(output_dir)

#     def save_task_vector(self):
#         return 1

#     def load_task_vector(self):
#         return 1

#     def predict(self):
#         return 1
