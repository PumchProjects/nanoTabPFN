import argparse
import random
import time
from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
import schedulefree
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader

from nanoTabPFN.model import NanoTabPFNClassifier, NanoTabPFNModel


def set_randomness_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_default_device() -> str:
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


DATASETS = [
    train_test_split(
        *load_breast_cancer(return_X_y=True), test_size=0.5, random_state=0
    )
]


def evaluate(classifier: NanoTabPFNClassifier) -> dict[str, float]:
    scores = {'roc_auc': 0.0, 'acc': 0.0, 'balanced_acc': 0.0}
    for X_train, X_test, y_train, y_test in DATASETS:
        classifier.fit(X_train, y_train)
        probability = classifier.predict_proba(X_test)
        prediction = probability.argmax(axis=1)
        auc_probability = (
            probability[:, 1] if probability.shape[1] == 2 else probability
        )
        scores['roc_auc'] += float(
            roc_auc_score(y_test, auc_probability, multi_class='ovr')
        )
        scores['acc'] += float(accuracy_score(y_test, prediction))
        scores['balanced_acc'] += float(
            balanced_accuracy_score(y_test, prediction)
        )
    return {name: score / len(DATASETS) for name, score in scores.items()}


def train(
    model: NanoTabPFNModel,
    prior: DataLoader,
    lr: float = 1e-4,
    device: torch.device | str | None = None,
    steps_per_eval: int = 10,
    eval_func: Callable[[NanoTabPFNClassifier], dict[str, float]] | None = None,
) -> tuple[NanoTabPFNModel, list[tuple[float, dict[str, float]]]]:
    device = get_default_device() if device is None else device
    model.to(device)
    optimizer = schedulefree.AdamWScheduleFree(
        model.parameters(), lr=lr, weight_decay=0.0
    )
    criterion = nn.CrossEntropyLoss()
    model.train()
    optimizer.train()

    train_time = 0.0
    eval_history = []
    try:
        for step, full_data in enumerate(prior):
            started = time.time()
            split = full_data['train_test_split_index']
            data = (
                full_data['x'].to(device),
                full_data['y'][:, :split].to(device),
            )
            targets = full_data['y'][:, split:].reshape(-1).to(device, torch.long)
            output = model(data, train_test_split_index=split).view(
                -1, model.decoder.linear2.out_features
            )
            loss = criterion(output, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            train_time += time.time() - started

            if step % steps_per_eval != steps_per_eval - 1:
                continue
            if eval_func is None:
                print(f'time {train_time:7.1f}s | loss {loss.item():7.4f}')
                continue

            model.eval()
            optimizer.eval()
            scores = eval_func(NanoTabPFNClassifier(model, device))
            eval_history.append((train_time, scores))
            score_text = ' | '.join(
                f'{name} {score:7.4f}' for name, score in scores.items()
            )
            print(
                f'time {train_time:7.1f}s | loss {loss.item():7.4f} | {score_text}'
            )
            model.train()
            optimizer.train()
    except KeyboardInterrupt:
        pass

    optimizer.eval()
    model.eval()
    return model, eval_history


class PriorDumpDataLoader(DataLoader):
    def __init__(
        self,
        filename: str | Path,
        num_steps: int,
        batch_size: int,
        device: torch.device | str | None = None,
    ) -> None:
        self.filename = filename
        self.num_steps = num_steps
        self.batch_size = batch_size
        self.device = get_default_device() if device is None else device
        self.pointer = 0
        with h5py.File(self.filename, 'r') as file:
            self.max_num_classes = int(file['max_num_classes'][0])

    def __iter__(self):
        with h5py.File(self.filename, 'r') as file:
            for _ in range(self.num_steps):
                end = self.pointer + self.batch_size
                num_features = int(file['num_features'][self.pointer : end].max())
                num_rows = int(
                    file['num_datapoints'][self.pointer : end].max()
                )
                x = torch.from_numpy(
                    file['X'][self.pointer : end, :num_rows, :num_features]
                )
                y = torch.from_numpy(file['y'][self.pointer : end, :num_rows])
                split = int(file['single_eval_pos'][self.pointer : end][0])
                self.pointer += self.batch_size
                if self.pointer >= file['X'].shape[0]:
                    self.pointer = 0
                yield {
                    'x': x.to(self.device),
                    'y': y.to(self.device),
                    'train_test_split_index': split,
                }

    def __len__(self) -> int:
        return self.num_steps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--prior', type=Path, default=Path('300k_150x5_2.h5'))
    parser.add_argument('--output', type=Path, default=Path('model.pth'))
    parser.add_argument('--steps', type=int, default=2500)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=4e-3)
    parser.add_argument('--steps-per-eval', type=int, default=25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_randomness_seed(0)
    device = get_default_device()
    model = NanoTabPFNModel()
    prior = PriorDumpDataLoader(
        args.prior, args.steps, args.batch_size, device=device
    )
    model, _history = train(
        model,
        prior,
        lr=args.lr,
        device=device,
        steps_per_eval=args.steps_per_eval,
        eval_func=evaluate,
    )
    print('Final evaluation:')
    print(evaluate(NanoTabPFNClassifier(model, device)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output)
    print(f'Saved checkpoint to {args.output}')


if __name__ == '__main__':
    main()
