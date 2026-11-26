"""Prepare the US 47-feature loaders and save train-only preprocessing/targets.

python scripts/prepare_us47_dataset.py --smoke-test
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stock_ranking.data import load_ranking_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/data/us_47_h5.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/datasets/us_47_h5")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    data = load_ranking_data(args.config)
    data.save_artifacts(args.output_dir)
    print(data.summary.to_string(index=False), flush=True)
    batch = next(iter(data.loader("train")))
    batch.inputs.validate(data.model_config(), lookback=data.config.lookback)
    print("Temporal:", tuple(batch.inputs.temporal.shape), flush=True)
    print("Snapshot:", tuple(batch.inputs.snapshot.shape), flush=True)
    print("Tickers:", data.config.tickers, flush=True)
    print("Train volatility floor:", data.inference_config.volatility_floor, flush=True)
    if args.smoke_test:
        import torch
        from stock_ranking.losses import LossConfig, MultitaskLoss
        from stock_ranking.models import MultitaskRankingModel
        from stock_ranking.training import Trainer, TrainingConfig
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(data.config.seed)
            model = MultitaskRankingModel(data.model_config(
                temporal_hidden_size=8, cross_hidden_size=8, attention_heads=2,
                feedforward_size=16, fusion_hidden_size=8,
                head_hidden_sizes=((4,), (4,), (4,)), dropout=0.,
            ))
            trainer = Trainer(model, MultitaskLoss(LossConfig(top_k=data.config.top_k)),
                              TrainingConfig(max_epochs=1))
            report = trainer.train_epoch([batch])
        result = {"optimizer_steps": report.optimizer_steps, "total_loss": report.total_loss,
                  "max_gradient_norm": report.max_pre_clip_grad_norm,
                  "purpose": "one-batch data-contract check; not a trained experiment"}
        (args.output_dir / "smoke_test.json").write_text(json.dumps(result, indent=2)+"\n")
        print("Forward/backward check:", result, flush=True)
    print("Saved dataset artifacts to", args.output_dir, flush=True)


if __name__ == "__main__":
    main()
