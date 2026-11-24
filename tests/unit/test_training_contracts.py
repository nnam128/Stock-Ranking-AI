import pytest

from stock_ranking.training import BaseBatchSource, BaseValidator, TrainingConfig, ValidationResult


@pytest.mark.parametrize("kwargs", [
    {"max_epochs": 0}, {"max_epochs": True}, {"patience": -1},
    {"learning_rate": 0}, {"learning_rate": float("nan")},
    {"weight_decay": -0.1}, {"max_grad_norm": 0}, {"min_delta": float("inf")},
    {"encoder_warmup_epochs": -1}, {"encoder_warmup_epochs": True},
    {"encoder_warmup_epochs": 51}, {"freeze_encoders": 1},
    {"freeze_encoders": True, "encoder_warmup_epochs": 2},
])
def test_invalid_training_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        TrainingConfig(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"final_ndcg": float("nan")}, {"final_ndcg": float("inf")},
    {"final_ndcg": -0.1}, {"final_ndcg": 1.1},
    {"queries_used": 0}, {"top_k": True},
])
def test_validation_requires_finite_ndcg_and_usable_queries(kwargs):
    with pytest.raises(ValueError):
        ValidationResult(**({"final_ndcg": 0.5, "queries_used": 2, "top_k": 3} | kwargs))


@pytest.mark.parametrize("base", [BaseBatchSource, BaseValidator])
def test_adapters_are_abstract_until_teammate_implements_them(base):
    with pytest.raises(TypeError, match="abstract"):
        base()
