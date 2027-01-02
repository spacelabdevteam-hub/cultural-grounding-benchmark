"""Negative-control model for software validation only, never a real LLM score."""
from pathlib import Path

from lighteval.models.abstract_model import LightevalModel, ModelConfig
from lighteval.models.model_output import ModelResponse
from lighteval.utils.cache_management import SampleCache


class ScriptedInvalidResponse(LightevalModel):
    def __init__(self, config):
        if config.cache_dir == ModelConfig.model_fields["cache_dir"].default:
            config.cache_dir = str(Path(__file__).resolve().parents[1] / "results" / ".scripted-cache")
        self.config = config
        self._cache = SampleCache(config)
        self.seen = 0

    @property
    def tokenizer(self):
        raise AssertionError("The scripted test must not load a tokenizer or model.")

    @property
    def add_special_tokens(self):
        return False

    @property
    def max_length(self):
        return 12288

    def greedy_until(self, docs):
        self.seen += len(docs)
        # Deliberately invalid output exercises the error taxonomy through the entire pipeline.
        return [ModelResponse(input=doc.query, text=["invalid scripted test response"]) for doc in docs]

    def loglikelihood(self, docs):
        raise NotImplementedError

    def loglikelihood_rolling(self, docs):
        raise NotImplementedError