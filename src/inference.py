"""Hugging Face Qwen3.5 generation, adapted from the NLP1 tutorial.

Loading and model inference require a GPU and a recent Transformers version.
The model is downloaded to the Hugging Face cache, never to the Git repo.
"""
from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Decoding:
    strategy: str = "greedy"
    temperature: float = 0.7
    top_p: float = 0.9
    max_new_tokens: int = 12
    seed: int = 42


class Qwen35Generator:
    def __init__(self, model_id: str, device: str = "cuda"):
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        if not model_id.startswith("Qwen/Qwen3.5-"):
            raise ValueError("Task 1 runner supports official Qwen3.5 models only")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable: launch this command inside a Snellius GPU job")
        self.torch = torch
        self.model_id = model_id
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.tokenizer = self.processor.tokenizer
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.model = AutoModelForMultimodalLM.from_pretrained(
            model_id, dtype=dtype, low_cpu_mem_usage=True).to(device)
        self.model.eval()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def generate_batch(self, conversations: list[list[dict]], config: Decoding) -> tuple[list[str], float]:
        import torch
        if config.strategy not in ("greedy", "sampling"):
            raise ValueError("strategy must be greedy or sampling")
        if config.strategy == "sampling" and config.temperature <= 0:
            raise ValueError("sampling needs temperature > 0")
        if config.strategy == "sampling":
            torch.manual_seed(config.seed)
            if self.device == "cuda":
                torch.cuda.manual_seed_all(config.seed)
        # Qwen3.5 official processor also supports text-only chat messages.
        inputs = self.processor.apply_chat_template(
            conversations, add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors="pt",
            padding=True, enable_thinking=False,
        )
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        gen_kwargs = dict(max_new_tokens=config.max_new_tokens, do_sample=(config.strategy == "sampling"),
                          pad_token_id=self.tokenizer.pad_token_id)
        if config.strategy == "sampling":
            gen_kwargs.update(temperature=config.temperature, top_p=config.top_p)
        if self.device == "cuda":
            torch.cuda.synchronize()
        start = time.monotonic()
        with torch.inference_mode():
            ids = self.model.generate(**inputs, **gen_kwargs)
        if self.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        # Decoder-only generation: the appended continuation begins after the padded prompt.
        prompt_width = inputs["input_ids"].shape[1]
        completions = self.tokenizer.batch_decode(ids[:, prompt_width:], skip_special_tokens=True)
        return [s.strip() for s in completions], elapsed

    def peak_vram_gib(self):
        if self.device != "cuda":
            return None
        return round(self.torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
