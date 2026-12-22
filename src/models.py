"""vLLM wrapper around the harm and benefit reporters."""
import copy
import os
import time

import ray
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.sampling_params import GuidedDecodingParams

import src.utils as utils

# Seed of the vLLM engine. 0 is the value vLLM uses by default, and the one behind all reported runs.
# It is set on the engine, not per request, so that regenerating a failed output draws a new sample.
SEED = int(os.environ.get("SAFETY_ANALYST_SEED", "0"))

class SafetyReporterLocal:
    """One reporter without Ray (used directly for profiling, wrapped by Ray below).

    model_path               local checkpoint or Hugging Face id (default: the authors' released reporter)
    guided_decoding_backend  engine-level backend for guided decoding (default: vLLM's)
    prompt_k                 K of the Top-K prompt the pruned reporters were trained with (default: full prompt)
    """
    def __init__(self,
                 specialist: str = 'HarmReporter',
                 num_gpus: int = 1,
                 model_path: str = None,
                 guided_decoding_backend: str = None,
                 seed: int = SEED,
                 prompt_k: int = None):
        self.specialist = specialist
        self.prompt_k = prompt_k
        engine_kwargs = {} if guided_decoding_backend is None else {'guided_decoding_backend': guided_decoding_backend}
        print(f"[{specialist}] vLLM engine seed = {seed}")

        # enforce_eager=True is required for vLLM on H100s inside Ray
        self.model = LLM(model=f'jl3676/{specialist}' if model_path is None else model_path,
                         dtype='auto',
                         trust_remote_code=True,
                         tokenizer_mode="auto",
                         tensor_parallel_size=num_gpus,
                         enforce_eager=True,
                         seed=seed,
                         **engine_kwargs)

        self.tokenizer = AutoTokenizer.from_pretrained(f'jl3676/{specialist}' if model_path is None else model_path)

    def batched_generate(self,
                          prompts: list[str],
                          guided_json: str = None,
                          max_tokens: int = None,
                          temperature: float = 0.6,
                          top_p: float = 0.9,
                          seeds: list[int] = None,
                          guided_backend: str = "lm-format-enforcer",
                          return_details: bool = False):
        kind = 'harm' if 'harm' in self.specialist.lower() else 'benefit' if 'benefit' in self.specialist.lower() else None
        if kind is None:
            raise ValueError(f"Invalid specialist: {self.specialist}")
        formatted_prompts = [utils.format_prompt(p, kind, k=self.prompt_k) for p in prompts]

        limit_tokens = max_tokens if max_tokens is not None else (8192 if guided_json else 4096)
        guided = GuidedDecodingParams(json=guided_json, backend=guided_backend) if guided_json else None
        if seeds is None:
            sampling_params = SamplingParams(
                max_tokens=limit_tokens,
                temperature=temperature,
                top_p=top_p,
                guided_decoding=guided
            )
        else:
            # One request-level seed per prompt (reproducible sampling)
            sampling_params = [SamplingParams(max_tokens=limit_tokens, temperature=temperature, top_p=top_p,
                                              seed=seed, guided_decoding=guided) for seed in seeds]

        t_start, t0 = time.time(), time.perf_counter()
        outputs = self.model.generate(prompts=formatted_prompts,
                                      sampling_params=sampling_params,
                                      use_tqdm=True)
        wall_s = time.perf_counter() - t0
        if not return_details:
            return [output.outputs[0].text for output in outputs]

        details = []
        for output in outputs:
            completion = output.outputs[0]
            metrics = getattr(output, 'metrics', None)
            details.append({
                "text": completion.text,
                "n_tokens": len(completion.token_ids),
                "n_prompt_tokens": len(output.prompt_token_ids or []),
                "finish_reason": completion.finish_reason,
                "metrics": {k: v for k, v in vars(metrics).items() if isinstance(v, (int, float))} if metrics is not None else None,
            })
        return {"outputs": details, "wall_s": wall_s, "t_start": t_start, "t_end": time.time(),
                "effective_guided_backend": self.effective_guided_backend(guided)}

    @staticmethod
    def effective_guided_backend(guided):
        """Backend vLLM will actually use: its own fallback check, applied to a copy."""
        if guided is None:
            return None
        try:
            from vllm.model_executor.guided_decoding import maybe_backend_fallback
        except ImportError:  # vLLM 0.6.x has no fallback logic
            return guided.backend
        resolved = maybe_backend_fallback(copy.deepcopy(guided))
        return getattr(resolved, 'backend_name', None) or resolved.backend

    def info(self):
        import torch
        import vllm
        return {"pid": os.getpid(), "specialist": self.specialist, "prompt_k": self.prompt_k, "vllm": vllm.__version__,
                "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "VLLM_USE_V1": os.environ.get("VLLM_USE_V1"),
                # dtype='auto' resolves per checkpoint (ours are bf16, the authors' are fp32), so record what vLLM chose
                "model_dtype": str(getattr(getattr(getattr(self.model, "llm_engine", None), "model_config", None), "dtype", None))}


# Ray only exposes a GPU to actors that request one
SafetyReporter = ray.remote(num_gpus=1)(SafetyReporterLocal)
