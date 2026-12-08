#!/bin/bash
# A4 vLLM 실패 원인 확인 (읽기만, 설치 안 함). CPU 1.
E=$AFF_ROOT/miniconda3/envs
for env in vllmq35 qwen35; do
  $E/$env/bin/python - <<PY
import importlib.metadata as m
print("ENV $env", "transformers", m.version("transformers"), "vllm", (m.version("vllm") if "$env"=="vllmq35" else "-"))
if "$env" == "vllmq35":
    print("VLLM_REQ", [r for r in (m.requires("vllm") or []) if r.lower().startswith(("transformers", "tokenizers", "huggingface"))])
from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES as C
print("HAS qwen3_5", "qwen3_5" in C)
PY
done
S=$E/vllmq35/lib/python3.12/site-packages
echo "--- transformers validate_inputs"; grep -n "def validate_inputs" -A 30 $S/transformers/processing_utils.py | grep -n -E "image_pad|tokens in the text|raise|def " | head -12
echo "--- vllm call_hf_processor"; sed -n 255,300p $S/vllm/multimodal/processing/context.py
echo "--- vllm text_only"; sed -n 1140,1195p $S/vllm/multimodal/processing/processor.py
echo "--- pip index"; timeout 60 $E/vllmq35/bin/pip index versions transformers 2>&1 | head -3
