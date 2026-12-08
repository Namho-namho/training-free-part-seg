#!/bin/bash
# A4 vLLM: transformers 5.18.0 을 별도 폴더 ($P/a4/tf518, --no-deps) 에 깔고, vLLM 이 실패한 처리기 호출을 그대로 시험. 기존 환경 안 바꿈. CPU 1.
E=$AFF_ROOT/miniconda3/envs; P=${AFF_ROOT:?AFF_ROOT}; T=$P/a4/tf518
for env in qwen35 vllmq35; do echo "GREP $env"; grep -rln "tokens in the text but no images were passed" $E/$env/lib/python3.*/site-packages/transformers/ | head -3; done
[ -d $T/transformers ] || $E/vllmq35/bin/pip install -q --no-deps --target $T transformers==5.18.0 2>&1 | tail -2
for pp in "" "$T"; do
PYTHONPATH=$pp $E/vllmq35/bin/python - <<PY
import transformers
from transformers import AutoProcessor
p = AutoProcessor.from_pretrained("$P/models/Qwen3.5-27B")
print("TF", transformers.__version__, transformers.__file__.split("/")[-3:-1], type(p).__name__)
try:
    o = p(text="<|vision_start|><|image_pad|><|vision_end|>", return_tensors="pt", truncation=False); print("CALL OK", tuple(o["input_ids"].shape))
except Exception as e: print("CALL FAIL", repr(e)[:200])
import vllm, vllm.model_executor.models.qwen3_vl; print("VLLM import OK", vllm.__version__)
PY
done
