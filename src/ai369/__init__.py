"""369AI -- a ~10M-parameter language model that runs in the browser.

Package layout:
  config     canonical architecture + exact parameter accounting
  tokenizer  byte-level BPE (pure stdlib), Python <-> JS identical
  model      PyTorch transformer used for training
  data       corpus -> .bin preparation, SFT conversation encoding
  agent      tool-calling protocol, safe calculator, host agent loop
  quantize   int4/int8 export format for the web (369ai-web-v1)
  numpy_forward  dependency-light reference inference
"""
try:
    from .config import ModelConfig, canonical_tensor_specs
    from .tokenizer import ByteTokenizer, SPECIAL_TOKENS
except Exception:  # pragma: no cover - keep import cheap/safe
    ModelConfig = None  # type: ignore
