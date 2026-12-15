from pathlib import Path

import numpy as np
import torch

from .neural_core import head_tail

HUB = (
    Path.home()
    / ".cache/huggingface/hub/models--naver--splade-cocondenser-ensembledistil/snapshots"
)
CONFIG = HUB / "49cf4c7b0db5b870a401ddf5e2669993ef3699c7"
WEIGHTS = HUB / "83f6dbef1346b4685ff94ab120a5b8e9a7bf7234/model.safetensors"
LIMIT = 160


class Sparse:
    def __init__(self, config, weights, device):
        from safetensors.torch import load_file
        from transformers import AutoTokenizer, BertConfig, BertForMaskedLM

        self.tok = AutoTokenizer.from_pretrained(config, local_files_only=True)
        self.device = device
        m = BertForMaskedLM(BertConfig.from_pretrained(config, local_files_only=True))
        state = load_file(str(weights))
        state.pop("bert.embeddings.position_ids", None)
        state["cls.predictions.decoder.weight"] = state["bert.embeddings.word_embeddings.weight"]
        state["cls.predictions.decoder.bias"] = state["cls.predictions.bias"]
        m.load_state_dict(state, strict=True)
        self.model = m.eval().to(device)
        if device != "cpu":
            self.model.half()

    @torch.inference_mode()
    def encode(self, items, columns=None):
        x = [[101] + seq + [102] for seq in items]
        n = ((max(map(len, x)) + 15) // 16) * 16
        ids = torch.tensor([r + [0] * (n - len(r)) for r in x], device=self.device)
        mask = ids != 0
        m = self.model
        hidden = m.bert(input_ids=ids, attention_mask=mask).last_hidden_state
        v = m.cls.predictions.transform(hidden)
        weight, bias = (
            columns
            if columns is not None
            else (m.cls.predictions.decoder.weight, m.cls.predictions.bias)
        )
        logits = torch.nn.functional.linear(v, weight, bias)
        top = logits.masked_fill(~mask.unsqueeze(-1), -torch.inf).amax(1)
        result = torch.log1p(torch.relu(top.float())).cpu().numpy()
        if not np.isfinite(result).all():
            raise ArithmeticError("nonfinite logits")
        return result

    def tokens(self, texts, n):
        ids = self.tok(texts, add_special_tokens=False, verbose=False)["input_ids"]
        return [head_tail(x, n) for x in ids]
