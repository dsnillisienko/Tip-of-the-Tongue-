import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from .neural_core import SHARD, head_tail, window_ranges


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def atomic_json(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def pack_plots(tokenizer, plots, size, overlap):
    from array import array

    all_ids = array("I")
    whole = []
    passages = []
    spans = []
    starts = []
    for off in range(0, len(plots), 128):
        texts = plots[off : off + 128]
        batch = tokenizer(
            texts,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
            verbose=False,
        )
        for ids, mapping in zip(batch["input_ids"], batch["offset_mapping"]):
            at = len(all_ids)
            all_ids.extend(ids)
            starts.append(len(passages))
            whole.append((at, at + min(len(ids), 254)))
            for a, b in window_ranges(len(ids), size, overlap):
                passages.append((at + a, at + b))
                spans.append((mapping[a][0], mapping[b - 1][1]) if b > a else (0, 0))
    return (
        np.asarray(all_ids, dtype=np.int32),
        np.asarray(passages),
        np.asarray(whole),
        np.asarray(spans),
        np.asarray(starts),
    )


def model_tokenizer(folder):
    return AutoTokenizer.from_pretrained(str(folder), local_files_only=True, use_fast=True)


class Frozen:
    def __init__(self, folder, device, classifier=False):
        self.device = device
        self.classifier = classifier
        self.tok = model_tokenizer(folder)
        cls = AutoModelForSequenceClassification if classifier else AutoModel
        self.model = cls.from_pretrained(str(folder), local_files_only=True).eval().to(device)

        if device == "cpu" and platform.system() == "Darwin":
            for param in self.model.parameters():
                param.data = param.data.clone()
        self.batch = 16 if classifier else 64

    def _features(self, parts):
        t = self.tok
        a = list(map(int, parts[0]))
        if self.classifier:
            b = list(map(int, parts[1]))

            b = b[:480]
            a = head_tail(a, 512 - 3 - len(b))
            seq = [t.cls_token_id] + a + [t.sep_token_id] + b + [t.sep_token_id]
            types = [0] * (len(a) + 2) + [1] * (len(b) + 1)
        else:
            seq = [t.cls_token_id] + head_tail(a, 254) + [t.sep_token_id]
            types = [0] * len(seq)
        return seq, types

    @torch.inference_mode()
    def run(self, parts):
        output = []
        offset = 0
        while offset < len(parts):
            batch = parts[offset : offset + self.batch]
            try:
                vals = [self._features(x) for x in batch]
                size = max(len(x[0]) for x in vals)

                def tensor(rows, pad):
                    return torch.tensor(
                        [r + [pad] * (size - len(r)) for r in rows],
                        dtype=torch.long,
                        device=self.device,
                    )

                ids = tensor([v for v, _ in vals], self.tok.pad_token_id)
                types = tensor([v for _, v in vals], 0)
                mask = tensor([[1] * len(v) for v, _ in vals], 0)
                ans = self.model(input_ids=ids, attention_mask=mask, token_type_ids=types)
                if self.classifier:
                    value = ans.logits[:, 0]
                else:
                    m = mask.unsqueeze(-1)
                    value = torch.nn.functional.normalize(
                        (ans.last_hidden_state * m).sum(1) / m.sum(1).clamp_min(1), dim=1
                    )
                array = value.float().cpu().numpy()
                if not np.isfinite(array).all():
                    raise ArithmeticError("Модель вернула NaN или Inf")
                output.append(array)
            except torch.cuda.OutOfMemoryError:
                if self.batch == 1:
                    raise
                self.batch = max(1, self.batch // 2)
                print("GPU memory: reducing batch to", self.batch, flush=True)
                torch.cuda.empty_cache()
                continue
            offset += len(batch)
        return np.concatenate(output)


def cached_array(folder, name, count, width, make, shard=SHARD):
    d = Path(folder) / name
    d.mkdir(parents=True, exist_ok=True)
    arrays = []
    computed = 0
    tick = time.monotonic()
    for a in range(0, count, shard):
        end = min(a + shard, count)
        p = d / f"{a:07d}.npy"
        check = p.with_suffix(".sha256")
        valid = (
            p.exists()
            and check.exists()
            and hashlib.sha256(p.read_bytes()).hexdigest() == check.read_text()
        )
        shape = (end - a,) if width == 1 else (end - a, width)
        if valid:
            arr = np.load(p, allow_pickle=False)
            valid = arr.shape == shape and arr.dtype == np.float32 and np.isfinite(arr).all()
        if not valid:
            arr = np.asarray(make(a, end), dtype=np.float32)
            if arr.shape != shape or not np.isfinite(arr).all():
                raise ValueError(
                    f"{name}: expected {shape}, got {arr.shape}, finite={np.isfinite(arr).sum()}/{arr.size}"
                )
            tmp = p.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.save(f, arr, allow_pickle=False)
            os.replace(tmp, p)
            check.write_text(hashlib.sha256(p.read_bytes()).hexdigest())
            computed += len(arr)
        arrays.append(arr)
        if a == 0 or end == count or (a // shard) % 5 == 0:
            rate = computed / max(time.monotonic() - tick, 1e-6)
            print(f"{name}: {end}/{count} · newly computed {computed} · {rate:.1f}/s", flush=True)
    return np.concatenate(arrays)
