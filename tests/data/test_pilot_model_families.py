"""train_lora.py's handling of Qwen and Gemma 4: image lists, the answer's end token, and which modules are trained."""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "pilot_sft"))
import train_lora as tl  # noqa: E402


class Tok:
    eos_token = "<eos>"

    def __init__(self, vocab):
        self.vocab = vocab

    def get_vocab(self):
        return self.vocab


class QwenProcessor:
    tokenizer = Tok({"<|im_end|>": 1})


class Gemma4Processor:
    tokenizer = Tok({"<turn|>": 106})


ITEMS = [{"image": "a"}, {"image": "b", "frames": ["p", "b"]}]


def test_images_are_flat_for_qwen_and_per_sample_for_gemma():
    assert tl.batch_images(QwenProcessor(), ITEMS, str.upper) == ["A", "P", "B"]
    assert tl.batch_images(Gemma4Processor(), ITEMS, str.upper) == [["A"], ["P", "B"]]


def test_answer_end_per_family():
    assert tl.answer_end(QwenProcessor()) == "<|im_end|>"
    assert tl.answer_end(Gemma4Processor()) == "<turn|>"


def tree(names):
    root = torch.nn.Module()
    for name in names:
        node = root
        parts = name.split(".")
        for p in parts[:-1]:
            if not hasattr(node, p):
                node.add_module(p, torch.nn.Module())
            node = getattr(node, p)
        node.add_module(parts[-1], torch.nn.Linear(2, 2))
    return root


def test_trained_modules_per_family():
    qwen = tree(["model.visual.blocks.q", "model.visual.merger.fc", "model.language_model.layers.q", "lm_head"])
    assert tl.vision_tower_names(qwen) == ["visual"]
    assert tl.language_linear_layers(qwen) == ["model.language_model.layers.q"]
    gemma = tree(["model.vision_tower.q", "model.embed_vision.proj", "model.audio_tower.q", "model.embed_audio.proj",
                  "model.language_model.layers.q", "lm_head"])
    assert tl.vision_tower_names(gemma) == ["vision_tower", "embed_vision"]
    assert tl.language_linear_layers(gemma) == ["model.language_model.layers.q"]
