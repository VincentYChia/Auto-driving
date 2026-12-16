"""docs/archive/CONTEXT_PLAN.md: the quantization selection (quant.py), the per-row image start (features.from_image), the
training cue scenes from a second view (cue_sft.py --extra-view) and the strong-candidate rule (context_eval.py)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "pilot_sft", "heads"))
import quant  # noqa: E402


def test_quant_eligible_layers():
    assert not quant.eligible(1024, "none")
    assert quant.eligible(1024, "int8") and quant.eligible(1000, "int8")
    assert quant.eligible(1024, "int4") and not quant.eligible(1000, "int4")  # int4 needs whole groups of 128
    assert quant.eligible(1000, "nf4") and quant.eligible(1000, "fp8")
    with pytest.raises(ValueError):
        quant.eligible(1024, "int3")


def test_quant_targets_and_language_model_lookup():
    torch = pytest.importorskip("torch")

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = torch.nn.Linear(256, 256)
            self.language_model = torch.nn.Sequential(torch.nn.Linear(1024, 1024), torch.nn.Linear(1000, 64))

    b = Backbone()
    lm = quant.language_model(b)
    assert quant.targets(lm, "int4") == ["0"] and quant.targets(lm, "int8") == ["0", "1"]
    assert quant.targets(lm, "none") == []
    with pytest.raises(SystemExit):
        quant.language_model(torch.nn.Module())


def test_from_image_equal_starts_is_the_plain_slice_and_rows_follow_their_own_start():
    torch = pytest.importorskip("torch")
    from features import from_image
    h = torch.arange(2 * 10 * 3, dtype=torch.float32).view(2, 10, 3)
    same = from_image(h, torch.tensor([2, 2]), 5)
    assert torch.equal(same, h[:, 2:7])
    diff = from_image(h, torch.tensor([1, 4]), 5)
    assert torch.equal(diff[0], h[0, 1:6]) and torch.equal(diff[1, :5], h[1, 4:9])
    clamp = from_image(h, torch.tensor([0, 8]), 4)
    assert torch.equal(clamp[1], torch.stack([h[1, 8], h[1, 9], h[1, 9], h[1, 9]]))  # past the end: the last position


def test_cue_sft_extra_view_scenes_read_their_own_images(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("PIL")
    import io
    import json
    import threading
    import zipfile

    from PIL import Image

    try:
        import cue_sft
    except ImportError as e:  # pragma: no cover - depends on the environment
        pytest.skip(f"cue_sft is not importable here: {e}")
    from view_images import ViewImages

    def make_view(d, version, rows, colours):
        d.mkdir()
        (d / "view.json").write_text(json.dumps({"prompt_version": version}))
        (d / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        with zipfile.ZipFile(d / "images.zip", "w") as z:
            for name, colour in colours.items():
                buf = io.BytesIO()
                Image.new("RGB", (8, 8), colour).save(buf, "PNG")
                z.writestr(name, buf.getvalue())

    a, b, c = ({"id": f"openscene/L{i}/t{i}", "image": f"images/L{i}/t{i}.png", "system": "s", "prompt": "p"}
               for i in (1, 2, 3))
    main, extra = tmp_path / "main", tmp_path / "extra"
    make_view(main, "pilot_v1.2", [a], {a["image"]: (255, 0, 0)})
    make_view(extra, "pilot_v1.2", [a, b, c], {a["image"]: (0, 255, 0), b["image"]: (0, 0, 255), c["image"]: (0, 255, 0)})
    ann = [{"log": "L1", "token": "t1", "split": "train", "cue": "x"},
           {"log": "L2", "token": "t2", "split": "train", "cue": "y"},
           {"log": "L3", "token": "t3", "split": "dev", "cue": "z"}]
    got = cue_sft.extra_cue_items(str(main), str(extra), ann, {a["id"]: a})
    assert list(got) == [b["id"]] and got[b["id"]][cue_sft.EXTRA]  # only the annotated training scene the main view lacks

    class Base:  # the parts of cache_features.Encoder that the wrapper relies on
        def __init__(self, processor_dir, view):
            self.view, self.local = view, threading.local()

        def image(self, it, images):
            return images.open(it["image"]).convert("RGB")

    enc = cue_sft.two_view_encoder(Base, "processor", str(main), str(extra))
    images = ViewImages(str(main))
    assert enc.image(got[b["id"]], images).getpixel((1, 1)) == (0, 0, 255)  # from the extra view's archive
    assert enc.image(a, images).getpixel((1, 1)) == (255, 0, 0)  # an ordinary sample: the main view's archive
    (extra / "view.json").write_text(json.dumps({"prompt_version": "pilot_v1.1"}))
    with pytest.raises(SystemExit):
        cue_sft.extra_cue_items(str(main), str(extra), ann, {a["id"]: a})


def test_context_eval_strong_candidate_rule():
    import context_eval as ce

    def cond(coll, pdms):
        return {"speed_0.94": {"navdev": {"pdms": pdms}, "navdev_all": {"collision_scenes": coll}}}

    res = {"p1": cond(40, 89.0), "p2": cond(32, 88.8), "p3": cond(41, 89.5), "p4": cond(40, 89.3), "s4": cond(33, 89.0)}
    assert ce.strong(res, "p2")  # 20% fewer collision scenes, PDMS within 0.2
    assert not ce.strong(res, "p3")  # +0.5 but more collision scenes than its control
    assert not ce.strong(res, "s4")  # 17.5% fewer, PDMS level: neither branch (needs <= 32, or +0.3); control s1 absent anyway
    assert ce.strong(res, "p4")  # +0.3 with no more collision scenes
    assert not ce.strong(res, "p1")  # its control (p0) is missing
    assert ce.CONTROL["s4"] == "s1" and ce.CONTROL["p4"] == "p1"
