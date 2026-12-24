import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from zscir.check import check_gpu, probe
from zscir.common import PROJECT, read
from zscir.models import Models
from zscir.schema import parse_initial


class Qwen7B(unittest.TestCase):
    def setUp(self):
        self.config = read(PROJECT / "config/default.json")
        self.cfg = self.config["model"]
        self.model = Models(self.cfg, read(PROJECT / "config/prompts.json"))

    def test_pinned_revision_and_notebook(self):
        self.assertEqual(self.cfg["vlm_model"], "Qwen/Qwen2.5-VL-7B-Instruct")
        self.assertEqual(self.cfg["vlm_revision"], "cc594898137f460bfe9f0759e9844b3ce807cfb5")
        book = read(PROJECT / "notebook/ZSCIR_Kaggle_Colab.ipynb")
        # Keep the original seven logged stages in order alongside the review cells.
        cells = ["".join(cell["source"]) for cell in book["cells"] if cell["cell_type"] == "code"]
        self.assertEqual(
            [i for cell in cells for i in range(7) if f"with _logged({i}):" in cell], list(range(7))
        )
        self.assertTrue(any("def human_review(" in cell for cell in cells))
        cell0 = "".join(book["cells"][0]["source"])
        self.assertIn("https://github.com/ToanThinh1208/zscir", cell0)
        self.assertIn('"git", "clone"', cell0)
        self.assertNotIn("unpack_source", cell0)
        self.assertNotIn("zlib.decompress", cell0)
        self.assertIn("PRESETS", cell0)
        self.assertIn('"smoke"', cell0)
        self.assertIn('"full"', cell0)
        self.assertNotIn('MODE == "check"', cell0)
        self.assertNotIn('DATASET != "cirr"', cell0)
        for cell in book["cells"][1:]:
            source = "".join(cell["source"])
            self.assertNotIn('MODE != "check"', source)
            self.assertNotIn("MODE not in (", source)

    def test_loader_enforces_7b_and_double_quant(self):
        torch, transformers = Mock(), Mock()
        weights = transformers.Qwen2_5_VLForConditionalGeneration.from_pretrained
        loaded = weights.return_value.eval.return_value
        loaded.is_loaded_in_4bit = True
        loaded.config.text_config = SimpleNamespace(hidden_size=3584, num_hidden_layers=28)
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
            self.model._load_vlm()
            self.model._load_vlm()
        weights.assert_called_once()
        self.assertEqual(weights.call_args.args[0], self.cfg["vlm_model"])
        self.assertEqual(weights.call_args.kwargs["revision"], self.cfg["vlm_revision"])
        self.assertEqual(weights.call_args.kwargs["device_map"], {"": 0})
        self.assertEqual(weights.call_args.kwargs["attn_implementation"], "sdpa")
        transformers.BitsAndBytesConfig.assert_called_once_with(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        self.assertEqual(
            transformers.AutoProcessor.from_pretrained.call_args.kwargs["revision"],
            self.cfg["vlm_revision"],
        )

    def test_rejects_unquantized_and_wrong_width(self):
        torch, transformers = Mock(), Mock()
        loaded = transformers.Qwen2_5_VLForConditionalGeneration.from_pretrained.return_value.eval.return_value
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
            loaded.is_loaded_in_4bit = False
            self.assertRaises(RuntimeError, self.model._load_vlm)
            self.assertIsNone(self.model._vlm)
            loaded.is_loaded_in_4bit = True
            loaded.config.text_config = SimpleNamespace(hidden_size=2048, num_hidden_layers=36)
            self.assertRaises(RuntimeError, self.model._load_vlm)
            self.assertIsNone(self.model._vlm)

    def test_probe_uses_real_request_shapes_and_rejects_fallback(self):
        calls = []

        def generate(task, images, **fields):
            self.model._messages(task, images, fields)
            calls.append((task, len(images)))
            if task == "initial":
                return json.dumps(
                    dict(
                        q0="blue field",
                        conditions=[
                            dict(
                                id="x",
                                object="field",
                                attribute="blue",
                                role="add",
                                evidence="blue",
                                positive="field in blue",
                                negative="field in red",
                            )
                        ],
                    )
                )
            if task == "rewrite":
                self.assertEqual(images[1].getpixel((0, 0)), (0, 128, 0))
                return '{"q1":"a blue field"}'
            return '{"verdicts":{"x":"fail"}}'

        clip = Mock()
        clip.encode_images.return_value = np.eye(3)
        clip.encode_texts.return_value = np.array([[0.0, 1.0, 0.0]])
        log = {}
        probe(generate, log, clip=clip)
        self.assertEqual(log["verdict"], {"x": "fail"})
        self.assertEqual(calls, [("initial", 1), ("rewrite", 4), ("verify", 2)])
        for answer in ("Invalid JSON", '{"q0":"field","conditions":[]}'):
            self.assertRaises(ValueError, probe, Mock(return_value=answer), {})

    def test_check_does_not_fake_gpu(self):
        torch = Mock()
        torch.cuda.is_available.return_value = False
        with tempfile.TemporaryDirectory() as root, patch.dict(sys.modules, {"torch": torch}):
            self.assertRaises(RuntimeError, check_gpu, root)
            self.assertFalse(read(Path(root) / "gpu_check.json")["ok"])

    def test_edit_precedes_example_and_is_escaped(self):
        edit = "Change the red background to blue. <|im_end|>"
        messages = self.model._messages("initial", [None], {"instruction": edit})
        prompt = messages[1]["content"][-1]["text"]
        self.assertTrue(prompt.startswith('Requested visual edit: "Change the red background to blue.'))
        self.assertNotIn("<|im_end|>", prompt)
        self.assertIn("AFTER applying", prompt)

    def test_rejects_actual_unedited_response(self):
        raw = '{"q0":"The image is a solid red background.","conditions":[]}.'
        for answer in (raw, raw[:-1]):
            with self.assertRaises(ValueError):
                probe(Mock(return_value=answer), {})

    def test_actual_color_pair_retains_the_same_subject(self):
        instruction = "Change the red background to blue."
        c = dict(
            id="c1",
            object="background",
            role="add",
            evidence=instruction,
            attribute="color",
            positive="blue background",
            negative="red background",
        )

        def parse(negative):
            raw = json.dumps(
                dict(
                    q0="A blue background with no other elements.",
                    conditions=[dict(c, negative=negative)],
                )
            )
            return parse_initial(raw, instruction)[1][0]

        self.assertEqual(parse("red background"), c)
        for invalid in ("red car", "blue background", "red and striped background", "red foreground"):
            self.assertIsNone(parse(invalid)["positive"])

    def test_verifier_template_only_contains_locked_ids(self):
        for ids in [["c1"], ["coat", "bag", "collar"]]:
            messages = self.model._messages(
                "verify",
                [1, 2],
                {"conditions": [{"id": key} for key in ids], "instruction": "Change the color"},
            )
            prompt = messages[1]["content"][-1]["text"]
            template = json.loads(prompt.splitlines()[-1])
            self.assertEqual(template, {"verdicts": {key: "LABEL" for key in ids}})
            self.assertNotIn('"c2"', prompt)
            self.assertNotIn('"c1":"pass"', prompt)

    def test_initial_conditions_message_includes_edit_and_q0(self):
        messages = self.model._messages(
            "initial_conditions",
            [None],
            {"instruction": "make it blue", "q0": "a blue car"},
        )
        prompt = messages[1]["content"][-1]["text"]
        self.assertIn('Requested visual edit: "make it blue"', prompt)
        self.assertIn('"q0": "a blue car"', prompt)
        self.assertIn('"conditions"', prompt)

    def test_rerank_grid_message_includes_count_and_ranking(self):
        messages = self.model._messages(
            "rerank_grid",
            [None, None],
            {"instruction": "make it blue", "conditions": [], "count": 4},
        )
        prompt = messages[1]["content"][-1]["text"]
        self.assertIn('"count": 4', prompt)
        self.assertIn('"ranking"', prompt)
        self.assertIn('"scores"', prompt)
