"""Tests for Molmo3 Ground with a mocked server; no GPU and no network."""
import importlib
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

PKG = Path(__file__).resolve().parents[1]
if "TrentNodes" not in sys.modules:
    pkg = types.ModuleType("TrentNodes")
    pkg.__path__ = [str(PKG)]
    sys.modules["TrentNodes"] = pkg
    for sub in ("nodes", "utils"):
        m = types.ModuleType(f"TrentNodes.{sub}")
        m.__path__ = [str(PKG / sub)]
        sys.modules[f"TrentNodes.{sub}"] = m
node = importlib.import_module("TrentNodes.nodes.molmo3_ground")


def uncompressed_rle(mask):
    """Make a COCO RLE with a counts list from a bool array [H, W]."""
    flat = mask.T.reshape(-1)
    counts, current, run = [], False, 0
    for value in flat:
        if bool(value) == current:
            run += 1
        else:
            counts.append(run)
            current, run = bool(value), 1
    counts.append(run)
    return {"size": list(mask.shape), "counts": counts}


def compress(counts):
    """COCO rleToString, to make a compressed fixture."""
    out = []
    for index, count in enumerate(counts):
        value = count - counts[index - 2] if index > 2 else count
        more = True
        while more:
            char = value & 0x1F
            value >>= 5
            more = (value != -1) if (char & 0x10) else (value != 0)
            if more:
                char |= 0x20
            out.append(chr(char + 48))
    return "".join(out)


class FakeResponse:
    def __init__(self, document):
        content = document if isinstance(document, str) else json.dumps(document)
        self.body = json.dumps(
            {"choices": [{"message": {"content": content}}]}
        ).encode()

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class RleTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.mask = rng.random((13, 17)) > 0.6
        self.mask[4:9, 3:12] = True

    def test_uncompressed_round_trip(self):
        decoded = node.rle_to_mask(uncompressed_rle(self.mask))
        np.testing.assert_array_equal(decoded, self.mask)

    def test_compressed_round_trip(self):
        rle = uncompressed_rle(self.mask)
        rle["counts"] = compress(rle["counts"])
        np.testing.assert_array_equal(node.rle_to_mask(rle), self.mask)

    def test_bad_size(self):
        with self.assertRaisesRegex(ValueError, 'RLE'):
            node.rle_to_mask({"size": [4, 4], "counts": [3, 2]})


class NodeTests(unittest.TestCase):
    def setUp(self):
        self.node = node.TrentMolmo3Ground()
        self.images = torch.rand((2, 16, 24, 3))
        self.mask = np.zeros((16, 24), dtype=bool)
        self.mask[2:10, 5:20] = True

    def document(self, confidence=0.9):
        return {
            "text": '<seg id="1">cat</seg>',
            "multi_modal": [
                {"type": "segmentation", "label": "cat", "grounding_id": 1,
                 "confidence": confidence,
                 "masks": [uncompressed_rle(self.mask)], "mm_ids": [0]},
                {"type": "points", "label": "eye", "grounding_id": 2,
                 "confidence": 0.8,
                 "coordinates": [{"mm_ix": 0, "x": 7.0, "y": 3.0}]},
            ],
        }

    def test_mask_points_and_request(self):
        with patch.object(node.urllib.request, 'urlopen',
                          return_value=FakeResponse(self.document())) as urlopen:
            mask, preview, points, text, documents = self.node.ground(
                self.images, 'the cat.', 'segment')
        self.assertEqual(tuple(mask.shape), (2, 16, 24))
        self.assertEqual(tuple(preview.shape), (2, 16, 24, 3))
        np.testing.assert_array_equal(mask[0].numpy() > 0.5, self.mask)
        self.assertEqual(json.loads(points)[1][0]["x"], 7.0)
        self.assertEqual(len(json.loads(documents)), 2)
        self.assertEqual(urlopen.call_count, 2)
        request = urlopen.call_args_list[0].args[0]
        self.assertEqual(request.full_url,
                         'http://127.0.0.1:8000/v1/chat/completions')
        payload = json.loads(request.data)
        self.assertEqual(payload["messages"][0]["content"][1]["text"],
                         'Segment the cat.')
        self.assertEqual(payload["vllm_xargs"], {"grounding": "json_objects"})
        self.assertTrue(payload["messages"][0]["content"][0]["image_url"]
                        ["url"].startswith('data:image/png;base64,'))

    def test_min_confidence_drops_mask(self):
        with patch.object(node.urllib.request, 'urlopen',
                          return_value=FakeResponse(self.document(0.2))):
            mask, _, points, _, _ = self.node.ground(
                self.images[:1], 'the cat', 'segment', min_confidence=0.5)
        self.assertEqual(float(mask.sum()), 0.0)
        self.assertEqual(len(json.loads(points)[0]), 1)

    def test_mask_is_resized_to_the_picture(self):
        small = np.zeros((8, 12), dtype=bool)
        small[0:4, 0:6] = True
        document = {"text": "", "multi_modal": [
            {"type": "segmentation", "confidence": 1.0,
             "masks": [uncompressed_rle(small)]}]}
        with patch.object(node.urllib.request, 'urlopen',
                          return_value=FakeResponse(document)):
            mask, *_ = self.node.ground(self.images[:1], 'x', 'segment')
        self.assertEqual(tuple(mask.shape), (1, 16, 24))
        self.assertEqual(float(mask[0, :8, :12].mean()), 1.0)
        self.assertEqual(float(mask[0, 8:, :].sum()), 0.0)

    def test_plain_text_answer(self):
        with patch.object(node.urllib.request, 'urlopen',
                          return_value=FakeResponse('A cat on a sofa.')):
            mask, _, points, text, _ = self.node.ground(
                self.images[:1], 'Describe this image.', 'raw')
        self.assertEqual(text, 'A cat on a sofa.')
        self.assertEqual(float(mask.sum()), 0.0)
        self.assertEqual(json.loads(points), [[]])

    def test_server_down_gives_start_hint(self):
        error = node.urllib.error.URLError('refused')
        with patch.object(node.urllib.request, 'urlopen', side_effect=error):
            with self.assertRaisesRegex(RuntimeError, 'molmo3_server.sh'):
                self.node.ground(self.images[:1], 'the cat', 'segment')

    def test_bad_inputs(self):
        with self.assertRaisesRegex(ValueError, 'Unknown task'):
            self.node.ground(self.images, 'x', 'track')
        with self.assertRaisesRegex(ValueError, 'prompt is empty'):
            self.node.ground(self.images, '  ', 'segment')


if __name__ == '__main__':
    unittest.main()
