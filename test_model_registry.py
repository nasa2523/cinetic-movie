import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import model_registry
import server


class ModelRegistryTests(unittest.TestCase):
    def test_import_and_validate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "wan"
            (model / "transformer").mkdir(parents=True)
            (model / "model_index.json").write_text(json.dumps({"_class_name": "WanPipeline"}))
            config = {"_class_name": "WanTransformer3DModel", "num_layers": 30,
                      "num_attention_heads": 12, "attention_head_dim": 128,
                      "in_channels": 16, "out_channels": 16, "text_dim": 4096}
            (model / "transformer/config.json").write_text(json.dumps(config))
            with patch.object(model_registry, "REGISTRY", root / "registry.json"):
                item = model_registry.add_model(model, "My model")
                self.assertEqual(model_registry.find_model(item["id"])["path"], str(model.resolve()))
                with self.assertRaises(ValueError):
                    model_registry.add_model(model, "Duplicate")
                self.assertFalse(server.model_ready(model))
            config["num_layers"] = 40
            (model / "transformer/config.json").write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                model_registry.validate_model(model)


if __name__ == "__main__":
    unittest.main()
