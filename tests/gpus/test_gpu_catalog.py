import json
import unittest
from dataclasses import asdict
from pathlib import Path

from nvparadise import efi, gpus, linkcheck, qualification, unlocks
from nvparadise.gpus import catalog
from nvparadise.gpus.models import MODEL_KEYS_BY_SERIES, CMPProfile, GPUProfile


class ModelFolderTests(unittest.TestCase):
    def test_model_folders_match_the_application_catalogs(self):
        root = Path(gpus.__file__).parent
        resources = sorted(root.glob("*/*/profile.json"))
        self.assertCountEqual(
            [(path.parent.parent.name, path.parent.name) for path in resources],
            [
                (series, key)
                for series, keys in MODEL_KEYS_BY_SERIES.items()
                for key in keys
            ],
        )
        profiles = []
        efi_entries = []
        inventory_names = []
        ga100_ids = []
        peer_ids = []
        research = []
        for path in resources:
            key = path.parent.name
            with self.subTest(series=path.parent.parent.name, model=key):
                model = json.loads(path.read_text(encoding="utf-8"))
                efi_entries.extend(model.get("efi", {}).items())
                inventory_names.extend(model.get("inventory_names", {}).items())
                ga100_ids.extend(model.get("ga100_ids", ()))
                peer_ids.extend(model.get("peer_ids", ()))
                record = model.get("research")
                if record:
                    self.assertNotIn(key, catalog.PROFILES_BY_KEY)
                    self.assertNotIn(key, catalog.CMP_BY_KEY)
                    self.assertFalse(record["installable"])
                    for device in record["device_ids"]:
                        self.assertNotIn(device, catalog.PROFILES_BY_ID)
                        self.assertNotIn(device, catalog.CMP_BY_ID)
                    research.append(record)
                if "cmp_driver" in model:
                    profile = catalog.CMP_BY_KEY[key]
                    self.assertIsInstance(profile, CMPProfile)
                    inventory_names.append((profile.device, profile.name))
                    data = asdict(profile)
                    data["markers"] = [
                        marker.decode("ascii") for marker in profile.markers
                    ]
                    expected = model["cmp_driver"]
                elif "tensor" in model:
                    profile = catalog.PROFILES_BY_KEY[key]
                    self.assertIsInstance(profile, GPUProfile)
                    data = asdict(profile)
                    expected = {"manual_only": False, **model["tensor"]}
                else:
                    self.assertTrue(
                        model.get("efi")
                        or record
                        or model.get("inventory_names")
                        or model.get("ga100_ids")
                        or model.get("peer_ids")
                        or model.get("benchmark_platform")
                    )
                    continue
                self.assertEqual(data.pop("key"), key)
                self.assertEqual(json.loads(json.dumps(data)), expected)
                profiles.append(profile)

        self.assertCountEqual(profiles, catalog.TENSOR_PROFILES + catalog.CMP_PROFILES)
        self.assertCountEqual(efi_entries, efi.PROFILES.items())
        self.assertCountEqual(inventory_names, catalog.CMP_NAMES_BY_ID.items())
        self.assertCountEqual(ga100_ids, qualification.GA100_IDS)
        self.assertCountEqual(peer_ids + ga100_ids, linkcheck.PEER_IDS)
        # The final entry describes unlisted GPUs and has no individual model folder.
        self.assertCountEqual(research, unlocks.RESEARCH[:-1])

    def test_automatic_device_ids_have_one_owner(self):
        for profile in catalog.CMP_PROFILES:
            self.assertIs(catalog.CMP_BY_ID[profile.device], profile)
        for profile in catalog.TENSOR_PROFILES:
            for device in profile.device_ids:
                if profile.manual_only:
                    self.assertNotIn(device, catalog.PROFILES_BY_ID)
                else:
                    self.assertIs(catalog.PROFILES_BY_ID[device], profile)
