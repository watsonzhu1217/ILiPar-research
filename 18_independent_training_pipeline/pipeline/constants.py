"""Frozen dataset identity and explicit output semantics."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROUND = ROOT / "18_independent_training_pipeline"
DATASET_RUN_ID = "ilipar-bc-v1-full-20261127-223453"
DATASET_REL = f"data/15_full_build_integrity_gate/outputs/{DATASET_RUN_ID}"
PROTOCOL_REL = "11_dataset_builder_pilot/frozen_protocol_v1.json"
PROTOCOL_VERSION = "ILiPar-B-C-v1.0"
PROTOCOL_SHA256 = "c9db29cc33dec430932b7932c597a73f1ca940420511c5c1f54d4d9859c968c6"
MANIFEST_SHA256 = "2bbbe75dc762093cc3810dd0455f30adb98fd9ccedc01317270d11a7ee3a842d"
MANIFEST_BYTES = 910284916
ROUND17_SAMPLE_SHA256 = "ba104a5fae429c43c60828af4ccd5ec546766f30a2d5704c94cccdf82345c7d1"
CLASS_ORDER = ("normal", "dos", "fuzzy", "gear", "rpm")
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASS_ORDER)}
EXPECTED_COUNTS = {
    "train": (164301, 25303, 32550, 41765, 45076),
    "val": (56110, 7575, 6929, 13658, 15194),
    "test": (58073, 6870, 7849, 13465, 15117),
}
