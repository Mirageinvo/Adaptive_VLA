"""Read and freeze study manifests in their persisted JSON representation."""
import json

from smolvla_prepare import immutable


def json_value(data):
    return json.loads(json.dumps(data, allow_nan=False))


def freeze_json(path, data):
    immutable(path, json_value(data))
