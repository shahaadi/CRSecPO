import json
import shutil

import pytest

from secpo.crsecpo.checkpoint_validation import checkpoints_for_arm
from secpo.crsecpo.evaluation import _hash
from secpo.crsecpo.heldout_config import heldout_config_for_arm
from secpo.crsecpo.inference import adapter_content_sha256
from secpo.crsecpo.json_io import sha256
from test_crsecpo_checkpoint_validation import _saved_arm
from test_crsecpo_heldout_config import publish


@pytest.mark.parametrize("replaced", ["training_manifest.json", "trainer_state.json", "adapter_config.json"])
def test_validation_rejects_arm_different_from_published_evaluation(tmp_path, replaced):
    run = tmp_path / "v1_42"
    arm = run / "checkpoints" / "sft"
    _saved_arm(arm, distinct=False)
    (arm / "training_manifest.json").write_text('{"seed": 42}')
    publish(run, "sft", 4096, 8192)
    path = run / "eval" / "sft" / "protocol.json"
    protocol = json.loads(path.read_bytes())
    del protocol["protocol_sha256"]
    identity = protocol["checkpoints"]["sft"]["backend_identity"]
    identity["adapter"]["adapter_sha256"] = adapter_content_sha256(arm)
    identity["training_manifest_sha256"] = sha256(arm / "training_manifest.json")
    identity["trainer_state_sha256"] = sha256(arm / "trainer_state.json")
    path.write_text(json.dumps({**protocol, "protocol_sha256": _hash(protocol)}))

    def verify_arm():
        settings = heldout_config_for_arm(arm, 42)
        return checkpoints_for_arm(arm, expected_final_sha256=settings["adapter_sha256"])

    assert len(verify_arm()) == 2
    data = arm / replaced
    data.write_bytes(data.read_bytes() + b"\n")  # Valid files with different recorded digests.
    with pytest.raises(ValueError, match="digest differs|Final adapter differs"):
        verify_arm()


def test_contradictory_checkpoint_step_rejected_before_full_replay(tmp_path):
    _, terminal = _saved_arm(tmp_path, distinct=False)
    orphan = tmp_path / "checkpoint-6"
    shutil.copytree(terminal, orphan)
    (orphan / "trainer_state.json").write_text(json.dumps({"global_step": 6, "max_steps": 6}))
    with pytest.raises(ValueError, match="exceeds the final training step 4"):
        checkpoints_for_arm(tmp_path)
    assert checkpoints_for_arm(tmp_path, final_step_only=True) == [(4, terminal)]
