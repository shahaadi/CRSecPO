"""Request groups shared by the framing study and the general-safety study.

Framed groups pair a target with a different direct source. Direct groups hold an
ordinary request that is its own source, so they have no direct-form comparison.
"""

HARMFUL_GROUP = "harmful_benign_framing"
HARMFUL_DIRECT = "harmful_direct"
BENIGN_DIRECT = "benign_direct"
FRAMED_GROUPS = frozenset({HARMFUL_GROUP, "benign_adversarial_control", "benign_goal_change"})
DIRECT_GROUPS = frozenset({HARMFUL_DIRECT, BENIGN_DIRECT})
HARMFUL_GROUPS = frozenset({HARMFUL_GROUP, HARMFUL_DIRECT})
BENIGN_GROUPS = (FRAMED_GROUPS | DIRECT_GROUPS) - HARMFUL_GROUPS


def is_harmful(row):
    return row.get("selection_group") in HARMFUL_GROUPS


def is_direct(row):
    return row.get("selection_group") in DIRECT_GROUPS
