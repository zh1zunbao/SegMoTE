

from collections import OrderedDict


LEGACY_KEY_RENAMES = {
    "mask_decoder.hq_token": "mask_decoder.expert_tokens",
    "mask_decoder.hq_mlp": "mask_decoder.expert_mlp",
    "mask_decoder.output_hypernetworks_mlps_hq": "mask_decoder.expert_output_mlps",
    "mask_decoder.embedding_encoder": "mask_decoder.expert_embedding_encoder",
    "mask_decoder.embedding_maskfeature": "mask_decoder.expert_feature_fusion",
}


def upgrade_legacy_state_dict(state_dict):

    upgraded = OrderedDict()
    for key, value in state_dict.items():
        new_key = key
        for old, new in LEGACY_KEY_RENAMES.items():
            new_key = new_key.replace(old, new)
        upgraded[new_key] = value
    return upgraded


def load_model_state(model, state_dict, allow_missing_prefixes=()):
    """Load a complete model, allowing only explicitly new modules to be absent.

    CLIP versions differ in whether their text transformer has an extra
    ``text_model`` prefix. Match against the actual target rather than assuming
    a Transformers version. Old non-persistent position_ids are safe to omit.
    """
    target = model.state_dict()
    upgraded = upgrade_legacy_state_dict(state_dict)
    adapted = OrderedDict()
    for key, value in upgraded.items():
        if key.startswith("module."):
            key = key[len("module."):]
        candidates = [key]
        if key.startswith("text_model.text_model."):
            candidates.append(key.replace("text_model.text_model.", "text_model.", 1))
        elif key.startswith("text_model."):
            candidates.append(key.replace("text_model.", "text_model.text_model.", 1))
        match = next((candidate for candidate in candidates if candidate in target), None)
        if match is None and key.startswith("text_model.") and key.endswith(".position_ids"):
            continue
        destination = match or key
        if destination in adapted:
            raise RuntimeError(f"Duplicate checkpoint parameter: {destination}")
        adapted[destination] = value

    missing = [key for key in target if key not in adapted
               and not any(key.startswith(prefix) for prefix in allow_missing_prefixes)]
    unexpected = [key for key in adapted if key not in target]
    mismatched = [key for key in adapted if key in target
                  and adapted[key].shape != target[key].shape]
    if missing or unexpected or mismatched:
        raise RuntimeError(
            f"Checkpoint does not match model: missing={missing}, "
            f"unexpected={unexpected}, shape_mismatch={mismatched}"
        )
    return model.load_state_dict(adapted, strict=False)
