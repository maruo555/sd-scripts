"""Precision selection for SDXL U-Net LoRA optimizer states only."""

from library.adamw8bit_fast import AdamW8bitFast


def configure_kv_up(network, optimizer):
    """Keep the native update kernel and change only the selected moment storage."""
    if type(optimizer) is not AdamW8bitFast:
        raise ValueError("--adam_unet_state_fp32 requires AdamW8bitFast")
    if not optimizer.initialized:
        optimizer.check_overrides()
    candidates = {
        id(module.lora_up.weight)
        for module in network.unet_loras
        if module.lora_name.startswith("lora_unet_") and module.lora_name.endswith(("_attn2_to_k", "_attn2_to_v"))
    }
    selected = []
    native = 0
    for gi, group in enumerate(optimizer.param_groups):
        for pi, param in enumerate(group["params"]):
            if id(param) not in candidates or not param.requires_grad:
                continue
            config = optimizer.get_config(gi, pi, group)
            if config["optim_bits"] == 32 or param.numel() < config["min_8bit_size"]:
                native += 1
            else:
                selected.append(param)
    if not selected and not native:
        raise ValueError("--adam_unet_state_fp32 kv_up found no trainable U-Net cross-attention K/V LoRA up weights")
    if selected:
        optimizer.use_fp32_state(selected)
    counts = dict(promoted=len(selected), elements=sum(p.numel() for p in selected), already_fp32=native)
    # Logging handlers can consume Python randomness in this training environment.
    print(f"AdamW8bitFast U-Net kv_up: {counts}")
    return counts
