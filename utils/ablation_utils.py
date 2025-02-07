from functools import partial


def generate_with_ablation(model, sae, prompt, ablation_features, temperature=1, max_new_tokens=20):
    """
    Generate the modified text based on the ablated feature.
    """
    def ablate_feature_hook(feature_activations, hook, feature_ids, position=None):
        if position is None:
            feature_activations[:, :, feature_ids] = 0
        else:
            feature_activations[:, position, feature_ids] = 0

        return feature_activations

    sae.use_error_term = True
    ablation_hook = partial(ablate_feature_hook, feature_ids=ablation_features)

    model.add_sae(sae)
    hook_point = sae.cfg.hook_name + ".hook_sae_acts_post"
    model.add_hook(hook_point, ablation_hook, "fwd")

    modified_text = model.generate(
        prompt,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        stop_at_eos=True,
        prepend_bos=sae.cfg.prepend_bos,
    )

    model.reset_hooks()
    model.reset_saes()

    return modified_text
