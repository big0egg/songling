from lerobot.common.piper import ACTION_NAMES, GRIP
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    RelativeActionsProcessorStep,
    make_default_policy_processor_steps,
    make_default_pre_post_processors,
    make_policy_processor_pipelines,
)

from .configuration_flowdp3 import FlowDP3Config


def make_flowdp3_pre_post_processors(config: FlowDP3Config, dataset_stats: dict | None = None):
    config.validate_features()
    if dataset_stats is not None:
        for key, dim in (("observation.state", 23), ("action", config.action_dim)):
            if key not in dataset_stats or any(len(dataset_stats[key][k]) != dim for k in ("mean", "std")):
                raise ValueError(f"expected {dim} statistics for {key} from the selected training view")
    if config.joint_mode == "absolute":
        return make_default_pre_post_processors(config, dataset_stats)

    # Cache the raw q(t) once per chunk. The RTC worker also uses this step to
    # express the unexecuted absolute prefix relative to the new observation.
    relative = RelativeActionsProcessorStep(
        enabled=True,
        action_names=list(ACTION_NAMES[config.action_key]),
        exclude_joints=list(GRIP),
        reference_index=config.n_obs_steps - 1,
    )
    absolute = AbsoluteActionsProcessorStep(enabled=True, relative_step=relative)
    steps = make_default_policy_processor_steps(config, dataset_stats)
    return make_policy_processor_pipelines(
        input_steps=[
            steps.rename_observations,
            steps.add_batch_dim,
            steps.to_device,
            relative,
            steps.normalize,
        ],
        output_steps=[steps.unnormalize, absolute, steps.to_cpu],
    )
