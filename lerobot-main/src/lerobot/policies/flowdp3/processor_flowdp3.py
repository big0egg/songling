from lerobot.processor import make_default_pre_post_processors

from .configuration_flowdp3 import FlowDP3Config


def make_flowdp3_pre_post_processors(config: FlowDP3Config, dataset_stats: dict | None = None):
    config.validate_features()
    if dataset_stats is not None:
        for key, dim in (("observation.state", 23), ("action", config.action_dim)):
            if key not in dataset_stats or any(len(dataset_stats[key][k]) != dim for k in ("mean", "std")):
                raise ValueError(f"expected {dim} statistics for {key} from the selected training view")
    return make_default_pre_post_processors(config, dataset_stats)
