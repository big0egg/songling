# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Songling: importing the policy registry must not compile optional Praxis kernels.
from typing import TYPE_CHECKING

from .configuration_praxis import PraxisConfig
from .processor_praxis import make_praxis_pre_post_processors

if TYPE_CHECKING:
    from .modeling_praxis import PraxisPolicy


def __getattr__(name: str):
    if name == "PraxisPolicy":
        from .modeling_praxis import PraxisPolicy

        return PraxisPolicy
    raise AttributeError(name)


__all__ = ["PraxisConfig", "PraxisPolicy", "make_praxis_pre_post_processors"]
