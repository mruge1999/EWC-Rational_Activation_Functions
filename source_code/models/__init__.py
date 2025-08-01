from .mlp import MLP
from .ewc import EWC
from .ewc_corrected_anchor import EWC_CorrectedAnchor
from .base_net import Net
from .configured_models import (
    build_rational_ewc,
    build_rational_ewc_corrected,
    build_rational_mlp,
    build_static_ewc,
    build_static_ewc_corrected,
    build_static_mlp,
    build_rational_ewc_corrected_without_anchoring_activation_function,
    build_rational_ewc_without_anchoring_activation_function,
)
