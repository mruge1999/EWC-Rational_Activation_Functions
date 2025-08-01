from .base_net import Net
from .ewc import EWC
from .mlp import MLP
from .ewc_corrected_anchor import EWC_CorrectedAnchor

import constants

import torch.nn.functional as F
import torch.nn as nn
from rational.torch import Rational


def build_static_mlp(lr):
    return MLP(
        net=Net([28 * 28, 512, 10], [F.leaky_relu]),
        lr=lr,
        name="LReLU",
    )


def build_rational_mlp(lr):
    return MLP(
        net=Net(
            [28 * 28, 512, 10],
            nn.ModuleList([Rational(approx_func="leaky_relu", cuda=constants.CUDA)]),
        ),
        lr=lr,
        name="R-LReLU",
    )


def build_static_ewc(lr, lambda_ewc):
    return EWC(
        net=Net([28 * 28, 512, 10], [F.leaky_relu]),
        lr=lr,
        lambda_ewc=lambda_ewc,
        name="LReLU+EWC",
    )


def build_rational_ewc(lr, lambda_ewc):
    return EWC(
        net=Net(
            [28 * 28, 512, 10],
            nn.ModuleList([Rational(approx_func="leaky_relu", cuda=constants.CUDA)]),
        ),
        lr=lr,
        lambda_ewc=lambda_ewc,
        name="R+EWC",
    )


def build_rational_ewc_without_anchoring_activation_function(lr, lambda_ewc):
    return EWC(
        net=Net(
            [28 * 28, 512, 10],
            nn.ModuleList([Rational(approx_func="leaky_relu", cuda=constants.CUDA)]),
        ),
        lr=lr,
        lambda_ewc=lambda_ewc,
        name="R+EWC-nonact",
        exclude_activation_params=True,
    )


def build_static_ewc_corrected(lr, lambda_ewc):
    return EWC_CorrectedAnchor(
        net=Net([28 * 28, 512, 10], [F.leaky_relu]),
        lr=lr,
        lambda_ewc=lambda_ewc,
        name="LReLU+EWC*",
    )


def build_rational_ewc_corrected(lr, lambda_ewc):
    return EWC_CorrectedAnchor(
        net=Net(
            [28 * 28, 512, 10],
            nn.ModuleList([Rational(approx_func="leaky_relu", cuda=constants.CUDA)]),
        ),
        lr=lr,
        lambda_ewc=lambda_ewc,
        name="R+EWC*",
    )


def build_rational_ewc_corrected_without_anchoring_activation_function(lr, lambda_ewc):
    return EWC_CorrectedAnchor(
        net=Net(
            [28 * 28, 512, 10],
            nn.ModuleList([Rational(approx_func="leaky_relu", cuda=constants.CUDA)]),
        ),
        lr=lr,
        lambda_ewc=lambda_ewc,
        name="R+EWC*-nonact",
        exclude_activation_params=True,
    )
