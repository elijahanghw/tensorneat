from typing import Optional, Union, Sequence, Callable

import numpy as np
import jax, jax.numpy as jnp

from tensorneat.common import (
    ACT,
    AGG,
    mutate_float,
    mutate_int,
    apply_activation,
    apply_aggregation,
)

from .default import DefaultNode


class CTRNode(DefaultNode):
    """
    A node gene that extends DefaultNode with one extra evolvable attributes:

    Column layout (inside the nodes array):
        [index | bias | response | aggregation | activation | tau ]
    """

    custom_attrs = [
        "bias", "response", "aggregation", "activation",
        "tau",
    ]

    def __init__(
        self,
        bias_init_mean: float = 0.0,
        bias_init_std: float = 1.0,
        bias_mutate_power: float = 0.15,
        bias_mutate_rate: float = 0.2,
        bias_replace_rate: float = 0.015,
        bias_lower_bound: float = -5,
        bias_upper_bound: float = 5,
        response_init_mean: float = 1.0,
        response_init_std: float = 0.0,
        response_mutate_power: float = 0.15,
        response_mutate_rate: float = 0.2,
        response_replace_rate: float = 0.015,
        response_lower_bound: float = -5,
        response_upper_bound: float = 5,
        aggregation_default: Optional[Callable] = None,
        aggregation_options: Union[Callable, Sequence[Callable]] = AGG.sum,
        aggregation_replace_rate: float = 0.1,
        activation_default: Optional[Callable] = None,
        activation_options: Union[Callable, Sequence[Callable]] = ACT.sigmoid,
        activation_replace_rate: float = 0.1,
        self_tau_init_mean: float = 0.01,
        self_tau_init_std: float = 0.05,
        self_tau_mutate_power: float = 0.15,
        self_tau_mutate_rate: float = 0.2,
        self_tau_replace_rate: float = 0.015,
        self_tau_lower_bound: float = 0.005,
        self_tau_upper_bound: float = 0.1,
    ):
        super().__init__(
            bias_init_mean=bias_init_mean,
            bias_init_std=bias_init_std,
            bias_mutate_power=bias_mutate_power,
            bias_mutate_rate=bias_mutate_rate,
            bias_replace_rate=bias_replace_rate,
            bias_lower_bound=bias_lower_bound,
            bias_upper_bound=bias_upper_bound,
            response_init_mean=response_init_mean,
            response_init_std=response_init_std,
            response_mutate_power=response_mutate_power,
            response_mutate_rate=response_mutate_rate,
            response_replace_rate=response_replace_rate,
            response_lower_bound=response_lower_bound,
            response_upper_bound=response_upper_bound,
            aggregation_default=aggregation_default,
            aggregation_options=aggregation_options,
            aggregation_replace_rate=aggregation_replace_rate,
            activation_default=activation_default,
            activation_options=activation_options,
            activation_replace_rate=activation_replace_rate,
        )
        self.self_tau_init_mean = self_tau_init_mean
        self.self_tau_init_std = self_tau_init_std
        self.self_tau_mutate_power = self_tau_mutate_power
        self.self_tau_mutate_rate = self_tau_mutate_rate
        self.self_tau_replace_rate = self_tau_replace_rate
        self.self_tau_lower_bound = self_tau_lower_bound
        self.self_tau_upper_bound = self_tau_upper_bound


    def new_identity_attrs(self, state):
        base = super().new_identity_attrs(state)  # [bias, res, agg, act]
        return jnp.append(base, jnp.array([0.0, self.recurrent_default], dtype=jnp.float32))

    def new_random_attrs(self, state, randkey):
        k1, k2 = jax.random.split(randkey, 3)
        base = super().new_random_attrs(state, k1)  # [bias, res, agg, act]

        tau = (
            jax.random.normal(k2, ()) * self.self_tau_init_std
            + self.self_tau_init_mean
        )
        tau = jnp.clip(tau, self.self_tau_lower_bound, self.self_tau_upper_bound)


        return jnp.append(base, jnp.array([tau]))

    def mutate(self, state, randkey, attrs):
        k1, k2 = jax.random.split(randkey, 3)
        base_attrs = attrs[:4]   # bias, res, agg, act
        tau = attrs[4]

        mutated_base = super().mutate(state, k1, base_attrs)

        tau = mutate_float(
            k2,
            tau,
            self.self_tau_init_mean,
            self.self_tau_init_std,
            self.self_tau_mutate_power,
            self.self_tau_mutate_rate,
            self.self_tau_replace_rate,
        )
        tau = jnp.clip(tau, self.self_tau_lower_bound, self.self_tau_upper_bound)

        return jnp.append(mutated_base, jnp.array([tau]))
    
    def forward(self, state, attrs, inputs, is_output_node=False):
        bias, res, agg, act, tau = attrs

        z = apply_aggregation(agg, inputs, self.aggregation_options)
        z = bias + res * z

        # the last output node should not be activated
        z = jax.lax.cond(
            is_output_node, lambda: z, lambda: apply_activation(act, z, self.activation_options)
        )

        return z

    def distance(self, state, attrs1, attrs2):
        base_dist = super().distance(state, attrs1[:4], attrs2[:4])
        tau_dist = jnp.abs(attrs1[4] - attrs2[4])
        return base_dist + tau_dist

    def repr(self, state, node, precision=2, idx_width=3, func_width=8):
        s = super().repr(state, node[:4], precision=precision, idx_width=idx_width, func_width=func_width)
        tau = round(float(node[self.length - 2]), precision)
        # super().repr ends with ')', strip it and append the extra fields
        return s.rstrip(")") + f", tau={tau:<{precision+3}})"

    def to_dict(self, state, node):
        d = super().to_dict(state, node[:5])
        d["tau"] = float(node[self.length - 2])
        return d
