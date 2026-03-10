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


class SelfRecurrentNode(DefaultNode):
    """
    A node gene that extends DefaultNode with two extra evolvable attributes:

      * ``self_weight``  — float weight of the self-loop (like bias).
      * ``recurrent``    — binary flag: 1 = self-loop active, 0 = disabled.

    Column layout (inside the nodes array):
        [index | bias | response | aggregation | activation | self_weight | recurrent]

    The effective self-loop contribution in the forward pass is:
        recurrent * self_weight * val_prev

    Input and output nodes always have their self-weight forced to 0 by
    ``SelfRecurrentGenome.transform()``, regardless of the stored value.
    """

    custom_attrs = [
        "bias", "response", "aggregation", "activation",
        "self_weight", "recurrent",
    ]

    def __init__(
        self,
        # ---- inherited DefaultNode params ----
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
        # ---- self-weight params ----
        self_weight_init_mean: float = 0.0,
        self_weight_init_std: float = 1.0,
        self_weight_mutate_power: float = 0.15,
        self_weight_mutate_rate: float = 0.2,
        self_weight_replace_rate: float = 0.015,
        self_weight_lower_bound: float = -5,
        self_weight_upper_bound: float = 5,
        # ---- recurrent flag params ----
        recurrent_default: int = 1,
        recurrent_options: Union[int, Sequence[int]] = (0, 1),
        recurrent_replace_rate: float = 0.1,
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
        self.self_weight_init_mean = self_weight_init_mean
        self.self_weight_init_std = self_weight_init_std
        self.self_weight_mutate_power = self_weight_mutate_power
        self.self_weight_mutate_rate = self_weight_mutate_rate
        self.self_weight_replace_rate = self_weight_replace_rate
        self.self_weight_lower_bound = self_weight_lower_bound
        self.self_weight_upper_bound = self_weight_upper_bound

        assert recurrent_default in (0, 1), "recurrent_default must be 0 or 1"
        self.recurrent_default = recurrent_default

        # normalize: accept a bare int (e.g. 1) or a sequence (e.g. [0, 1])
        if isinstance(recurrent_options, int):
            recurrent_options = [recurrent_options]
        recurrent_options = list(recurrent_options)
        assert all(v in (0, 1) for v in recurrent_options), "recurrent_options values must be 0 or 1"
        assert recurrent_default in recurrent_options, "recurrent_default must be in recurrent_options"
        self.recurrent_options = np.array(recurrent_options)
        self.recurrent_replace_rate = recurrent_replace_rate

    # ------------------------------------------------------------------
    # Gene interface overrides
    # ------------------------------------------------------------------

    def new_identity_attrs(self, state):
        base = super().new_identity_attrs(state)  # [bias, res, agg, act]
        return jnp.append(base, jnp.array([0.0, self.recurrent_default], dtype=jnp.float32))

    def new_random_attrs(self, state, randkey):
        k1, k2, k3 = jax.random.split(randkey, 3)
        base = super().new_random_attrs(state, k1)  # [bias, res, agg, act]

        sw = (
            jax.random.normal(k2, ()) * self.self_weight_init_std
            + self.self_weight_init_mean
        )
        sw = jnp.clip(sw, self.self_weight_lower_bound, self.self_weight_upper_bound)

        recurrent = jax.random.choice(k3, self.recurrent_options).astype(jnp.float32)

        return jnp.append(base, jnp.array([sw, recurrent]))

    def mutate(self, state, randkey, attrs):
        k1, k2, k3 = jax.random.split(randkey, 3)
        base_attrs = attrs[:4]   # bias, res, agg, act
        sw = attrs[4]
        recurrent = attrs[5]

        mutated_base = super().mutate(state, k1, base_attrs)

        sw = mutate_float(
            k2,
            sw,
            self.self_weight_init_mean,
            self.self_weight_init_std,
            self.self_weight_mutate_power,
            self.self_weight_mutate_rate,
            self.self_weight_replace_rate,
        )
        sw = jnp.clip(sw, self.self_weight_lower_bound, self.self_weight_upper_bound)

        recurrent = mutate_int(k3, recurrent, self.recurrent_options, self.recurrent_replace_rate)

        return jnp.append(mutated_base, jnp.array([sw, recurrent]))
    
    def forward(self, state, attrs, inputs, is_output_node=False):
        bias, res, agg, act, sw, recurrent = attrs

        z = apply_aggregation(agg, inputs, self.aggregation_options)
        z = bias + res * z

        # the last output node should not be activated
        z = jax.lax.cond(
            is_output_node, lambda: z, lambda: apply_activation(act, z, self.activation_options)
        )

        return z

    def distance(self, state, attrs1, attrs2):
        base_dist = super().distance(state, attrs1[:4], attrs2[:4])
        sw_dist = jnp.abs(attrs1[4] - attrs2[4])
        recurrent_dist = (attrs1[5] != attrs2[5]).astype(jnp.float32)
        return base_dist + sw_dist + recurrent_dist

    def repr(self, state, node, precision=2, idx_width=3, func_width=8):
        s = super().repr(state, node[:5], precision=precision, idx_width=idx_width, func_width=func_width)
        sw = round(float(node[self.length - 2]), precision)
        rec = int(round(float(node[self.length - 1])))
        # super().repr ends with ')', strip it and append the extra fields
        return s.rstrip(")") + f", self_weight={sw:<{precision+3}}, recurrent={rec})"

    def to_dict(self, state, node):
        d = super().to_dict(state, node[:5])
        d["self_weight"] = float(node[self.length - 2])
        d["recurrent"] = int(round(float(node[self.length - 1])))
        return d
