import jax
from jax import vmap, numpy as jnp
from .utils import unflatten_conns

from .base import BaseGenome
from .gene import DefaultNode, DefaultConn
from .operations import DefaultMutation, DefaultCrossover, DefaultDistance
from .utils import unflatten_conns, extract_gene_attrs

from tensorneat.common import (
    topological_sort,
    I_INF,
    attach_with_inf,
)


class SelfRecurrentGenome(BaseGenome):
    """
    A genome that combines:
      - Feedforward data flow within each timestep (topological order, like DefaultGenome),
        so signals propagate through the full network depth in a single step.
      - A per-node self-loop carrying each node's own value from the previous timestep
        as an additional input, giving every node persistent memory.

    The self-loop weight is an evolvable parameter stored alongside each node's
    other attributes in a companion array ``self_weights`` (shape: ``(max_nodes,)``).

    Forward pass signature:
        outputs, new_vals = genome.forward(state, transformed, inputs, vals)

    ``vals`` must be initialised with ``genome.make_vals()`` at episode start and
    passed back in on every subsequent call (exactly like TimeRecurrentGenome).
    """

    network_type = "self_recurrent"

    def __init__(
        self,
        num_inputs: int,
        num_outputs: int,
        max_nodes=50,
        max_conns=100,
        node_gene=DefaultNode(),
        conn_gene=DefaultConn(),
        mutation=DefaultMutation(),
        crossover=DefaultCrossover(),
        distance=DefaultDistance(),
        output_transform=None,
        input_transform=None,
        init_hidden_layers=(),
        self_weight_init: float = 0.0,
    ):
        """
        Parameters
        ----------
        self_weight_init : float
            Initial value for every node's self-loop weight.  Defaults to 0.0
            (no self-recurrence at the start of evolution).  The weights are
            stored in ``transformed`` and are therefore subject to the normal
            genome mutation machinery via the overridden ``transform`` method.
        """
        super().__init__(
            num_inputs,
            num_outputs,
            max_nodes,
            max_conns,
            node_gene,
            conn_gene,
            mutation,
            crossover,
            distance,
            output_transform,
            input_transform,
            init_hidden_layers,
        )
        self.self_weight_init = self_weight_init

    # ------------------------------------------------------------------
    # Genome interface
    # ------------------------------------------------------------------

    def transform(self, state, nodes, conns):
        """
        Pre-compute everything that is fixed for a given genome, so that
        ``forward`` can be JIT-compiled efficiently.

        Returns
        -------
        (cal_seqs, nodes, conns, u_conns, self_weights)
            cal_seqs      : topological order of node slots (I_INF = empty)
            nodes         : raw node array  (max_nodes, node_gene.length)
            conns         : raw conn array  (max_conns, conn_gene.length)
            u_conns       : unflattened adjacency  (max_nodes, max_nodes)
            self_weights  : per-node self-loop weight  (max_nodes,)
        """
        u_conns = unflatten_conns(nodes, conns)
        conn_exist = u_conns != I_INF
        cal_seqs = topological_sort(nodes, conn_exist)

        # Self-loop weights: one scalar per node slot.
        # Initialise to self_weight_init for valid nodes, NaN for empty slots.
        valid_mask = ~jnp.isnan(nodes[:, 0])
        self_weights = jnp.where(valid_mask, self.self_weight_init, jnp.nan)

        return cal_seqs, nodes, conns, u_conns, self_weights

    def make_vals(self):
        """Return the initial recurrent state vector (all NaN = no history)."""
        return jnp.full((self.max_nodes,), jnp.nan)

    def reset(self, vals):
        """Reset recurrent state to the all-NaN initial state."""
        return self.make_vals()

    def forward(self, state, transformed, inputs, vals):
        """
        Single-timestep forward pass.

        Parameters
        ----------
        state       : pipeline State
        transformed : output of ``transform``
        inputs      : observation vector  (num_inputs,)
        vals        : recurrent state from the previous call  (max_nodes,)
                      Use ``make_vals()`` for the very first call of an episode.

        Returns
        -------
        outputs   : jnp.ndarray  (num_outputs,)
        new_vals  : jnp.ndarray  (max_nodes,)  — pass back in on the next call
        """
        cal_seqs, nodes, conns, u_conns, self_weights = transformed

        if self.input_transform is not None:
            inputs = self.input_transform(inputs)

        # Pre-extract all node and connection attributes once (outside the loop).
        nodes_attrs = vmap(extract_gene_attrs, in_axes=(None, 0))(self.node_gene, nodes)
        conns_attrs = vmap(extract_gene_attrs, in_axes=(None, 0))(self.conn_gene, conns)

        # Start with a fresh value buffer; inject the current inputs.
        cur_vals = jnp.full((self.max_nodes,), jnp.nan)
        cur_vals = cur_vals.at[self.input_idx].set(inputs)

        def cond_fun(carry):
            cur_vals, idx = carry
            return (idx < self.max_nodes) & (cal_seqs[idx] != I_INF)

        def body_func(carry):
            cur_vals, idx = carry
            i = cal_seqs[idx]

            def input_node():
                # Input nodes: value already set above; nothing to compute.
                return cur_vals

            def otherwise():
                # ---- feedforward inputs (from the current pass) ----
                conn_indices = u_conns[:, i]
                hit_attrs = attach_with_inf(conns_attrs, conn_indices)
                ff_ins = vmap(self.conn_gene.forward, in_axes=(None, 0, 0))(
                    state, hit_attrs, cur_vals
                )
                # ff_ins shape: (max_nodes,)  — NaN where no connection exists

                # ---- self-loop input (from the previous timestep) ----
                # self_weights[i] * vals[i]:  NaN if node had no value last step,
                # which the aggregation will then correctly ignore.
                self_in = self_weights[i] * vals[i]

                # Append the self-loop contribution as an extra input element.
                all_ins = jnp.append(ff_ins, self_in)

                # ---- node activation ----
                z = self.node_gene.forward(
                    state,
                    nodes_attrs[i],
                    all_ins,
                    is_output_node=jnp.isin(nodes[i, 0], self.output_idx),
                )

                return cur_vals.at[i].set(z)

            cur_vals = jax.lax.cond(
                jnp.isin(i, self.input_idx), input_node, otherwise
            )
            return cur_vals, idx + 1

        new_vals, _ = jax.lax.while_loop(cond_fun, body_func, (cur_vals, 0))

        if self.output_transform is None:
            return new_vals[self.output_idx], new_vals
        else:
            return self.output_transform(new_vals[self.output_idx]), new_vals

    def sympy_func(self, state, network, precision=3):
        raise ValueError("sympy_func is not supported for SelfRecurrentGenome.")

    def visualize(self, network):
        raise ValueError("visualize is not supported for SelfRecurrentGenome.")
