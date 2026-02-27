import jax
from jax import vmap, numpy as jnp
from .utils import unflatten_conns

from .base import BaseGenome
from .gene import DefaultNode, DefaultConn
from .operations import DefaultMutation, DefaultCrossover, DefaultDistance
from .utils import unflatten_conns, extract_gene_attrs, extract_gene_attrs

from tensorneat.common import attach_with_inf

class TimeRecurrentGenome(BaseGenome):
    """Default genome class, with the same behavior as the NEAT-Python"""

    network_type = "recurrent"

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
    ):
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

    def transform(self, state, nodes, conns):
        u_conns = unflatten_conns(nodes, conns)
        return nodes, conns, u_conns

    def make_vals(self):
        """Create the initial (reset) recurrent state vector."""
        return jnp.full((self.max_nodes,), jnp.nan)

    def reset(self, vals):
        """Return a fresh recurrent state vector (all NaN), ignoring the old one."""
        return self.make_vals()

    def forward(self, state, transformed, inputs, vals):
        """
        Run a single forward pass.

        Parameters
        ----------
        vals : jnp.ndarray
            The recurrent state from the previous call (shape: ``(max_nodes,)``).
            Obtain the initial state with ``genome.make_vals()``, and reset it
            at any time with ``genome.reset(vals)``.

        Returns
        -------
        outputs : jnp.ndarray
        new_vals : jnp.ndarray
            Updated recurrent state to pass into the next ``forward`` call.
        """
        nodes, conns, u_conns = transformed

        nodes_attrs = vmap(extract_gene_attrs, in_axes=(None, 0))(self.node_gene, nodes)
        conns_attrs = vmap(extract_gene_attrs, in_axes=(None, 0))(self.conn_gene, conns)
        expand_conns_attrs = attach_with_inf(conns_attrs, u_conns)

        # set input values
        vals = vals.at[self.input_idx].set(inputs)

        # calculate connections
        node_ins = vmap(
            vmap(self.conn_gene.forward, in_axes=(None, 0, None)),
            in_axes=(None, 0, 0),
        )(state, expand_conns_attrs, vals)

        # calculate nodes
        is_output_nodes = jnp.isin(nodes[:, 0], self.output_idx)
        new_vals = vmap(self.node_gene.forward, in_axes=(None, 0, 0, 0))(
            state, nodes_attrs, node_ins.T, is_output_nodes
        )

        if self.output_transform is None:
            return new_vals[self.output_idx], new_vals
        else:
            return self.output_transform(new_vals[self.output_idx]), new_vals

    def sympy_func(self, state, network, precision=3):
        raise ValueError("Sympy function is not supported for Recurrent Network!")

    def visualize(self, network):
        raise ValueError("Visualize function is not supported for Recurrent Network!")
