import jax
from jax import vmap, numpy as jnp
import numpy as np

from .base import BaseGenome
from .gene import DefaultConn
from .gene.node.self_recurrent import SelfRecurrentNode
from .operations import DefaultMutation, DefaultCrossover, DefaultDistance
from .utils import unflatten_conns, extract_gene_attrs

from tensorneat.common import (
    topological_sort,
    topological_sort_python,
    find_useful_nodes,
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
        node_gene=SelfRecurrentNode(),
        conn_gene=DefaultConn(),
        mutation=DefaultMutation(),
        crossover=DefaultCrossover(),
        distance=DefaultDistance(),
        output_transform=None,
        input_transform=None,
        init_hidden_layers=(),
    ):
        """
        Parameters
        ----------
        node_gene : SelfRecurrentNode (or compatible subclass), optional
            Defaults to ``SelfRecurrentNode()``.  The node gene must expose a
            ``self_weight`` column as its last custom attribute so that
            ``transform()`` can read evolved self-loop weights from the nodes
            array.  Use the constructor params of ``SelfRecurrentNode`` to tune
            the init distribution and mutation rates for the self-weight.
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
                            Non-zero only for hidden nodes (input/output → 0).
        """
        u_conns = unflatten_conns(nodes, conns)
        conn_exist = u_conns != I_INF
        cal_seqs = topological_sort(nodes, conn_exist)

        # Read the evolved self_weight and recurrent flag from the node array.
        # Column layout: [index | bias | response | aggregation | activation | self_weight | recurrent]
        # self_weight is at index (length - 2), recurrent flag at (length - 1).
        self_weight_col = self.node_gene.length - 2
        recurrent_col   = self.node_gene.length - 1
        self_weights = nodes[:, self_weight_col]
        recurrent    = nodes[:, recurrent_col]

        # Gate: effective weight = recurrent_flag * self_weight
        self_weights = recurrent * self_weights

        # Zero out self-weights for input and output nodes — only hidden nodes
        # should carry recurrent state.
        node_indices = nodes[:, 0]  # the node key / id stored in column 0
        is_input = jnp.isin(node_indices, jnp.array(self.input_idx))
        is_output = jnp.isin(node_indices, jnp.array(self.output_idx))
        self_weights = jnp.where(is_input | is_output, 0.0, self_weights)
        # Also zero empty slots (NaN node key → NaN self_weight; treat as 0).
        self_weights = jnp.where(jnp.isnan(self_weights), 0.0, self_weights)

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

    def network_dict(self, state, nodes, conns):
        network = super().network_dict(state, nodes, conns)
        topo_order, topo_layers = topological_sort_python(
            set(network["nodes"]), set(network["conns"])
        )
        network["topo_order"] = topo_order
        network["topo_layers"] = topo_layers
        network["useful_nodes"] = find_useful_nodes(
            set(network["nodes"]),
            set(network["conns"]),
            set(self.output_idx)
        )
        return network

    def visualize(self,
        network,
        rotate=0,
        reverse_node_order=False,
        size=(300, 300, 300),
        color=("yellow", "white", "blue", "green"),
        with_labels=False,
        edgecolors="k",
        arrowstyle="->",
        arrowsize=3,
        edge_color=(0.3, 0.3, 0.3),
        save_path="network.svg",
        save_dpi=800,
        **kwargs,
    ):
        import networkx as nx
        from matplotlib import pyplot as plt

        conns_list = list(network["conns"])
        input_idx = self.get_input_idx()
        output_idx = self.get_output_idx()

        topo_order, topo_layers = network["topo_order"], network["topo_layers"]
        node2layer = {
            node: layer for layer, nodes in enumerate(topo_layers) for node in nodes
        }

        # reorder nodes in each layer to make them more compact
        subset_key = {}
        for layer, nodes in enumerate(topo_layers):
            if layer == 0 or len(nodes) == 1:
                subset_key[layer] = nodes
                continue
            nodes_y = []
            for node in nodes:
                node_y = 0
                for y, last_node in enumerate(topo_layers[layer-1]):
                    if (last_node, node) in conns_list:
                        node_y += y
                nodes_y.append(node_y)
            nodes = [node for _, node in sorted(zip(nodes_y, nodes))]
            subset_key[layer] = nodes

        if reverse_node_order:
            for layer, nodes in subset_key.items():
                subset_key[layer] = nodes[::-1]

        G = nx.DiGraph()

        if not isinstance(size, tuple):
            size = (size, size, size)
        if not isinstance(color, tuple):
            color = (color, color, color, color)

        for node in topo_order:
            if node in input_idx:
                G.add_node(node, subset=node2layer[node], size=size[0], color=color[0])
            elif node in output_idx:
                G.add_node(node, subset=node2layer[node], size=size[2], color=color[2])
            else:
                # Hidden node: green if recurrent flag is set, white otherwise.
                is_recurrent = network["nodes"][node].get("recurrent", 0) == 1
                hidden_color = color[3] if is_recurrent else color[1]
                G.add_node(node, subset=node2layer[node], size=size[1], color=hidden_color)

        for conn in conns_list:
            G.add_edge(conn[0], conn[1])
        pos = nx.multipartite_layout(G, subset_key=subset_key)

        # if layout == "spring":
        #     pos = nx.spring_layout(G, pos = pos, fixed=input_idx + output_idx, weight=None)
        # elif layout == "spectral":
        #     pos = nx.spectral_layout(G, weight=None)

        def rotate_layout(pos, angle):
            angle_rad = np.deg2rad(angle)
            cos_angle, sin_angle = np.cos(angle_rad), np.sin(angle_rad)
            rotated_pos = {}
            for node, (x, y) in pos.items():
                rotated_pos[node] = (
                    cos_angle * x - sin_angle * y,
                    sin_angle * x + cos_angle * y,
                )
            return rotated_pos

        rotated_pos = rotate_layout(pos, rotate)

        node_sizes = [n["size"] for n in G.nodes.values()]
        node_colors = [n["color"] for n in G.nodes.values()]

        # for layer, nodes in enumerate(topo_layers):
        #     if layer < 2 or len(nodes) == 0:
        #         continue
        #     arc_edges_posi, arc_edges_nega = [], []
        #     for node in nodes:
        #         for input_node in input_idx:
        #             if (input_node, node) not in conns_list:
        #                 continue
        #             relative_pos = pos[input_node] - pos[node]
        #             relative_pos = relative_pos[0] * relative_pos[1]
        #             if relative_pos > 0:
        #                 arc_edges_posi.append((input_node, node))
        #             else:
        #                 arc_edges_nega.append((input_node, node))
        #     if len(arc_edges_posi) > 0:
        #         nx.draw_networkx_edges(
        #             G,
        #             pos=rotated_pos,
        #             edgelist=arc_edges_posi,
        #             arrowstyle=arrowstyle,
        #             arrowsize=arrowsize,
        #             edge_color=edge_color,
        #             connectionstyle="arc3,rad=0.5"
        #         )
        #         G.remove_edges_from(arc_edges_posi)
        #     if len(arc_edges_nega) > 0:
        #         nx.draw_networkx_edges(
        #             G,
        #             pos=rotated_pos,
        #             edgelist=arc_edges_nega,
        #             arrowstyle=arrowstyle,
        #             arrowsize=arrowsize,
        #             edge_color=edge_color,
        #             connectionstyle="arc3,rad=-0.5"
        #         )
        #         G.remove_edges_from(arc_edges_nega)

        nx.draw(
            G,
            pos=rotated_pos,
            node_size=node_sizes,
            node_color=node_colors,
            with_labels=with_labels,
            edgecolors=edgecolors,
            arrowstyle=arrowstyle,
            arrowsize=arrowsize,
            edge_color=edge_color
        )
        plt.savefig(save_path, dpi=save_dpi)
        plt.close()


