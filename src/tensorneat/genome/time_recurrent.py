import jax
from jax import vmap, numpy as jnp
import numpy as np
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

    def network_dict(self, state, nodes, conns):
        network = super().network_dict(state, nodes, conns)
        from tensorneat.common import find_useful_nodes
        network["useful_nodes"] = find_useful_nodes(
            set(network["nodes"]),
            set(network["conns"]),
            set(self.output_idx),
        )
        return network

    def visualize(
        self,
        network,
        rotate=0,
        reverse_node_order=False,
        size=(300, 300, 300),
        color=("yellow", "white", "blue"),
        with_labels=False,
        edgecolors="k",
        arrowstyle="->",
        arrowsize=3,
        edge_color=(0.3, 0.3, 0.3),
        recurrent_edge_color=(0.8, 0.0, 0.0),
        save_path="network.svg",
        save_dpi=800,
        **kwargs,
    ):
        """
        Visualize the recurrent network.

        Because the graph may contain cycles, a standard topological layout is
        not possible.  The strategy used here is:

        1. Detect which connections are *feedforward* (no cycle if added) vs
           *recurrent* (would create a cycle, or are self-loops).
        2. Lay out the nodes using only the feedforward edges via
           ``nx.multipartite_layout`` after a layer assignment derived from
           those edges.
        3. Draw feedforward edges normally and recurrent edges as curved arcs
           in a distinct colour so they are visually distinguishable.

        Parameters
        ----------
        recurrent_edge_color : colour spec
            Colour used for recurrent (back/self-loop) edges.  Defaults to red.
        All other parameters mirror ``DefaultGenome.visualize``.
        """
        import networkx as nx
        from matplotlib import pyplot as plt

        all_conns = list(network["conns"])   # list of (in, out) tuples
        input_idx  = self.get_input_idx()
        output_idx = self.get_output_idx()
        all_nodes  = list(network["nodes"].keys())

        if not isinstance(size, tuple):
            size = (size, size, size)
        if not isinstance(color, tuple):
            color = (color, color, color)

        # ------------------------------------------------------------------
        # 1. Split connections into feedforward vs recurrent.
        #    Build a DAG greedily: try to add each edge; if it would create a
        #    cycle (or is a self-loop) it is recurrent.
        # ------------------------------------------------------------------
        ff_graph = nx.DiGraph()
        ff_graph.add_nodes_from(all_nodes)
        ff_conns = []
        rec_conns = []

        for conn in all_conns:
            src, dst = conn[0], conn[1]
            if src == dst:
                # self-loop — always recurrent
                rec_conns.append(conn)
                continue
            # Test whether adding src→dst creates a cycle in the current DAG
            if nx.has_path(ff_graph, dst, src):
                rec_conns.append(conn)
            else:
                ff_graph.add_edge(src, dst)
                ff_conns.append(conn)

        # ------------------------------------------------------------------
        # 2. Assign each node to a layer based on the feedforward DAG.
        #    Input nodes are layer 0; output nodes are the last layer;
        #    hidden nodes are placed by longest-path distance from inputs.
        # ------------------------------------------------------------------
        # Compute the longest-path layer for every node.
        layer_of = {}
        for node in nx.topological_sort(ff_graph):
            preds = list(ff_graph.predecessors(node))
            if not preds:
                layer_of[node] = 0
            else:
                layer_of[node] = max(layer_of[p] for p in preds) + 1

        # Force output nodes to the last layer so they always appear on the right.
        max_ff_layer = max(layer_of.values()) if layer_of else 0
        output_layer = max_ff_layer + 1
        for n in output_idx:
            if n in layer_of:
                layer_of[n] = output_layer

        # Collect layers into sorted lists.
        from collections import defaultdict
        layers: dict = defaultdict(list)
        for n, l in sorted(layer_of.items()):
            layers[l].append(n)

        # Sort layer indices so multipartite_layout gets them in order.
        topo_layers = [layers[l] for l in sorted(layers)]

        node2layer = {n: l for l, nodes_in_layer in enumerate(topo_layers) for n in nodes_in_layer}

        # Reorder nodes within each layer to minimise edge crossings
        # (same heuristic as DefaultGenome.visualize).
        ff_conns_set = set(ff_conns)
        subset_key = {}
        for layer_idx, nodes_in_layer in enumerate(topo_layers):
            if layer_idx == 0 or len(nodes_in_layer) == 1:
                subset_key[layer_idx] = nodes_in_layer
                continue
            prev_layer = topo_layers[layer_idx - 1]
            nodes_y = []
            for node in nodes_in_layer:
                node_y = sum(
                    y for y, prev in enumerate(prev_layer)
                    if (prev, node) in ff_conns_set
                )
                nodes_y.append(node_y)
            ordered = [n for _, n in sorted(zip(nodes_y, nodes_in_layer))]
            subset_key[layer_idx] = ordered

        if reverse_node_order:
            for li in subset_key:
                subset_key[li] = subset_key[li][::-1]

        # ------------------------------------------------------------------
        # 3. Build the full directed graph and compute positions.
        # ------------------------------------------------------------------
        G = nx.DiGraph()
        for node in all_nodes:
            if node in input_idx:
                G.add_node(node, subset=node2layer[node], size=size[0], color=color[0])
            elif node in output_idx:
                G.add_node(node, subset=node2layer[node], size=size[2], color=color[2])
            else:
                G.add_node(node, subset=node2layer[node], size=size[1], color=color[1])

        G.add_edges_from(ff_conns)
        G.add_edges_from(rec_conns)

        pos = nx.multipartite_layout(G, subset_key=subset_key)

        # Optional rotation.
        def rotate_layout(pos, angle):
            angle_rad = np.deg2rad(angle)
            cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
            return {
                n: (cos_a * x - sin_a * y, sin_a * x + cos_a * y)
                for n, (x, y) in pos.items()
            }

        rotated_pos = rotate_layout(pos, rotate)

        node_sizes  = [G.nodes[n]["size"]  for n in G.nodes]
        node_colors = [G.nodes[n]["color"] for n in G.nodes]

        # ------------------------------------------------------------------
        # 4. Draw: feedforward edges straight, recurrent edges curved.
        # ------------------------------------------------------------------
        ax = plt.gca()

        # Draw nodes + labels + feedforward edges.
        nx.draw(
            G,
            pos=rotated_pos,
            node_size=node_sizes,
            node_color=node_colors,
            with_labels=with_labels,
            edgecolors=edgecolors,
            arrowstyle=arrowstyle,
            arrowsize=arrowsize,
            edge_color=edge_color,
            edgelist=ff_conns,
            ax=ax,
        )

        # Draw recurrent edges as curved arcs in a distinct colour.
        if rec_conns:
            nx.draw_networkx_edges(
                G,
                pos=rotated_pos,
                edgelist=rec_conns,
                arrowstyle=arrowstyle,
                arrowsize=arrowsize,
                edge_color=recurrent_edge_color,
                connectionstyle="arc3,rad=0.4",
                ax=ax,
            )

        plt.savefig(save_path, dpi=save_dpi)
        plt.close()
