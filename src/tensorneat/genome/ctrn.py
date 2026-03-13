import jax
from jax import vmap, numpy as jnp
import numpy as np
from .utils import unflatten_conns

from .base import BaseGenome
from .gene import DefaultNode, DefaultConn, CTRNode
from .operations import DefaultMutation, DefaultCrossover, DefaultDistance, ModifiedMutation
from .utils import unflatten_conns, extract_gene_attrs, extract_gene_attrs

from tensorneat.common import attach_with_inf

class CTRNGenome(BaseGenome):
    """Default genome class, with the same behavior as the NEAT-Python"""

    network_type = "recurrent"

    def __init__(
        self,
        num_inputs: int,
        num_outputs: int,
        max_nodes=50,
        max_conns=100,
        node_gene=CTRNode(),
        conn_gene=DefaultConn(),
        mutation=ModifiedMutation(),
        crossover=DefaultCrossover(),
        distance=DefaultDistance(),
        output_transform=None,
        input_transform=None,
        init_hidden_layers=(),
        dt=0.01,
        output_dynamics=False,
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

        self.dt = dt
        # If True, output nodes follow CTRNN dynamics like hidden nodes.
        # If False, output nodes are purely feedforward: out = bias + W*y (no ODE integration).
        self.output_dynamics = output_dynamics

    def transform(self, state, nodes, conns):
        u_conns = unflatten_conns(nodes, conns)
        tau_col   = self.node_gene.length - 1
        tau = nodes[:, tau_col]
        return nodes, conns, u_conns, tau

    def make_vals(self):
        """Create the initial (reset) node potential."""
        return jnp.full((self.max_nodes,), 0.0)

    def reset(self, vals):
        """Return a fresh recurrent state vector (all 0), ignoring the old one."""
        return self.make_vals()

    def forward(self, state, transformed, inputs, vals):
        nodes, conns, u_conns, tau = transformed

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
        potential_input = vmap(self.node_gene.forward, in_axes=(None, 0, 0, 0))(
            state, nodes_attrs, node_ins.T, is_output_nodes
        )

        gradient = (-vals + potential_input)/(tau*self.dt) 
        new_vals = vals + self.dt * gradient

        # Restore input node values (don't apply CTRNN dynamics to inputs)
        new_vals = new_vals.at[self.input_idx].set(inputs)

        if not self.output_dynamics:
            # Output nodes bypass the ODE: their value is directly potential_input
            new_vals = new_vals.at[self.output_idx].set(potential_input[self.output_idx])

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
