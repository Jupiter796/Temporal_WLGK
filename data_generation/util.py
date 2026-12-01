from pathlib import Path


def graph2TUdata(graphs, labels=None, *, path_dir):
    """Export the graphs and labels as temporal TU tables."""
    directory = Path(path_dir)
    dataset_name = directory.resolve().name
    directory.mkdir(parents=True, exist_ok=True)
    edges = []
    edge_times = []
    graph_indicators = []
    node_labels = []
    if labels is None:
        graph_labels = [0] * len(graphs)
    else:
        graph_labels = labels
    total_node_count = 0
    for idx, g in enumerate(graphs):
        for u, v in g.edges():
            edges.append((u + 1 + total_node_count, v + 1 + total_node_count))
            edge_times.append(g.edges[u, v]['time'])
        for n in g.nodes():
            if g.nodes[n]['infected']:
                node_labels.append((0, 0, g.nodes[n]['infection_time'], 1))
            else:
                node_labels.append((0, 0))
            graph_indicators.append(idx + 1)
        total_node_count += len(g.nodes())
    with (directory / f'{dataset_name}_A.txt').open('w', encoding='utf-8') as f:
        for e in edges:
            f.write(f'{e[0]}, {e[1]}' + '\n')
    with (directory / f'{dataset_name}_graph_indicator.txt').open('w', encoding='utf-8') as f:
        for num in graph_indicators:
            f.write(str(num) + '\n')
    with (directory / f'{dataset_name}_edge_attributes.txt').open('w', encoding='utf-8') as f:
        for t in edge_times:
            f.write(str(t) + '\n')
    with (directory / f'{dataset_name}_graph_labels.txt').open('w', encoding='utf-8') as f:
        for num in graph_labels:
            f.write(str(num) + '\n')
    with (directory / f'{dataset_name}_node_labels.txt').open('w', encoding='utf-8') as f:
        for nl in node_labels:
            if len(nl) == 4:
                f.write(f'{nl[0]}, {nl[1]}, {nl[2]}, {nl[3]}' + '\n')
            else:
                f.write(f'{nl[0]}, {nl[1]}' + '\n')
