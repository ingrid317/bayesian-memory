import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


CONTROLLED_USER = "test_user"


def update_graph(graph, observations):
    """Add each eligible observation ID at most once across the graph."""
    processed_ids = {
        observation_id
        for targets in graph.values()
        for edge in targets.values()
        for observation_id in edge["observations"]
    }
    added = 0
    for observation in observations:
        if observation["eligible_for_used_wrong_score"] is not True:
            continue
        observation_id = observation["observation_id"]
        if observation_id in processed_ids:
            continue

        source = observation["from_expression"]
        target = observation["to_expression"]
        edge = graph.setdefault(source, {}).setdefault(target, {
            "from_expression": source,
            "to_expression": target,
            "used_wrong_score": 0,
            "observations": {},
        })
        edge["observations"][observation_id] = observation.copy()
        edge["used_wrong_score"] += 1
        processed_ids.add(observation_id)
        added += 1
    return added


def retrieve(graph, expression):
    """Return the outgoing edges in score order and their combined score."""
    edges = sorted(
        graph.get(expression, {}).values(),
        key=lambda edge: (-edge["used_wrong_score"], edge["to_expression"]),
    )
    return {
        "expression": expression,
        "used_wrong_score": sum(edge["used_wrong_score"] for edge in edges),
        "corrections": edges,
    }


def load_graph(path):
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))[CONTROLLED_USER]


def save_graph(path, graph):
    """Write a complete snapshot before replacing the previous file."""
    payload = json.dumps({CONTROLLED_USER: graph}, ensure_ascii=False, indent=2)
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False, encoding="utf-8", mode="w") as file:
            temporary_path = Path(file.name)
            file.write(payload + "\n")
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Manage lexical memory for the controlled test user.")
    parser.add_argument("--memory", required=True, type=Path, help="Path to the memory JSON file")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("update", help="Add eligible observations").add_argument(
        "observations", type=Path
    )
    commands.add_parser("retrieve", help="Rank exact-match corrections").add_argument("expression")
    args = parser.parse_args()

    if args.command == "update":
        if args.memory.resolve() == args.observations.resolve():
            parser.error("The memory and observation paths must be different.")
        graph = load_graph(args.memory)
        observations = json.loads(args.observations.read_text(encoding="utf-8"))
        added = update_graph(graph, observations)
        if added or not args.memory.exists():
            save_graph(args.memory, graph)
        result = {"added_observations": added}
    else:
        result = retrieve(load_graph(args.memory), args.expression)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
