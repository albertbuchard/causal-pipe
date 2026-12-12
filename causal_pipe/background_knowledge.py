"""Lossless, JSON-safe causal-learn knowledge rules."""
from causallearn.graph.GraphNode import GraphNode
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge


def encode_knowledge(knowledge):
    rules = {"tiers": {n.get_name(): i for n, i in knowledge.tier_value_map.items()}}
    for kind in ("required", "forbidden"):
        rules[kind] = sorted((a.get_name(), b.get_name())
                             for a, b in getattr(knowledge, kind + "_rules_specs"))
        rules[kind + "_patterns"] = sorted(getattr(knowledge, kind + "_pattern_rules_specs"))
    return rules


def decode_knowledge(value):
    if not isinstance(value, dict):
        return value
    knowledge = BackgroundKnowledge()
    for kind in ("required", "forbidden"):
        for a, b in value.get(kind, []):
            getattr(knowledge, "add_" + kind + "_by_node")(GraphNode(a), GraphNode(b))
        for a, b in value.get(kind + "_patterns", []):
            getattr(knowledge, "add_" + kind + "_by_pattern")(a, b)
    for name, tier in value.get("tiers", {}).items():
        knowledge.add_node_to_tier(GraphNode(name), tier)
    return knowledge
