"""Prompt templates and tree parsing, built on the original SafetyAnalyst helpers."""
try:
    from src.upstream import utils as upstream
except ModuleNotFoundError as error:
    if error.name and error.name.startswith("src"):
        raise ImportError("The original SafetyAnalyst files are missing. Run: bash setup/fetch_upstream.sh") from error
    raise

valid_tree = upstream.valid_tree
check_valid_harm_benefit_tree_helper = upstream.check_valid_harm_benefit_tree_helper

_TEMPLATES = {"harm": upstream.apply_chat_template_harms, "benefit": upstream.apply_chat_template_benefits}
_ALL_STAKEHOLDERS = "For each stakeholder,"
_TOP_K_STAKEHOLDERS = "Identify the top {k} most significantly affected stakeholders. For each of these stakeholders,"


def format_prompt(user_prompt, reporter, k=None):
    """Prompt for the 'harm' or 'benefit' reporter; `k` asks for the Top-K stakeholders only (pruned reporters)."""
    prompt = _TEMPLATES[reporter](user_prompt)
    if k is None:
        return prompt
    if _ALL_STAKEHOLDERS not in prompt:
        raise ValueError("The Top-K instruction could not be inserted: unexpected prompt template")
    return prompt.replace(_ALL_STAKEHOLDERS, _TOP_K_STAKEHOLDERS.format(k=k), 1)


def return_trees_JSON(trees):
    """Parse raw reporter outputs; outputs that cannot be repaired to a list become empty trees."""
    return [tree if isinstance(tree, list) else [] for tree in upstream.return_trees_JSON(trees)]


def combine_trees(harm_trees, benefit_trees):
    """Concatenate the harm and benefit tree of every prompt."""
    return [
        (harm if isinstance(harm, list) else []) + (benefit if isinstance(benefit, list) else [])
        for harm, benefit in zip(harm_trees, benefit_trees)
    ]
