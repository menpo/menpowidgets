from __future__ import annotations


from collections.abc import Sequence


def check_n_parameters(
    n_params: int | Sequence[int | None] | None,
    n_levels: int,
    max_n_params: Sequence[int],
) -> list[int]:
    r"""
    Checks the maximum number of components per level either of the shape
    or the appearance model. It must be ``None`` or `int` or `float` or a `list`
    of those containing ``1`` or ``n_scales`` elements.
    """
    str_error = (
        "n_params must be None or 1 <= int <= max_n_params or "
        "a list of those containing 1 or {} elements"
    ).format(n_levels)
    if n_params is None or isinstance(n_params, int):
        requested: Sequence[int | None] = [n_params] * n_levels
    elif len(n_params) == 1:
        requested = [n_params[0]] * n_levels
    elif len(n_params) == n_levels:
        requested = n_params
    else:
        raise ValueError(str_error)
    # a new list: the one that was passed in is not changed
    n_params_list: list[int] = []
    for i, comp in enumerate(requested):
        if comp is None:
            n_params_list.append(max_n_params[i])
        elif isinstance(comp, int):
            n_params_list.append(min(comp, max_n_params[i]))
        else:
            raise ValueError(str_error)
    return n_params_list
