"""Tables shown on the Results page: the data and styling, with no Streamlit calls."""

import pandas as pd

GREEN = "background-color: #1f5f3a"
RED = "background-color: #6b2b2b"
RIGHT = {"text-align": "right"}


def show_number(value):
    """4 decimals, or a dash for a missing score (st.dataframe would show a bare None)."""
    return "—" if pd.isna(value) else f"{value:.4f}"


def seed_matrix(result, metric, infer_seeds, index_name):
    """Scores per checkpoint (rows) and infer seed (columns), plus summary columns.

    Returns the numeric matrix and the names of its infer-seed columns.
    """
    matrix = pd.DataFrame.from_dict(result.matrix(metric), orient="index")
    matrix = matrix.apply(
        pd.to_numeric, errors="coerce"
    )  # a missing score becomes NaN, not None
    if infer_seeds:
        matrix = matrix[[seed for seed in matrix.columns if seed in infer_seeds]]
    matrix.index.name = index_name
    infer_columns = list(matrix.columns)
    if len(infer_columns) >= 2:  # how much does the infer seed matter per checkpoint?
        scores = matrix[infer_columns]
        matrix["Mean"] = scores.mean(axis=1)
        matrix["Infer std"] = scores.std(axis=1)
        matrix["Infer spread"] = scores.max(axis=1) - scores.min(axis=1)
    return matrix, infer_columns


def _extreme_colours(row, infer_columns):
    """Green the best and red the worst infer seed of a checkpoint; nothing if all are equal."""
    values = row[infer_columns]
    if values.max() == values.min():
        return [""] * len(row)
    return [
        GREEN
        if column in infer_columns and value == values.max()
        else RED
        if column in infer_columns and value == values.min()
        else ""
        for column, value in row.items()
    ]


def styled_matrix(matrix, infer_columns):
    """The matrix as text with the best and worst infer seed coloured.

    Returns the styled table and whether any colour is shown. Colours only exist when some
    checkpoint's infer seeds differ (with one infer seed there is nothing to compare).
    """
    styled = matrix.map(show_number).style.set_properties(**RIGHT)
    scores = matrix[infer_columns]
    has_colours = (
        len(infer_columns) >= 2
        and (scores.max(axis=1) - scores.min(axis=1)).gt(0).any()
    )
    if has_colours:
        colours = pd.DataFrame(
            [_extreme_colours(row, infer_columns) for _, row in matrix.iterrows()],
            index=matrix.index,
            columns=matrix.columns,
        )
        styled = styled.apply(lambda _: colours, axis=None)
    return styled, has_colours


def infer_stability_table(result, metric, infer_seeds, index_name):
    """Per checkpoint: how stable the score is over its infer seeds, as a styled text table."""
    table = pd.DataFrame.from_dict(
        result.infer_stability(metric, infer_seeds), orient="index"
    )
    table.index.name = index_name
    table["stable"] = table["stable"].map({True: "Yes", False: "No"}).fillna("—")
    numbers = [column for column in table.columns if column != "stable"]
    table[numbers] = table[numbers].apply(pd.to_numeric, errors="coerce")
    table[numbers] = table[numbers].replace(
        float("inf"), float("nan")
    )  # relative std at mean 0
    table[numbers] = table[numbers].map(show_number)
    return table.style.set_properties(subset=numbers, **RIGHT)
