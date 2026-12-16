from datetime import date, datetime
from numbers import Integral, Real

import numpy as np
import pandas as pd
from markupsafe import Markup, escape

EMPTY_VALUE = "—"
NO_INFORMATIVE_MODE = "Sem moda informativa"
DATE_DISPLAY_FORMAT = "%d/%m/%Y"
SHORT_TEXT_LENGTH = 22
WIDE_TEXT_LENGTH = 44
LONG_TEXT_LENGTH = 90
BRAZILIAN_SEPARATORS = str.maketrans({",": ".", ".": ","})
SUPERSCRIPTS = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")

CHART_CONFIG = {
    "responsive": True,
    "displaylogo": False,
    "toImageButtonOptions": {"format": "svg"},
}


def _is_missing(value):
    if value is None:
        return True
    if isinstance(value, (list, tuple, dict)):
        return False
    return pd.isna(value)


def _format_integer(value):
    return f"{value:,}".replace(",", ".")


def _format_decimal(value, decimals):
    if not np.isfinite(value):
        return "Indefinido"
    return f"{value:,.{decimals}f}".translate(BRAZILIAN_SEPARATORS)


def fmt(value, decimals=2):
    if _is_missing(value):
        return EMPTY_VALUE
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.strftime(DATE_DISPLAY_FORMAT)
    if isinstance(value, (bool, np.bool_)):
        return "Sim" if value else "Não"
    if isinstance(value, Integral):
        return _format_integer(value)
    if isinstance(value, Real):
        return _format_decimal(value, decimals)
    if isinstance(value, (list, tuple)):
        if not value:
            return NO_INFORMATIVE_MODE
        return "; ".join(fmt(item) for item in value)
    return str(value)


def fmt_pvalue(value):
    if _is_missing(value):
        return EMPTY_VALUE
    value = float(value)
    if not np.isfinite(value):
        return "Indefinido"
    if value == 0:
        return "< 10⁻³⁰⁰"
    if value >= 0.001:
        return _format_decimal(value, 3)
    mantissa, exponent = f"{value:.2e}".split("e")
    return f"{mantissa.replace('.', ',')} × 10{str(int(exponent)).translate(SUPERSCRIPTS)}"


def _is_number(value):
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_))


def _is_numeric_column(series):
    if pd.api.types.is_bool_dtype(series):
        return False
    if pd.api.types.is_numeric_dtype(series):
        return True
    present = [value for value in series if not _is_missing(value)]
    numbers = sum(_is_number(value) for value in present)
    return bool(present) and numbers * 2 >= len(present)


def _column_class(series, formatted):
    if _is_numeric_column(series):
        return "num"
    longest = int(formatted.map(len).max()) if len(formatted) else 0
    if longest > LONG_TEXT_LENGTH:
        return "text-long"
    if longest > WIDE_TEXT_LENGTH:
        return "text-wide"
    if longest > SHORT_TEXT_LENGTH:
        return "text-mid"
    return ""


def _class_attribute(name):
    return f' class="{name}"' if name else ""


def table_html(dataframe, caption=None, group_by=None, numeric_columns=()):
    visible_columns = [
        column for column in dataframe.columns
        if not dataframe[column].map(_is_missing).all()
    ]
    data = dataframe.loc[:, visible_columns]
    if data.empty:
        return Markup('<p class="empty-state">Nenhuma ocorrência neste recorte.</p>')

    formatted = data.astype(object).apply(lambda column: column.map(fmt))
    classes = [
        "num" if column in numeric_columns else _column_class(data[column], formatted[column])
        for column in data.columns
    ]
    group_position = list(data.columns).index(group_by) if group_by in data.columns else None

    header = "".join(
        f'<th scope="col"{_class_attribute(css)}>{escape(str(column))}</th>'
        for column, css in zip(data.columns, classes)
    )
    body = []
    previous_group = None
    for position, values in enumerate(formatted.itertuples(index=False, name=None)):
        row_class = ""
        values = list(values)
        if group_position is not None:
            if position and values[group_position] == previous_group:
                values[group_position] = ""
            else:
                row_class = "group-start" if position else ""
                previous_group = values[group_position]
        cells = "".join(
            f"<td{_class_attribute(css)}>{escape(value)}</td>"
            for value, css in zip(values, classes)
        )
        body.append(f"<tr{_class_attribute(row_class)}>{cells}</tr>")

    caption_html = f"<caption>{escape(caption)}</caption>" if caption else ""
    return Markup(
        f'<table class="data-table">{caption_html}<thead><tr>{header}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table>'
    )


def chart_html(figure):
    html = figure.to_html(
        full_html=False,
        include_plotlyjs=False,
        config=CHART_CONFIG,
    )
    return Markup(html)
