"""Resolve Compustat GICS effective dates without substituting current classifications."""

import pandas as pd


GICS_CODES = ["gsector", "ggroup", "gind", "gsubind"]
GICS_DATES = ["indfrom", "indthru"]


def gvkey_strings(values):
    """Canonicalize integer/string GVKEYs without converting them through floats."""
    values = values.astype("string").str.strip().replace("", pd.NA)
    if not values.dropna().str.fullmatch(r"[0-9]{1,6}").all():
        raise ValueError("Expected integer strings for GVKEY")
    return values.str.zfill(6)


def effective_matches(rows, history, key, date, start, end):
    """Return candidate matches keyed by input row position, with inclusive bounds."""
    if not rows.index.is_unique:
        raise ValueError("Expected a unique row index")
    right = history.copy()
    for name in (start, end):
        right[name] = pd.to_datetime(right[name], errors="raise").dt.normalize()
    if right[end].lt(right[start]).any():
        raise ValueError(f"Inverted validity interval for {key}")
    left = rows[[key, date]].reset_index(drop=True).rename_axis("_row").reset_index()
    left[date] = pd.to_datetime(left[date], errors="raise").dt.normalize()
    left = left.dropna(subset=[key, date])
    right = right.dropna(subset=[key, start]).drop_duplicates()
    found = left.merge(right, on=key, validate="many_to_many")
    after_start = found[date].ge(found[start])
    before_end = found[end].isna() | found[date].le(found[end])
    return found.loc[after_start & before_end]


def classify_gics(events, history, date="classification_date", source="comp.co_hgic"):
    """Return one classification per input row. Conflicting effective codes stay unknown.

    INDFROM/INDTHRU are effective dates. This extract does not establish when the
    vendor first published a classification.
    """
    left = events[["gvkey", date]].copy()
    right = history[["gvkey", *GICS_CODES, *GICS_DATES]].copy()
    left["gvkey"] = gvkey_strings(left["gvkey"])
    right["gvkey"] = gvkey_strings(right["gvkey"])
    for field in GICS_CODES:
        right[field] = right[field].astype("string").str.strip().replace("", pd.NA)
    found = effective_matches(left, right, "gvkey", date, *GICS_DATES)
    counts = found.groupby("_row").size()
    distinct = found[["_row", *GICS_CODES]].drop_duplicates().groupby("_row").size()
    conflict = distinct.index[distinct.gt(1)]
    agreed = found.loc[~found["_row"].isin(conflict)].sort_values(GICS_DATES, na_position="last")
    agreed = agreed.drop_duplicates("_row", keep="last").set_index("_row")
    out = agreed.reindex(range(len(left)))[GICS_CODES + GICS_DATES].add_prefix("pit_")
    valid = out["pit_gsector"].str.fullmatch(r"[0-9]{2}", na=False)
    status = pd.Series("no_effective_record", index=out.index, dtype="string")
    status.loc[~left["gvkey"].isin(right["gvkey"].dropna()).to_numpy()] = "no_historical_record"
    status.loc[left["gvkey"].isna().to_numpy()] = "missing_gvkey"
    status.loc[left[date].isna().to_numpy()] = "missing_event_date"
    status.loc[conflict] = "ambiguous_history"
    status.loc[agreed.index] = "missing_sector_code"
    status.loc[valid] = "resolved"
    status.loc[valid & counts.reindex(out.index, fill_value=0).gt(1)] = "resolved_agreeing_overlap"
    out.loc[~valid, ["pit_" + c for c in GICS_CODES]] = pd.NA
    out["gics_status"] = status
    out["gics_source"] = pd.Series(source, index=out.index, dtype="string").where(valid)
    out["gics_matching_spells"] = counts.reindex(out.index, fill_value=0)
    out.index = events.index
    return out
