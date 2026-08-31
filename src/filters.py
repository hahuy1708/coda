from __future__ import annotations

from pydantic import BaseModel, model_validator
from qdrant_client.http import models as qmodels


class MetadataFilter(BaseModel):
    filename: str | None = None
    filenames: list[str] | None = None
    page: int | None = None
    section: str | None = None
    document_id: str | None = None

    @model_validator(mode="after")
    def _normalize(self) -> "MetadataFilter":
        names = [
            n.strip()
            for n in (self.filenames or [])
            if isinstance(n, str) and n.strip()
        ]

        if not names:
            self.filenames = None
        elif len(names) == 1:
            # 1 file -> filename
            self.filename, self.filenames = names[0], None
        else:
            # more than 1 file -> "page" is no longer meaningful, remove it
            self.filename, self.filenames, self.page = None, names, None

        if self.filename is not None:
            self.filename = self.filename.strip() or None
        if self.section is not None:
            self.section = self.section.strip() or None
        if self.document_id is not None:
            self.document_id = self.document_id.strip() or None

        return self


def _coerce_filter(filters: "MetadataFilter | dict | None") -> MetadataFilter | None:
    """
    Input (None, dict from request JSON or MetadataFilter) and return a validated MetadataFilter, or None if
    no meaningful filter conditions are present.
    """
    if filters is None:
        return None
    if isinstance(filters, MetadataFilter):
        return filters
    if isinstance(filters, dict):
        if not any(v not in (None, "", []) for v in filters.values()):
            return None
        return MetadataFilter(**filters)
    raise TypeError(f"Unsupported filter type: {type(filters)!r}")


def filters_to_dict(filters: "MetadataFilter | dict | None") -> dict | None:
    """
    Return a dictionary with None values removed. Used for places that only need to represent
    the filter in a raw format (log, debug, pass through CLI/API) without needing to know
    the details of the Qdrant syntax.
    """
    f = _coerce_filter(filters)
    return None if f is None else f.model_dump(exclude_none=True) or None


def filters_to_qdrant(filters: "MetadataFilter | dict | None") -> qmodels.Filter | None:
    """
    Translate MetadataFilter to qdrant_client.http.models.Filter, used directly

    trong similarity_search_with_score / scroll.
    """
    flat = filters_to_dict(filters)
    if not flat:
        return None

    conditions = []
    for field, value in flat.items():
        if field == "filenames" and isinstance(value, list):
            conditions.append(
                qmodels.FieldCondition(
                    key="metadata.filename",
                    match=qmodels.MatchAny(any=value),
                )
            )
        elif isinstance(value, (str, int)):
            conditions.append(
                qmodels.FieldCondition(
                    key=f"metadata.{field}",
                    match=qmodels.MatchValue(value=value),
                )
            )

    return qmodels.Filter(must=conditions) if conditions else None