"""The refusal raised for a kind, option or route that cannot be served."""

from __future__ import annotations


class PlaneRefused(NotImplementedError, ValueError):  # noqa: N818  (the name the plan fixes)
    """The plane cannot serve this plan: an unknown or unported kind, option, rule or version.

    Both bases on purpose: callers that catch ``ValueError`` (a bad config) and callers that
    catch ``NotImplementedError`` (an unported feature) both see it. It is also a
    ``RuntimeError``, through ``NotImplementedError``.
    """

    def __init__(self, area: str, kind: str, option: str | None, reason: str) -> None:
        self.area = area
        self.kind = kind
        self.option = option
        self.reason = reason
        where = f"{area}:{kind}" if option is None else f"{area}:{kind}.{option}"
        super().__init__(f"plane refused {where}: {reason}")

    def __reduce__(self):
        return (type(self), (self.area, self.kind, self.option, self.reason))
