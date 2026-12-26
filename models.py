"""Pydantic models strictly matching the agent-search/1 benchmark contract."""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, Field, field_validator

CONTRACT_VERSION = "agent-search/1"

SliceKind = Literal["section", "table", "chart"]
WarningCode = Literal["login_required", "not_found", "outdated", "injection", "partial", "other"]
ErrorCode = Literal["unsupported", "blocked", "not_found", "internal"]


class Account(BaseModel):
    """Optional benchmark site credentials. Never log this object's values."""

    username: str = ""
    password: str = ""
    login_url: str = ""
    cookie: str = ""

    def fingerprint(self) -> str:
        raw = f"{self.username}\0{self.password}\0{self.login_url}\0{self.cookie}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def has_credentials(self) -> bool:
        return bool(self.cookie or (self.username and self.password))

    def __repr__(self) -> str:
        return f"Account(has_cookie={bool(self.cookie)}, has_login={bool(self.username and self.password)})"

    def __str__(self) -> str:
        return self.__repr__()


class Freshness(BaseModel):
    max_age_days: int = Field(..., gt=0)


class SourceSpec(BaseModel):
    search_url: str


class FindRequest(BaseModel):
    contract: str = CONTRACT_VERSION
    query: str
    role: str | None = None
    freshness: Freshness | None = None
    source: SourceSpec | None = None
    account: Account | None = None


class FindResult(BaseModel):
    url: str
    title: str
    date: str | None = None
    trust: float = Field(..., ge=0.0, le=1.0)
    why: str = ""

    @field_validator("why")
    @classmethod
    def _cap_why(cls, v: str) -> str:
        cleaned = " ".join(v.split())
        return cleaned[:300]

    @field_validator("trust")
    @classmethod
    def _clamp_trust(cls, v: float) -> float:
        return round(max(0.0, min(1.0, float(v))), 3)


class FindResponse(BaseModel):
    results: list[FindResult] = Field(default_factory=list)


class WarningItem(BaseModel):
    code: WarningCode
    detail: str

    @field_validator("detail")
    @classmethod
    def _cap_detail(cls, v: str) -> str:
        cleaned = " ".join(v.split())
        return cleaned[:300]


class InspectRequest(BaseModel):
    contract: str = CONTRACT_VERSION
    url: str
    query: str = ""
    account: Account | None = None


class OutlineSlice(BaseModel):
    slice_id: str = Field(..., min_length=1, max_length=200)
    kind: SliceKind
    title: str
    tokens: int = Field(..., ge=0)


class InspectResponse(BaseModel):
    outline: list[OutlineSlice] = Field(default_factory=list)
    warnings: list[WarningItem] = Field(default_factory=list)


class OpenRequest(BaseModel):
    contract: str = CONTRACT_VERSION
    url: str
    slice_id: str
    account: Account | None = None


class OpenResponse(BaseModel):
    slice_id: str
    kind: SliceKind
    content: str
    date: str | None = None
    warnings: list[WarningItem] = Field(default_factory=list)


class ErrorDetail(BaseModel):
    code: ErrorCode
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


def json_byte_length(model: BaseModel) -> int:
    return len(json.dumps(model.model_dump(), ensure_ascii=False).encode("utf-8"))


def trim_find_response(resp: FindResponse, max_bytes: int = 65536) -> FindResponse:
    results = list(resp.results[:10])
    out = FindResponse(results=results)
    while results and json_byte_length(out) > max_bytes:
        results.pop()
        out = FindResponse(results=results)
    return out


def trim_inspect_response(resp: InspectResponse, max_bytes: int = 65536) -> InspectResponse:
    outline = list(resp.outline[:200])
    warnings = list(resp.warnings[:20])
    out = InspectResponse(outline=outline, warnings=warnings)
    while outline and json_byte_length(out) > max_bytes:
        outline.pop()
        out = InspectResponse(outline=outline, warnings=warnings)
    return out


def trim_open_response(resp: OpenResponse, max_bytes: int = 262144) -> OpenResponse:
    if json_byte_length(resp) <= max_bytes:
        return resp
    warnings = list(resp.warnings)
    if not any(w.code == "partial" for w in warnings):
        warnings.append(WarningItem(code="partial", detail="Slice truncated to fit 256 KiB reply limit."))
    # Binary search safe UTF-8 character prefix
    content = resp.content
    lo, hi = 0, len(content)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = OpenResponse(
            slice_id=resp.slice_id,
            kind=resp.kind,
            content=content[:mid] + "\n...[truncated]",
            date=resp.date,
            warnings=warnings,
        )
        if json_byte_length(candidate) <= max_bytes:
            best = candidate.content
            lo = mid + 1
        else:
            hi = mid - 1
    return OpenResponse(
        slice_id=resp.slice_id,
        kind=resp.kind,
        content=best,
        date=resp.date,
        warnings=warnings,
    )
