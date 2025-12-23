from typing import List, Optional, Literal, Annotated

from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field, ConfigDict, field_validator

from app.core import config


class IntentResult(BaseModel):
    has_symptom: bool = False
    has_process: bool = False
    main_intent: Literal["symptom", "process", "mixed", "non_medical"] = "non_medical"
    symptom_query: Optional[str] = None
    process_query: Optional[str] = None
    need_symptom_search: bool = False
    need_process_search: bool = False

    model_config = ConfigDict(extra="ignore")


class RetrievedDoc(BaseModel):
    id: str = ""
    source: Literal["medical", "process"] = "medical"
    title: Optional[str] = None
    content: str = ""
    score: Optional[float] = None

    model_config = ConfigDict(extra="ignore")


class RelevanceResult(BaseModel):
    can_answer_overall: bool = False
    need_rewrite_symptom: bool = False
    need_rewrite_process: bool = False
    reason: Optional[str] = None

    model_config = ConfigDict(extra="ignore")


class AppState(BaseModel):
    messages: Annotated[list[BaseMessage], add_messages] = Field(default_factory=list)
    intent_result: Optional[IntentResult] = None
    medical_docs: List[RetrievedDoc] = Field(default_factory=list)
    process_docs: List[RetrievedDoc] = Field(default_factory=list)
    relevance_result: Optional[RelevanceResult] = None
    rewrite_attempts: int = 0

    @field_validator("intent_result", mode="before")
    @classmethod
    def _coerce_intent_result(cls, v):
        if v is None:
            return None
        if isinstance(v, IntentResult):
            return v
        if isinstance(v, dict):
            if "kwargs" in v and isinstance(v["kwargs"], dict):
                v = v["kwargs"]
            try:
                return IntentResult(**v)
            except Exception:
                return None
        return None

    @field_validator("medical_docs", mode="before")
    @classmethod
    def _coerce_medical_docs(cls, v):
        if v is None:
            return []
        if isinstance(v, list):
            out: List[RetrievedDoc] = []
            for item in v:
                if isinstance(item, RetrievedDoc):
                    out.append(item)
                elif isinstance(item, dict):
                    if "kwargs" in item and isinstance(item["kwargs"], dict):
                        item = item["kwargs"]
                    try:
                        out.append(RetrievedDoc(**item))
                    except Exception:
                        continue
            return out
        return []

    @field_validator("process_docs", mode="before")
    @classmethod
    def _coerce_process_docs(cls, v):
        if v is None:
            return []
        if isinstance(v, list):
            out: List[RetrievedDoc] = []
            for item in v:
                if isinstance(item, RetrievedDoc):
                    out.append(item)
                elif isinstance(item, dict):
                    if "kwargs" in item and isinstance(item["kwargs"], dict):
                        item = item["kwargs"]
                    try:
                        out.append(RetrievedDoc(**item))
                    except Exception:
                        continue
            return out
        return []

    @field_validator("relevance_result", mode="before")
    @classmethod
    def _coerce_relevance_result(cls, v):
        if v is None:
            return None
        if isinstance(v, RelevanceResult):
            return v
        if isinstance(v, dict):
            if "kwargs" in v and isinstance(v["kwargs"], dict):
                v = v["kwargs"]
            try:
                return RelevanceResult(**v)
            except Exception:
                return None
        return None


# Shared constants
MAX_REWRITE: int = config.MAX_REWRITE
MAX_HISTORY_MSGS: int = config.MAX_HISTORY_MSGS
TRIM_TRIGGER_MSGS: int = config.TRIM_TRIGGER_MSGS
