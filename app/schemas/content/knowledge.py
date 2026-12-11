"""Knowledge document API input schema."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class KnowledgeDocumentInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    document_id: str = Field(min_length=1, max_length=200)
    title: str = Field(min_length=1, max_length=500)
    text: str = Field(min_length=1, max_length=200000)
    source_url: str = Field(default="", max_length=2000)
    product_sku: str = Field(default="", max_length=200)
    section: str = Field(default="", max_length=500)
    page: int | None = Field(default=None, ge=1)


class KnowledgeDocumentStored(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1, max_length=200)
    chunks_added: int = Field(ge=0)
    version: int = Field(default=1, ge=1)
    storage: str = "process_memory"


class KnowledgeDocumentSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    title: str
    source_url: str
    product_sku: str
    chunks: int = Field(ge=0)
    version: int = Field(default=1, ge=1)
    is_archived: bool = False
    is_deleted: bool = False


class KnowledgeDocumentList(BaseModel):
    model_config = ConfigDict(extra="forbid")

    documents: list[KnowledgeDocumentSummary]
    storage: str = "process_memory"


class KnowledgeDocumentVersion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = Field(ge=1)
    title: str
    source_url: str
    product_sku: str
    section: str
    content_hash: str
    created_at: datetime | None = None


class KnowledgeUrlInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    document_id: str = Field(min_length=1, max_length=200)
    title: str = Field(min_length=1, max_length=500)
    url: str = Field(min_length=1, max_length=2000)
    product_sku: str = Field(default="", max_length=200)
    section: str = Field(default="", max_length=500)
