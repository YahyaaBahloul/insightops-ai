"""Ingestion lineage tables: ingestion_jobs, source_documents, and document_chunks.

Revision ID: 0002_ingestion_lineage
Revises: 0001_initial_canonical_schema
Create Date: 2026-12-11
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002_ingestion_lineage"
down_revision: str | Sequence[str] | None = "0001_initial_canonical_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create ingestion_jobs, source_documents, and document_chunks tables."""
    op.create_table(
        "ingestion_jobs",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("source_uri", sa.String(length=1024), nullable=False),
        sa.Column("source_kind", sa.String(length=32), nullable=False),
        sa.Column("content_hash", sa.String(length=128), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("parser_tier", sa.String(length=16), nullable=False),
        sa.Column("row_count", sa.Integer(), nullable=True),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "row_count IS NULL OR row_count >= 0",
            name="ck_ingestion_jobs_ingestion_jobs_row_count",
        ),
        sa.CheckConstraint(
            "chunk_count >= 0",
            name="ck_ingestion_jobs_ingestion_jobs_chunk_count",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_ingestion_jobs"),
    )
    op.create_index("ix_ingestion_jobs_source_uri", "ingestion_jobs", ["source_uri"], unique=False)
    op.create_index(
        "ix_ingestion_jobs_source_kind", "ingestion_jobs", ["source_kind"], unique=False
    )
    op.create_index(
        "ix_ingestion_jobs_content_hash",
        "ingestion_jobs",
        ["content_hash"],
        unique=False,
    )
    op.create_index("ix_ingestion_jobs_status", "ingestion_jobs", ["status"], unique=False)

    op.create_table(
        "source_documents",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("ingestion_job_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("source_uri", sa.String(length=1024), nullable=False),
        sa.Column("filename", sa.String(length=512), nullable=False),
        sa.Column("mime_type", sa.String(length=128), nullable=False),
        sa.Column("source_kind", sa.String(length=32), nullable=False),
        sa.Column("content_hash", sa.String(length=128), nullable=False),
        sa.Column("parser_tier", sa.String(length=16), nullable=False),
        sa.Column("page_count", sa.Integer(), nullable=True),
        sa.Column("row_count", sa.Integer(), nullable=True),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column("char_count", sa.Integer(), nullable=False),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "page_count IS NULL OR page_count >= 1",
            name="ck_source_documents_source_documents_page_count",
        ),
        sa.CheckConstraint(
            "row_count IS NULL OR row_count >= 0",
            name="ck_source_documents_source_documents_row_count",
        ),
        sa.CheckConstraint(
            "chunk_count >= 0",
            name="ck_source_documents_source_documents_chunk_count",
        ),
        sa.CheckConstraint(
            "char_count >= 0",
            name="ck_source_documents_source_documents_char_count",
        ),
        sa.ForeignKeyConstraint(
            ["ingestion_job_id"],
            ["ingestion_jobs.id"],
            name="fk_source_documents_ingestion_job_id_ingestion_jobs",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_source_documents"),
    )
    op.create_index(
        "ix_source_documents_ingestion_job_id",
        "source_documents",
        ["ingestion_job_id"],
        unique=False,
    )
    op.create_index(
        "ix_source_documents_source_uri",
        "source_documents",
        ["source_uri"],
        unique=False,
    )
    op.create_index(
        "ix_source_documents_source_kind",
        "source_documents",
        ["source_kind"],
        unique=False,
    )
    op.create_index(
        "ix_source_documents_content_hash",
        "source_documents",
        ["content_hash"],
        unique=True,
    )

    op.create_table(
        "document_chunks",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("chunk_id", sa.String(length=128), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=False),
        sa.Column("char_start", sa.Integer(), nullable=False),
        sa.Column("char_end", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("section_heading", sa.String(length=512), nullable=True),
        sa.Column("is_table", sa.Boolean(), nullable=False),
        sa.Column("content_hash", sa.String(length=128), nullable=False),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "chunk_index >= 0",
            name="ck_document_chunks_document_chunks_chunk_index",
        ),
        sa.CheckConstraint(
            "page_number >= 1",
            name="ck_document_chunks_document_chunks_page_number",
        ),
        sa.CheckConstraint(
            "char_start >= 0",
            name="ck_document_chunks_document_chunks_char_start",
        ),
        sa.CheckConstraint(
            "char_end > char_start",
            name="ck_document_chunks_document_chunks_span_order",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["source_documents.id"],
            name="fk_document_chunks_document_id_source_documents",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_document_chunks"),
        sa.UniqueConstraint("document_id", "chunk_index", name="document_id_chunk_index"),
    )
    op.create_index(
        "ix_document_chunks_document_id",
        "document_chunks",
        ["document_id"],
        unique=False,
    )
    op.create_index("ix_document_chunks_chunk_id", "document_chunks", ["chunk_id"], unique=True)
    op.create_index(
        "ix_document_chunks_content_hash",
        "document_chunks",
        ["content_hash"],
        unique=False,
    )


def downgrade() -> None:
    """Drop ingestion lineage tables in reverse dependency order."""
    op.drop_index("ix_document_chunks_content_hash", table_name="document_chunks")
    op.drop_index("ix_document_chunks_chunk_id", table_name="document_chunks")
    op.drop_index("ix_document_chunks_document_id", table_name="document_chunks")
    op.drop_table("document_chunks")

    op.drop_index("ix_source_documents_content_hash", table_name="source_documents")
    op.drop_index("ix_source_documents_source_kind", table_name="source_documents")
    op.drop_index("ix_source_documents_source_uri", table_name="source_documents")
    op.drop_index("ix_source_documents_ingestion_job_id", table_name="source_documents")
    op.drop_table("source_documents")

    op.drop_index("ix_ingestion_jobs_status", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_content_hash", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_source_kind", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_source_uri", table_name="ingestion_jobs")
    op.drop_table("ingestion_jobs")
