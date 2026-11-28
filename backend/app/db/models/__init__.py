
"""
ChessDNA AI — Database Model Registry
=====================================

Central registry for all SQLAlchemy ORM models.

IMPORTANT:
Every ORM model must be imported before SQLAlchemy
configures relationships or executes ORM queries.

This module ensures:
- UserProfile is registered
- ChessGame is registered
- Relationship names resolve correctly
- Alembic and application services can load models
- Future models have a single registration location

Importing this module does not execute SQL queries,
create database tables, or connect to PostgreSQL.
"""

from __future__ import annotations

from sqlalchemy.orm import configure_mappers

from app.db.models.user import UserProfile
from app.db.models.game import ChessGame


# ============================================================
# Public Model Exports
# ============================================================

__all__ = [
    "UserProfile",
    "ChessGame",
    "configure_database_mappers",
]


# ============================================================
# Mapper Validation
# ============================================================

def configure_database_mappers() -> None:
    """
    Validate registered SQLAlchemy ORM relationships.

    This will detect:
    - Missing relationship target classes
    - Incorrect back_populates declarations
    - Invalid ORM mapping configurations

    Call during application initialization or tests.

    It does not connect to the database.
    """

    configure_mappers()
