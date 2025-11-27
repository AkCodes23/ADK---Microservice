"""
ADK API Module

Provides GraphQL and additional API interfaces for the agent service.
"""

from typing import Optional

# GraphQL support
try:
    from .graphql import (
        create_graphql_router,
        setup_graphql,
        export_schema,
        export_schema_to_file,
        EXAMPLE_QUERIES,
    )
    GRAPHQL_AVAILABLE = True
except ImportError:
    GRAPHQL_AVAILABLE = False
    
    def create_graphql_router():
        return None
    
    def setup_graphql(app):
        return False
    
    def export_schema():
        return "# GraphQL not available"
    
    def export_schema_to_file(filepath):
        pass
    
    EXAMPLE_QUERIES = ""


__all__ = [
    "create_graphql_router",
    "setup_graphql",
    "export_schema",
    "export_schema_to_file",
    "EXAMPLE_QUERIES",
    "GRAPHQL_AVAILABLE",
]
