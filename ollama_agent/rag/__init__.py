"""RAG (Retrieval-Augmented Generation) package for document indexing and retrieval."""

from .commands import (
    RAGContext,
    add_rag_directory,
    add_rag_file,
    create_rag_database,
    delete_rag_database,
    list_rag_databases,
    list_rag_files,
    load_rag_database,
    remove_rag_source,
    show_rag_status,
    unload_rag_database,
)
from .manager import (
    RAGError,
    RAGManager,
)
from .session import (
    get_rag_manager,
    open_rag_session,
    set_rag_manager,
)

__all__ = [
    "RAGContext",
    "RAGError",
    "RAGManager",
    "add_rag_directory",
    "add_rag_file",
    "create_rag_database",
    "delete_rag_database",
    "get_rag_manager",
    "list_rag_databases",
    "list_rag_files",
    "load_rag_database",
    "open_rag_session",
    "remove_rag_source",
    "set_rag_manager",
    "show_rag_status",
    "unload_rag_database",
]
