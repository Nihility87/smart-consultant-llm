import os
from pathlib import Path
from typing import Iterable, Sequence, Tuple

from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc, always_get_an_event_loop
from lightrag.kg.shared_storage import initialize_pipeline_status

from config import DOCUMENTS_DIR, LLM_CONFIG, WORKING_DIR
from graph_pack.models import FileMetadata


DEFAULT_WORKSPACE = os.getenv("LIGHTRAG_WORKSPACE", "link-one-workspace")
DEFAULT_EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
DEFAULT_EMBED_DIM = int(os.getenv("OPENAI_EMBED_DIM", "1536"))
DEFAULT_MAX_PARALLEL_INSERT = int(os.getenv("LIGHTRAG_MAX_PARALLEL_INSERT", "4"))


async def llm_model_func(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: Sequence[dict] | None = None,
    **kwargs,
) -> str:
    """Shared async LLM wrapper used by LightRAG."""
    return await openai_complete_if_cache(
        LLM_CONFIG['model'],
        prompt,
        system_prompt=system_prompt,
        history_messages=list(history_messages or []),
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=LLM_CONFIG['base_url'],
        **kwargs
    )


def _build_embedding_func() -> EmbeddingFunc:
    async def _embed(texts: list[str]):
        return await openai_embed(
            texts,
            model=DEFAULT_EMBED_MODEL,
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=LLM_CONFIG.get("base_url"),
        )

        # Use Hugging Face embedding function
        # embedding_func=EmbeddingFunc(
        #     embedding_dim=384,
        #     max_token_size=5000,
        #     func=lambda texts: hf_embedding(
        #         texts,
        #         tokenizer=AutoTokenizer.from_pretrained("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
        #         embed_model=AutoModel.from_pretrained("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        #     )
        # ),

    return EmbeddingFunc(embedding_dim=DEFAULT_EMBED_DIM, func=_embed)


def init_db_directory(name_directory: str):
    Path(name_directory).mkdir(parents=True, exist_ok=True)


def _load_documents_from_dir(files_dir: str, workspace: str | None = None) -> Tuple[list[str], list[str]]:
    """Load documents from directory and create file metadata as JSON strings."""
    documents: list[str] = []
    file_paths: list[str] = []
    directory = Path(files_dir)
    if not directory.exists():
        return documents, file_paths

    ws = workspace or DEFAULT_WORKSPACE
    for file_path in sorted(directory.glob("*.txt")):
        documents.append(file_path.read_text(encoding="utf-8"))
        
        # Create FileMetadata object (skipping MinioId as requested)
        file_metadata = FileMetadata(
            FileDisplayName=file_path.name,
            DownloadLink=str(file_path.absolute()),
            Workspace=ws,
            MinioId=None  # Skipped as requested
        )
        # Convert to JSON string for storage
        file_paths.append(file_metadata.to_json())
    return documents, file_paths


def init_rag(
    working_dir: str,
    files_dir: str = "./inputs/",
    loaded_files: bool = True,
    workspace: str | None = None,
) -> LightRAG:
    """Create LightRAG instance similar to README “A Simple Program” example."""
    init_db_directory(working_dir)
    rag = LightRAG(
        working_dir=working_dir,
        workspace=workspace or DEFAULT_WORKSPACE,
        llm_model_func=llm_model_func,
        embedding_func=_build_embedding_func(),
        max_parallel_insert=DEFAULT_MAX_PARALLEL_INSERT,
    )
    loop = always_get_an_event_loop()
    loop.run_until_complete(rag.initialize_storages())
    loop.run_until_complete(initialize_pipeline_status())
    if loaded_files:
        docs, paths = _load_documents_from_dir(files_dir, workspace=workspace or DEFAULT_WORKSPACE)
        if docs:
            rag.insert(docs, file_paths=paths)
    return rag


def insert_documents(rag: LightRAG, documents: Iterable[str], file_paths: Iterable[str] | None = None):
    """Helper mirroring LightRAG README example."""
    if file_paths is None:
        rag.insert(list(documents))
    else:
        rag.insert(list(documents), file_paths=list(file_paths))


def get_default_init_rag(
    loaded_files: bool = False,
    working_dir: str = "./.db_caches/",
    files_dir: str = "./.inputs",
    workspace: str | None = None,
) -> LightRAG:
    return init_rag(
        working_dir=working_dir,
        files_dir=files_dir,
        loaded_files=loaded_files,
        workspace=workspace,
    )



if __name__ == '__main__':
    # загрузка сущностей из файлов в граф
    from utils.utils import load_keys

    load_keys()
    rag = init_rag(
        working_dir=WORKING_DIR,
        files_dir=DOCUMENTS_DIR,
        loaded_files=True,
        workspace=DEFAULT_WORKSPACE,
    )

    print("Загрузка выполнена!")

    while True:
        query = input("User query: ")
        print(
            rag.query(
                query,
                param=QueryParam(mode="hybrid", only_need_context=False, include_references=True),
            )
        )

