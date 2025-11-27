"""
Production-grade long-term (semantic) memory implementation using ChromaDB.
Supports S3 persistence, batch operations, tenant isolation, and health checks.
"""
import os
import uuid
import asyncio
import shutil
from typing import List, Dict, Any, Optional
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from functools import partial

# Handle optional chromadb dependency
try:
    import chromadb
    from chromadb.utils import embedding_functions
    from chromadb.config import Settings
    CHROMADB_AVAILABLE = True
except ImportError:
    chromadb = None
    embedding_functions = None
    Settings = None
    CHROMADB_AVAILABLE = False

try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except ImportError:
    genai = None
    GENAI_AVAILABLE = False

from app.memory.base import MemoryProvider
from app.config import config
from app.utils.logger import setup_logger

logger = setup_logger(__name__)

# Thread pool for sync operations
_executor = ThreadPoolExecutor(max_workers=4)

# Metrics lazy loading
_metrics = None


def get_metrics():
    """Lazy load metrics module."""
    global _metrics
    if _metrics is None:
        try:
            from app.memory.metrics import memory_metrics
            _metrics = memory_metrics
        except ImportError:
            _metrics = None
    return _metrics


def check_chromadb_available():
    """Check if ChromaDB is available and raise helpful error if not."""
    if not CHROMADB_AVAILABLE:
        raise ImportError(
            "ChromaDB is not installed. Please install it with: pip install chromadb\n"
            "Note: ChromaDB may not be available for Python 3.14+. Consider using Python 3.12."
        )


class GoogleGenerativeAIEmbeddingFunction:
    """
    Custom embedding function using Google Gemini API.
    Features:
    - Batch processing with parallel execution
    - Error handling with fallback
    - Async support via run_in_executor
    - Configurable concurrency
    - Caching (via ChromaDB)
    """
    
    def __init__(self, api_key: str, model: str = None, max_parallel: int = 4):
        genai.configure(api_key=api_key)
        self.model = model or config.chromadb.embedding_model
        self.dimension = config.chromadb.embedding_dimension
        self.max_parallel = max_parallel

    def __call__(self, input: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts (sync - called by ChromaDB).
        
        Args:
            input: List of text strings to embed
            
        Returns:
            List of embedding vectors
        """
        embeddings = []
        metrics = get_metrics()
        
        # Process in batches for efficiency
        batch_size = config.chromadb.batch_size
        
        for i in range(0, len(input), batch_size):
            batch = input[i:i + batch_size]
            batch_embeddings = self._embed_batch_sync(batch, metrics)
            embeddings.extend(batch_embeddings)
        
        return embeddings
    
    async def embed_async(self, input: List[str]) -> List[List[float]]:
        """
        Async version of embedding generation using thread pool.
        Use this for non-blocking embedding in async contexts.
        
        Args:
            input: List of text strings to embed
            
        Returns:
            List of embedding vectors
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(_executor, self.__call__, input)
    
    async def embed_parallel_async(self, input: List[str]) -> List[List[float]]:
        """
        Async embedding with parallel batch processing.
        Processes multiple batches concurrently for better throughput.
        
        Args:
            input: List of text strings to embed
            
        Returns:
            List of embedding vectors
        """
        if not input:
            return []
        
        batch_size = config.chromadb.batch_size
        batches = [input[i:i + batch_size] for i in range(0, len(input), batch_size)]
        
        # Use semaphore to limit concurrent API calls
        semaphore = asyncio.Semaphore(self.max_parallel)
        
        async def embed_batch(batch: List[str]) -> List[List[float]]:
            async with semaphore:
                loop = asyncio.get_event_loop()
                return await loop.run_in_executor(
                    _executor,
                    lambda: self._embed_batch_sync(batch, get_metrics())
                )
        
        # Process all batches in parallel (limited by semaphore)
        results = await asyncio.gather(*[embed_batch(b) for b in batches])
        
        # Flatten results
        embeddings = []
        for batch_result in results:
            embeddings.extend(batch_result)
        
        return embeddings
    
    def _embed_batch_sync(
        self, 
        texts: List[str], 
        metrics: Any
    ) -> List[List[float]]:
        """Embed a batch of texts synchronously."""
        embeddings = []
        
        for text in texts:
            try:
                start_time = datetime.now(timezone.utc)
                
                result = genai.embed_content(
                    model=self.model,
                    content=text,
                    task_type="retrieval_document"
                )
                embeddings.append(result['embedding'])
                
                if metrics:
                    duration = (datetime.now(timezone.utc) - start_time).total_seconds()
                    metrics.embedding_duration.labels(
                        model=self.model
                    ).observe(duration)
                    
            except Exception as e:
                logger.error(f"Embedding generation failed for text: {e}")
                # Return zero vector as fallback
                embeddings.append([0.0] * self.dimension)
                
                if metrics:
                    metrics.embedding_errors.labels(
                        model=self.model,
                        error_type=type(e).__name__
                    ).inc()
        
        return embeddings


class S3StorageManager:
    """
    Manages S3/MinIO storage for ChromaDB persistence.
    Handles upload/download and periodic sync.
    """
    
    def __init__(self):
        self.enabled = config.s3.enabled
        self.bucket = config.s3.bucket
        self.prefix = config.s3.prefix
        self._client = None
        self._sync_task = None
    
    async def initialize(self) -> bool:
        """Initialize S3 client if enabled."""
        if not self.enabled:
            return False
        
        try:
            import boto3
            from botocore.config import Config as BotoConfig
            
            boto_config = BotoConfig(
                retries={'max_attempts': 3, 'mode': 'adaptive'}
            )
            
            kwargs = {
                'config': boto_config,
                'region_name': config.s3.region
            }
            
            if config.s3.endpoint_url:
                kwargs['endpoint_url'] = config.s3.endpoint_url
            
            if config.s3.access_key and config.s3.secret_key:
                kwargs['aws_access_key_id'] = config.s3.access_key
                kwargs['aws_secret_access_key'] = config.s3.secret_key
            
            self._client = boto3.client('s3', **kwargs)
            
            # Verify bucket access
            self._client.head_bucket(Bucket=self.bucket)
            logger.info(f"S3 storage initialized: s3://{self.bucket}/{self.prefix}")
            
            return True
            
        except ImportError:
            logger.warning("boto3 not installed. S3 storage disabled.")
            self.enabled = False
            return False
            
        except Exception as e:
            logger.error(f"Failed to initialize S3 storage: {e}")
            self.enabled = False
            return False
    
    async def upload_directory(self, local_path: str) -> bool:
        """Upload local ChromaDB directory to S3."""
        if not self.enabled or not self._client:
            return False
        
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                _executor,
                partial(self._upload_directory_sync, local_path)
            )
            logger.info(f"Uploaded {local_path} to S3")
            return True
            
        except Exception as e:
            logger.error(f"Failed to upload to S3: {e}")
            return False
    
    def _upload_directory_sync(self, local_path: str) -> None:
        """Synchronous directory upload."""
        import os
        for root, dirs, files in os.walk(local_path):
            for file in files:
                local_file = os.path.join(root, file)
                relative_path = os.path.relpath(local_file, local_path)
                s3_key = f"{self.prefix}{relative_path}"
                
                self._client.upload_file(local_file, self.bucket, s3_key)
    
    async def download_directory(self, local_path: str) -> bool:
        """Download ChromaDB directory from S3."""
        if not self.enabled or not self._client:
            return False
        
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                _executor,
                partial(self._download_directory_sync, local_path)
            )
            logger.info(f"Downloaded S3 data to {local_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to download from S3: {e}")
            return False
    
    def _download_directory_sync(self, local_path: str) -> None:
        """Synchronous directory download."""
        import os
        
        # List all objects with prefix
        paginator = self._client.get_paginator('list_objects_v2')
        
        for page in paginator.paginate(Bucket=self.bucket, Prefix=self.prefix):
            for obj in page.get('Contents', []):
                s3_key = obj['Key']
                relative_path = s3_key[len(self.prefix):]
                local_file = os.path.join(local_path, relative_path)
                
                # Create directories if needed
                os.makedirs(os.path.dirname(local_file), exist_ok=True)
                
                self._client.download_file(self.bucket, s3_key, local_file)
    
    async def start_periodic_sync(self, local_path: str) -> None:
        """Start periodic sync to S3."""
        if not self.enabled:
            return
        
        async def sync_loop():
            while True:
                await asyncio.sleep(config.s3.sync_interval)
                await self.upload_directory(local_path)
        
        self._sync_task = asyncio.create_task(sync_loop())
        logger.info(f"Started S3 periodic sync every {config.s3.sync_interval}s")
    
    async def stop_periodic_sync(self) -> None:
        """Stop periodic sync."""
        if self._sync_task:
            self._sync_task.cancel()
            try:
                await self._sync_task
            except asyncio.CancelledError:
                pass
            self._sync_task = None


class VectorMemory(MemoryProvider):
    """
    Production-grade long-term memory implementation using ChromaDB.
    Features:
    - S3/MinIO persistence for cloud deployment
    - Batch embedding operations
    - Multi-tenant collection isolation
    - Health checks and monitoring
    - Configurable similarity thresholds
    """
    
    _instances: Dict[str, 'VectorMemory'] = {}
    _lock: asyncio.Lock = asyncio.Lock()
    
    def __init__(
        self, 
        collection_name: str = None,
        namespace: str = "default"
    ):
        self.namespace = namespace
        self.base_collection_name = collection_name or config.chromadb.collection_name
        
        # Apply tenant isolation if enabled
        if config.chromadb.tenant_isolation:
            self.collection_name = f"{namespace}_{self.base_collection_name}"
        else:
            self.collection_name = self.base_collection_name
        
        self.persist_directory = config.chromadb.persist_directory
        self.client = None
        self.collection = None
        self.embedding_fn = None
        self.s3_manager = S3StorageManager()
        self._initialized = False

    async def initialize(self) -> None:
        """Initialize ChromaDB with production configuration."""
        if self._initialized:
            return
        
        async with self._lock:
            if self._initialized:
                return
            
            try:
                # Initialize S3 and download existing data if available
                if await self.s3_manager.initialize():
                    await self.s3_manager.download_directory(self.persist_directory)
                
                # Create ChromaDB client based on mode
                client_mode = config.chromadb.client_mode
                
                if client_mode == "http":
                    self.client = chromadb.HttpClient(
                        host=config.chromadb.http_host,
                        port=config.chromadb.http_port
                    )
                elif client_mode == "ephemeral":
                    self.client = chromadb.Client()
                else:  # persistent (default)
                    os.makedirs(self.persist_directory, exist_ok=True)
                    self.client = chromadb.PersistentClient(
                        path=self.persist_directory,
                        settings=Settings(
                            anonymized_telemetry=False,
                            allow_reset=True
                        )
                    )
                
                # Initialize embedding function
                self.embedding_fn = GoogleGenerativeAIEmbeddingFunction(
                    api_key=config.GOOGLE_API_KEY,
                    model=config.chromadb.embedding_model
                )
                
                # Get or create collection
                self.collection = self.client.get_or_create_collection(
                    name=self.collection_name,
                    embedding_function=self.embedding_fn,
                    metadata={"hnsw:space": "cosine"}
                )
                
                # Start S3 periodic sync
                if self.s3_manager.enabled:
                    await self.s3_manager.start_periodic_sync(self.persist_directory)
                
                self._initialized = True
                logger.info(
                    f"VectorMemory initialized: collection={self.collection_name}, "
                    f"mode={client_mode}, s3={self.s3_manager.enabled}"
                )
                
                metrics = get_metrics()
                if metrics:
                    metrics.connection_status.labels(
                        component="chromadb",
                        status="connected"
                    ).set(1)
                
            except Exception as e:
                logger.error(f"Failed to initialize VectorMemory: {e}")
                
                metrics = get_metrics()
                if metrics:
                    metrics.connection_status.labels(
                        component="chromadb",
                        status="error"
                    ).set(1)
                
                raise

    async def add(
        self, 
        content: str, 
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Save a memory to the vector store.
        
        Args:
            content: Text content to store
            metadata: Optional metadata dictionary
            
        Returns:
            bool: True if successful
        """
        await self.initialize()
        
        metrics = get_metrics()
        start_time = datetime.now(timezone.utc)
        
        try:
            # Generate unique ID
            mem_id = str(uuid.uuid4())
            
            # Prepare metadata
            meta = metadata or {}
            meta["timestamp"] = datetime.now(timezone.utc).isoformat()
            meta["namespace"] = self.namespace
            
            # Run in thread pool (ChromaDB is sync)
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                _executor,
                partial(
                    self.collection.add,
                    documents=[content],
                    metadatas=[meta],
                    ids=[mem_id]
                )
            )
            
            if metrics:
                duration = (datetime.now(timezone.utc) - start_time).total_seconds()
                metrics.operation_duration.labels(
                    memory_type="semantic",
                    operation="add"
                ).observe(duration)
                metrics.operations_total.labels(
                    memory_type="semantic",
                    operation="add",
                    status="success"
                ).inc()
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to save to vector store: {e}")
            
            if metrics:
                metrics.operations_total.labels(
                    memory_type="semantic",
                    operation="add",
                    status="error"
                ).inc()
            
            return False

    async def add_batch(
        self, 
        contents: List[str], 
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> bool:
        """
        Add multiple memories in a single batch operation.
        
        Args:
            contents: List of text contents
            metadatas: Optional list of metadata dicts
            
        Returns:
            bool: True if all successful
        """
        await self.initialize()
        
        metrics = get_metrics()
        start_time = datetime.now(timezone.utc)
        
        try:
            # Generate IDs
            ids = [str(uuid.uuid4()) for _ in contents]
            
            # Prepare metadatas
            if metadatas is None:
                metadatas = [{} for _ in contents]
            
            timestamp = datetime.now(timezone.utc).isoformat()
            for meta in metadatas:
                meta["timestamp"] = timestamp
                meta["namespace"] = self.namespace
            
            # Process in batches
            batch_size = config.chromadb.batch_size
            
            for i in range(0, len(contents), batch_size):
                batch_end = min(i + batch_size, len(contents))
                
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(
                    _executor,
                    partial(
                        self.collection.add,
                        documents=contents[i:batch_end],
                        metadatas=metadatas[i:batch_end],
                        ids=ids[i:batch_end]
                    )
                )
            
            if metrics:
                duration = (datetime.now(timezone.utc) - start_time).total_seconds()
                metrics.operation_duration.labels(
                    memory_type="semantic",
                    operation="add_batch"
                ).observe(duration)
                metrics.operations_total.labels(
                    memory_type="semantic",
                    operation="add_batch",
                    status="success"
                ).inc()
                metrics.batch_size.labels(
                    memory_type="semantic"
                ).observe(len(contents))
            
            return True
            
        except Exception as e:
            logger.error(f"Batch add failed: {e}")
            
            if metrics:
                metrics.operations_total.labels(
                    memory_type="semantic",
                    operation="add_batch",
                    status="error"
                ).inc()
            
            return False

    async def search(
        self, 
        query: str, 
        limit: int = None,
        min_similarity: float = None,
        where: Dict[str, Any] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve semantically similar memories.
        
        Args:
            query: Search query text
            limit: Maximum results to return
            min_similarity: Minimum similarity threshold (0-1)
            where: Optional metadata filter
            
        Returns:
            List of memory items with content, metadata, and similarity
        """
        await self.initialize()
        
        metrics = get_metrics()
        start_time = datetime.now(timezone.utc)
        
        limit = limit or config.memory.semantic_search_limit
        min_similarity = min_similarity or config.memory.semantic_min_similarity
        
        try:
            # Run query in thread pool
            loop = asyncio.get_event_loop()
            
            query_kwargs = {
                "query_texts": [query],
                "n_results": limit
            }
            
            if where:
                query_kwargs["where"] = where
            
            results = await loop.run_in_executor(
                _executor,
                partial(self.collection.query, **query_kwargs)
            )
            
            memories = []
            if results['documents'] and results['documents'][0]:
                for i, doc in enumerate(results['documents'][0]):
                    # ChromaDB returns distances, convert to similarity
                    distance = results['distances'][0][i] if results['distances'] else 0
                    # For cosine distance: similarity = 1 - distance
                    similarity = 1 - distance
                    
                    # Filter by minimum similarity
                    if similarity >= min_similarity:
                        memories.append({
                            "content": doc,
                            "metadata": results['metadatas'][0][i] if results['metadatas'] else {},
                            "similarity": round(similarity, 4),
                            "id": results['ids'][0][i] if results['ids'] else None
                        })
            
            if metrics:
                duration = (datetime.now(timezone.utc) - start_time).total_seconds()
                metrics.operation_duration.labels(
                    memory_type="semantic",
                    operation="search"
                ).observe(duration)
                metrics.operations_total.labels(
                    memory_type="semantic",
                    operation="search",
                    status="success"
                ).inc()
                metrics.search_results.labels(
                    memory_type="semantic"
                ).observe(len(memories))
            
            return memories
            
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            
            if metrics:
                metrics.operations_total.labels(
                    memory_type="semantic",
                    operation="search",
                    status="error"
                ).inc()
            
            return []

    async def delete(self, ids: List[str]) -> bool:
        """Delete memories by ID."""
        await self.initialize()
        
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                _executor,
                partial(self.collection.delete, ids=ids)
            )
            return True
        except Exception as e:
            logger.error(f"Failed to delete memories: {e}")
            return False

    async def update(
        self, 
        id: str, 
        content: str = None, 
        metadata: Dict[str, Any] = None
    ) -> bool:
        """Update a memory by ID."""
        await self.initialize()
        
        try:
            update_kwargs = {"ids": [id]}
            
            if content:
                update_kwargs["documents"] = [content]
            if metadata:
                update_kwargs["metadatas"] = [metadata]
            
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                _executor,
                partial(self.collection.update, **update_kwargs)
            )
            return True
        except Exception as e:
            logger.error(f"Failed to update memory: {e}")
            return False

    async def get_count(self) -> int:
        """Get the number of items in the collection."""
        await self.initialize()
        
        try:
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(
                _executor,
                self.collection.count
            )
        except Exception:
            return 0

    async def clear(self) -> bool:
        """Clear all memories in the collection."""
        await self.initialize()
        
        metrics = get_metrics()
        
        try:
            # Delete and recreate collection
            loop = asyncio.get_event_loop()
            
            await loop.run_in_executor(
                _executor,
                partial(self.client.delete_collection, self.collection_name)
            )
            
            self.collection = await loop.run_in_executor(
                _executor,
                partial(
                    self.client.create_collection,
                    name=self.collection_name,
                    embedding_function=self.embedding_fn,
                    metadata={"hnsw:space": "cosine"}
                )
            )
            
            if metrics:
                metrics.operations_total.labels(
                    memory_type="semantic",
                    operation="clear",
                    status="success"
                ).inc()
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to clear vector store: {e}")
            
            if metrics:
                metrics.operations_total.labels(
                    memory_type="semantic",
                    operation="clear",
                    status="error"
                ).inc()
            
            return False

    async def health_check(self) -> Dict[str, Any]:
        """Check the health of the vector store."""
        try:
            await self.initialize()
            
            count = await self.get_count()
            
            return {
                "status": "healthy",
                "collection": self.collection_name,
                "document_count": count,
                "client_mode": config.chromadb.client_mode,
                "s3_enabled": self.s3_manager.enabled,
                "persist_directory": self.persist_directory
            }
            
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e)
            }

    async def sync_to_s3(self) -> bool:
        """Manually trigger S3 sync."""
        if self.s3_manager.enabled:
            return await self.s3_manager.upload_directory(self.persist_directory)
        return False

    async def shutdown(self) -> None:
        """Graceful shutdown."""
        if self.s3_manager.enabled:
            # Final sync before shutdown
            await self.s3_manager.upload_directory(self.persist_directory)
            await self.s3_manager.stop_periodic_sync()
        
        self._initialized = False


class VectorMemoryFactory:
    """Factory for creating VectorMemory instances with proper isolation."""
    
    _instances: Dict[str, VectorMemory] = {}
    _lock: asyncio.Lock = asyncio.Lock()
    
    @classmethod
    async def get_instance(
        cls,
        namespace: str = "default",
        collection_name: str = None
    ) -> VectorMemory:
        """
        Get or create a VectorMemory instance for a namespace.
        
        Args:
            namespace: Tenant namespace
            collection_name: Optional custom collection name
            
        Returns:
            Initialized VectorMemory instance
        """
        key = f"{namespace}:{collection_name or 'default'}"
        
        async with cls._lock:
            if key not in cls._instances:
                instance = VectorMemory(
                    collection_name=collection_name,
                    namespace=namespace
                )
                await instance.initialize()
                cls._instances[key] = instance
            
            return cls._instances[key]
    
    @classmethod
    async def shutdown_all(cls) -> None:
        """Shutdown all instances gracefully."""
        async with cls._lock:
            for instance in cls._instances.values():
                await instance.shutdown()
            cls._instances.clear()
