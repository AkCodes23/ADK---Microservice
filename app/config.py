"""
Production-grade configuration for ADK Microservice.
Supports Redis, ChromaDB, S3, and memory-specific settings via environment variables.
"""
import os
from typing import Optional, List
from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings

# Load environment variables
load_dotenv()


class RedisConfig(BaseSettings):
    """Redis configuration with production features."""
    
    url: str = Field(default="redis://localhost:6379", alias="REDIS_URL")
    password: Optional[str] = Field(default=None, alias="REDIS_PASSWORD")
    ssl: bool = Field(default=False, alias="REDIS_SSL")
    ssl_cert_reqs: str = Field(default="required", alias="REDIS_SSL_CERT_REQS")
    
    # Connection pooling
    max_connections: int = Field(default=50, alias="REDIS_MAX_CONNECTIONS")
    min_connections: int = Field(default=5, alias="REDIS_MIN_CONNECTIONS")
    
    # Timeouts (seconds)
    socket_timeout: float = Field(default=5.0, alias="REDIS_SOCKET_TIMEOUT")
    socket_connect_timeout: float = Field(default=5.0, alias="REDIS_CONNECT_TIMEOUT")
    
    # Retry settings
    retry_on_timeout: bool = Field(default=True, alias="REDIS_RETRY_ON_TIMEOUT")
    max_retries: int = Field(default=3, alias="REDIS_MAX_RETRIES")
    retry_base_delay: float = Field(default=0.1, alias="REDIS_RETRY_BASE_DELAY")
    retry_max_delay: float = Field(default=2.0, alias="REDIS_RETRY_MAX_DELAY")
    
    # Cluster mode
    cluster_mode: bool = Field(default=False, alias="REDIS_CLUSTER_MODE")
    cluster_nodes: Optional[str] = Field(default=None, alias="REDIS_CLUSTER_NODES")
    
    # TTL settings (seconds)
    session_ttl: int = Field(default=86400, alias="REDIS_SESSION_TTL")  # 24 hours
    cache_ttl: int = Field(default=300, alias="REDIS_CACHE_TTL")  # 5 minutes
    
    model_config = {"extra": "ignore", "populate_by_name": True}
    
    @property
    def cluster_node_list(self) -> List[str]:
        """Parse cluster nodes from comma-separated string."""
        if self.cluster_nodes:
            return [node.strip() for node in self.cluster_nodes.split(",")]
        return []


class ChromaDBConfig(BaseSettings):
    """ChromaDB vector store configuration."""
    
    # Storage settings
    persist_directory: str = Field(default="./adk_memory_db", alias="CHROMADB_PERSIST_DIR")
    collection_name: str = Field(default="adk_knowledge_base", alias="CHROMADB_COLLECTION")
    
    # Client mode: 'persistent', 'http', 'ephemeral'
    client_mode: str = Field(default="persistent", alias="CHROMADB_CLIENT_MODE")
    http_host: str = Field(default="localhost", alias="CHROMADB_HTTP_HOST")
    http_port: int = Field(default=8000, alias="CHROMADB_HTTP_PORT")
    
    # Embedding settings
    embedding_model: str = Field(default="models/embedding-001", alias="CHROMADB_EMBEDDING_MODEL")
    embedding_dimension: int = Field(default=768, alias="CHROMADB_EMBEDDING_DIM")
    
    # Batch settings
    batch_size: int = Field(default=100, alias="CHROMADB_BATCH_SIZE")
    
    # Multi-tenancy
    tenant_isolation: bool = Field(default=True, alias="CHROMADB_TENANT_ISOLATION")
    
    model_config = {"extra": "ignore", "populate_by_name": True}


class S3StorageConfig(BaseSettings):
    """S3/MinIO storage configuration for ChromaDB persistence."""
    
    enabled: bool = Field(default=False, alias="S3_ENABLED")
    bucket: str = Field(default="adk-memory", alias="S3_BUCKET")
    prefix: str = Field(default="chromadb/", alias="S3_PREFIX")
    
    # AWS credentials (or MinIO)
    endpoint_url: Optional[str] = Field(default=None, alias="S3_ENDPOINT_URL")
    access_key: Optional[str] = Field(default=None, alias="AWS_ACCESS_KEY_ID")
    secret_key: Optional[str] = Field(default=None, alias="AWS_SECRET_ACCESS_KEY")
    region: str = Field(default="us-east-1", alias="AWS_REGION")
    
    # Sync settings
    sync_interval: int = Field(default=300, alias="S3_SYNC_INTERVAL")  # seconds
    
    model_config = {"extra": "ignore", "populate_by_name": True}


class CircuitBreakerConfig(BaseSettings):
    """Circuit breaker configuration."""
    
    failure_threshold: int = Field(default=5, alias="CIRCUIT_FAILURE_THRESHOLD")
    recovery_timeout: int = Field(default=60, alias="CIRCUIT_RECOVERY_TIMEOUT")
    half_open_requests: int = Field(default=3, alias="CIRCUIT_HALF_OPEN_REQUESTS")
    
    model_config = {"extra": "ignore", "populate_by_name": True}


class MemoryCompressionConfig(BaseSettings):
    """Memory compression/summarization configuration."""
    
    enabled: bool = Field(default=True, alias="MEMORY_COMPRESSION_ENABLED")
    max_tokens: int = Field(default=4000, alias="MEMORY_MAX_TOKENS")
    summarization_threshold: int = Field(default=3000, alias="MEMORY_SUMMARIZATION_THRESHOLD")
    summary_max_tokens: int = Field(default=500, alias="MEMORY_SUMMARY_MAX_TOKENS")
    summarization_model: str = Field(default="gemini-2.0-flash-exp", alias="MEMORY_SUMMARIZATION_MODEL")
    
    model_config = {"extra": "ignore", "populate_by_name": True}


class MemoryConfig(BaseSettings):
    """Unified memory configuration."""
    
    # Feature flags
    episodic_enabled: bool = Field(default=True, alias="MEMORY_EPISODIC_ENABLED")
    semantic_enabled: bool = Field(default=True, alias="MEMORY_SEMANTIC_ENABLED")
    procedural_enabled: bool = Field(default=True, alias="MEMORY_PROCEDURAL_ENABLED")
    
    # Episodic memory (short-term) settings
    episodic_max_items: int = Field(default=100, alias="MEMORY_EPISODIC_MAX_ITEMS")
    episodic_context_window: int = Field(default=10, alias="MEMORY_EPISODIC_CONTEXT_WINDOW")
    
    # Semantic memory (long-term) settings
    semantic_search_limit: int = Field(default=5, alias="MEMORY_SEMANTIC_SEARCH_LIMIT")
    semantic_min_similarity: float = Field(default=0.7, alias="MEMORY_SEMANTIC_MIN_SIMILARITY")
    
    # Procedural memory settings
    procedural_examples_file: str = Field(
        default="app/data/tool_examples.json", 
        alias="MEMORY_PROCEDURAL_FILE"
    )
    
    model_config = {"extra": "ignore", "populate_by_name": True}


class RateLimitConfig(BaseSettings):
    """Rate limiting configuration."""
    
    requests_per_minute: int = Field(default=60, alias="RATE_LIMIT_REQUESTS_PER_MINUTE")
    burst_size: int = Field(default=10, alias="RATE_LIMIT_BURST_SIZE")
    enabled: bool = Field(default=True, alias="RATE_LIMIT_ENABLED")
    
    # Cleanup interval in seconds
    cleanup_interval: int = Field(default=300, alias="RATE_LIMIT_CLEANUP_INTERVAL")
    
    model_config = {"extra": "ignore", "populate_by_name": True}


class LoggingConfig(BaseSettings):
    """Logging configuration with structured logging support."""
    
    # Format: 'text' or 'json'
    format: str = Field(default="text", alias="LOG_FORMAT")
    
    # Include request IDs for tracing
    include_request_id: bool = Field(default=True, alias="LOG_INCLUDE_REQUEST_ID")
    
    # Additional fields to include in structured logs
    include_timestamp: bool = Field(default=True, alias="LOG_INCLUDE_TIMESTAMP")
    include_level: bool = Field(default=True, alias="LOG_INCLUDE_LEVEL")
    include_module: bool = Field(default=True, alias="LOG_INCLUDE_MODULE")
    
    model_config = {"extra": "ignore", "populate_by_name": True}


class RequestTimeoutConfig(BaseSettings):
    """Request timeout configuration."""
    
    # Default timeout in seconds
    default_timeout: float = Field(default=30.0, alias="REQUEST_TIMEOUT_DEFAULT")
    
    # Agent-specific timeout (can be longer for complex tasks)
    agent_timeout: float = Field(default=60.0, alias="REQUEST_TIMEOUT_AGENT")
    
    # Health check timeout
    health_timeout: float = Field(default=5.0, alias="REQUEST_TIMEOUT_HEALTH")
    
    model_config = {"extra": "ignore", "populate_by_name": True}


class HealthCheckConfig(BaseSettings):
    """Health check caching configuration."""
    
    # Cache duration in seconds
    cache_ttl: int = Field(default=30, alias="HEALTH_CHECK_CACHE_TTL")
    
    # Enable caching
    cache_enabled: bool = Field(default=True, alias="HEALTH_CHECK_CACHE_ENABLED")
    
    model_config = {"extra": "ignore", "populate_by_name": True}


class Config:
    """Main configuration class for ADK microservice."""
    
    # Google Cloud
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
    GOOGLE_PROJECT_ID: str = os.getenv("GOOGLE_PROJECT_ID", "")
    
    # Model
    DEFAULT_MODEL: str = os.getenv("DEFAULT_MODEL", "gemini-2.0-flash-exp")
    
    # API
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8080"))
    
    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    
    # Environment
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")
    DEBUG: bool = os.getenv("DEBUG", "false").lower() == "true"
    
    # Sub-configurations
    redis: RedisConfig = RedisConfig()
    chromadb: ChromaDBConfig = ChromaDBConfig()
    s3: S3StorageConfig = S3StorageConfig()
    circuit_breaker: CircuitBreakerConfig = CircuitBreakerConfig()
    memory: MemoryConfig = MemoryConfig()
    memory_compression: MemoryCompressionConfig = MemoryCompressionConfig()
    rate_limit: RateLimitConfig = RateLimitConfig()
    logging: LoggingConfig = LoggingConfig()
    request_timeout: RequestTimeoutConfig = RequestTimeoutConfig()
    health_check: HealthCheckConfig = HealthCheckConfig()
    
    @classmethod
    def validate(cls) -> bool:
        """Validate configuration."""
        if not cls.GOOGLE_API_KEY:
            print("Warning: GOOGLE_API_KEY not set. Using mock mode.")
        return True
    
    @classmethod
    def is_production(cls) -> bool:
        """Check if running in production environment."""
        return cls.ENVIRONMENT.lower() == "production"


# Global config instance
config = Config()
