"""
Memory and Learning utilities for Financial RAG Agent.

Supports two backends:
1. Mem0 Cloud (if MEM0_API_KEY is set) - Easy cloud-based memory
2. AsyncSQLite (default) - Local async SQLite storage

Usage:
    # Auto-selects based on MEM0_API_KEY env var
    from financial_rag.utils.memory import memory, get_context
    
    # Force specific backend
    from financial_rag.utils.memory import get_memory_backend
    memory = get_memory_backend(backend="mem0")  # or "sqlite"
"""
import json
import asyncio
import os
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, Literal
from datetime import datetime
from pathlib import Path
import hashlib
from contextlib import asynccontextmanager

# Conditional imports
try:
    import aiosqlite
    AIOSQLITE_AVAILABLE = True
except ImportError:
    AIOSQLITE_AVAILABLE = False

try:
    from mem0 import MemoryClient
    MEM0_AVAILABLE = True
except ImportError:
    MEM0_AVAILABLE = False


# ==================== Configuration ====================

DEFAULT_DB_PATH = "data/memory/financial_rag_memory.db"
MEM0_API_KEY = os.getenv("MEM0_API_KEY")


# ==================== Abstract Base ====================

class BaseMemory(ABC):
    """Abstract base class for memory backends."""
    
    @abstractmethod
    async def initialize(self):
        """Initialize the memory backend."""
        pass
    
    @abstractmethod
    async def get_user_preferences(self, thread_id: str) -> Dict[str, Any]:
        """Get user preferences for a thread."""
        pass
    
    @abstractmethod
    async def update_preferences(self, thread_id: str, updates: Dict[str, Any]) -> Dict[str, Any]:
        """Update user preferences."""
        pass
    
    @abstractmethod
    async def store_feedback(
        self, thread_id: str, query: str, feedback: str, context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Store feedback and extract learnings."""
        pass
    
    @abstractmethod
    async def find_similar_queries(self, query: str, thread_id: str, limit: int = 5) -> List[Dict]:
        """Find similar past queries."""
        pass
    
    @abstractmethod
    async def store_query_outcome(
        self, thread_id: str, query: str, analysis: str, feedback: Optional[str], success: bool
    ):
        """Store query outcome for pattern matching."""
        pass
    
    @abstractmethod
    async def get_context_for_query(self, query: str, thread_id: str) -> Dict[str, Any]:
        """Get full context for a query."""
        pass
    
    @abstractmethod
    async def clear_thread_memory(self, thread_id: str):
        """Clear all memory for a thread."""
        pass
    
    @abstractmethod
    async def store_conversation_turn(
        self, thread_id: str, role: str, content: str, metadata: Optional[Dict[str, Any]] = None
    ):
        """Store a conversation turn (user or assistant message)."""
        pass
    
    @abstractmethod
    async def get_conversation_history(
        self, thread_id: str, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Retrieve conversation history for a thread."""
        pass
    
    def _get_default_preferences(self) -> Dict[str, Any]:
        """Return default user preferences."""
        return {
            "detail_level": "moderate",
            "format_preference": "mixed",
            "focus_areas": ["all"],
            "show_calculations": True,
            "include_citations": True,
            "risk_tolerance": "moderate",
            "expertise_level": "intermediate"
        }
    
    @staticmethod
    def _hash_query(query: str) -> str:
        """Create a hash of the query for deduplication."""
        normalized = " ".join(query.lower().split())
        return hashlib.md5(normalized.encode()).hexdigest()[:12]
    
    def _extract_learnings(self, feedback: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Extract structured learnings from feedback."""
        learnings = {
            "preference_updates": {},
            "patterns": [],
            "specific_requests": []
        }
        
        feedback_lower = feedback.lower()
        
        # Detail level detection
        if any(word in feedback_lower for word in ["more detail", "elaborate", "deeper", "expand"]):
            learnings["preference_updates"]["detail_level"] = "detailed"
        elif any(word in feedback_lower for word in ["too long", "brief", "shorter", "summary"]):
            learnings["preference_updates"]["detail_level"] = "brief"
        
        # Format detection
        if any(word in feedback_lower for word in ["bullet", "list", "points"]):
            learnings["preference_updates"]["format_preference"] = "bullets"
        elif any(word in feedback_lower for word in ["table", "comparison table"]):
            learnings["preference_updates"]["format_preference"] = "tables"
        
        # Focus area detection
        if "risk" in feedback_lower:
            learnings["patterns"].append("focus_on_risks")
        if "metric" in feedback_lower or "number" in feedback_lower:
            learnings["patterns"].append("focus_on_metrics")
        if "trend" in feedback_lower:
            learnings["patterns"].append("focus_on_trends")
        if "compare" in feedback_lower or "comparison" in feedback_lower:
            learnings["patterns"].append("focus_on_comparisons")
        
        return learnings


# ==================== Mem0 Backend ====================

class Mem0Memory(BaseMemory):
    """
    Mem0 Cloud-based memory backend.
    
    Uses Mem0's managed memory service for:
    - Automatic memory extraction and retrieval
    - Semantic search across memories
    - Built-in preference learning
    
    Requires MEM0_API_KEY environment variable.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """Initialize Mem0 client."""
        self.api_key = api_key or MEM0_API_KEY
        if not self.api_key:
            raise ValueError("MEM0_API_KEY not set. Set env var or pass api_key.")
        
        if not MEM0_AVAILABLE:
            raise ImportError("mem0 package not installed. Run: pip install mem0ai")
        
        self.client = MemoryClient(api_key=self.api_key)
        self._preferences_cache: Dict[str, Dict[str, Any]] = {}
        self._initialized = True
    
    async def initialize(self):
        """Mem0 is cloud-based, no initialization needed."""
        pass
    
    async def get_user_preferences(self, thread_id: str) -> Dict[str, Any]:
        """Get preferences from Mem0 memories."""
        if thread_id in self._preferences_cache:
            return self._preferences_cache[thread_id].copy()
        
        # Search for preference memories
        try:
            memories = await asyncio.to_thread(
                self.client.search,
                query="user preferences settings detail_level format",
                user_id=thread_id,
                limit=5
            )
            
            # Extract preferences from memories
            prefs = self._get_default_preferences()
            for mem in memories.get("results", []):
                memory_text = mem.get("memory", "").lower()
                if "detailed" in memory_text or "more detail" in memory_text:
                    prefs["detail_level"] = "detailed"
                elif "brief" in memory_text or "concise" in memory_text:
                    prefs["detail_level"] = "brief"
                if "bullet" in memory_text:
                    prefs["format_preference"] = "bullets"
                elif "table" in memory_text:
                    prefs["format_preference"] = "tables"
            
            self._preferences_cache[thread_id] = prefs
            return prefs
            
        except Exception:
            return self._get_default_preferences()
    
    async def update_preferences(self, thread_id: str, updates: Dict[str, Any]) -> Dict[str, Any]:
        """Store preference updates as Mem0 memories."""
        current = await self.get_user_preferences(thread_id)
        current.update(updates)
        current["last_updated"] = datetime.now().isoformat()
        
        # Store as memory
        pref_description = f"User preferences: {json.dumps(updates)}"
        await asyncio.to_thread(
            self.client.add,
            messages=[{"role": "system", "content": pref_description}],
            user_id=thread_id,
            metadata={"type": "preference", "updated_at": current["last_updated"]}
        )
        
        self._preferences_cache[thread_id] = current
        return current
    
    async def store_feedback(
        self, thread_id: str, query: str, feedback: str, context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Store feedback as Mem0 memory with auto-extraction."""
        # Mem0 automatically extracts and stores relevant information
        messages = [
            {"role": "user", "content": f"Query: {query}"},
            {"role": "assistant", "content": f"Context: {json.dumps(context)}"},
            {"role": "user", "content": f"Feedback: {feedback}"}
        ]
        
        await asyncio.to_thread(
            self.client.add,
            messages=messages,
            user_id=thread_id,
            metadata={
                "type": "feedback",
                "query_hash": self._hash_query(query),
                "timestamp": datetime.now().isoformat()
            }
        )
        
        # Extract learnings locally for immediate use
        learnings = self._extract_learnings(feedback, context)
        
        if learnings.get("preference_updates"):
            await self.update_preferences(thread_id, learnings["preference_updates"])
        
        return learnings
    
    async def find_similar_queries(self, query: str, thread_id: str, limit: int = 5) -> List[Dict]:
        """Use Mem0 semantic search to find similar past queries."""
        try:
            results = await asyncio.to_thread(
                self.client.search,
                query=query,
                user_id=thread_id,
                limit=limit
            )
            
            return [
                {
                    "query": mem.get("memory", ""),
                    "similarity": mem.get("score", 0),
                    "metadata": mem.get("metadata", {})
                }
                for mem in results.get("results", [])
            ]
        except Exception:
            return []
    
    async def store_query_outcome(
        self, thread_id: str, query: str, analysis: str, feedback: Optional[str], success: bool
    ):
        """Store query outcome as Mem0 memory."""
        messages = [
            {"role": "user", "content": query},
            {"role": "assistant", "content": analysis[:1000] if analysis else ""}
        ]
        
        if feedback:
            messages.append({"role": "user", "content": f"Feedback: {feedback}"})
        
        await asyncio.to_thread(
            self.client.add,
            messages=messages,
            user_id=thread_id,
            metadata={
                "type": "query_outcome",
                "success": success,
                "query_hash": self._hash_query(query),
                "timestamp": datetime.now().isoformat()
            }
        )
    
    async def get_context_for_query(self, query: str, thread_id: str) -> Dict[str, Any]:
        """Get context using Mem0 semantic search."""
        prefs_task = self.get_user_preferences(thread_id)
        similar_task = self.find_similar_queries(query, thread_id)
        
        prefs, similar = await asyncio.gather(prefs_task, similar_task)
        
        # Get all relevant memories
        try:
            all_memories = await asyncio.to_thread(
                self.client.get_all,
                user_id=thread_id,
                limit=20
            )
            recent_feedback = [
                m for m in all_memories.get("results", [])
                if m.get("metadata", {}).get("type") == "feedback"
            ][:5]
        except Exception:
            recent_feedback = []
        
        return {
            "preferences": prefs,
            "similar_queries": similar,
            "recent_feedback": recent_feedback,
            "learned_patterns": []  # Mem0 handles this internally
        }
    
    async def store_conversation_turn(
        self, thread_id: str, role: str, content: str, metadata: Optional[Dict[str, Any]] = None
    ):
        """Store a conversation turn as Mem0 memory."""
        messages = [{
            "role": role,
            "content": content
        }]
        
        meta = metadata or {}
        meta["type"] = "conversation_turn"
        meta["timestamp"] = datetime.now().isoformat()
        
        await asyncio.to_thread(
            self.client.add,
            messages=messages,
            user_id=thread_id,
            metadata=meta
        )
    
    async def get_conversation_history(
        self, thread_id: str, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Retrieve conversation history from Mem0."""
        limit = limit or 50
        
        try:
            # Search for conversation memories
            results = await asyncio.to_thread(
                self.client.search,
                query="conversation history",
                user_id=thread_id,
                limit=limit,
                filters={"type": "conversation_turn"}
            )
            
            history = []
            for mem in results.get("results", []):
                metadata = mem.get("metadata", {})
                history.append({
                    "role": metadata.get("role", "user"),
                    "content": mem.get("memory", ""),
                    "timestamp": metadata.get("timestamp", "")
                })
            
            # Sort by timestamp
            history.sort(key=lambda x: x.get("timestamp", ""))
            return history
            
        except Exception:
            return []
    
    async def clear_thread_memory(self, thread_id: str):
        """Delete all memories for a user."""
        self._preferences_cache.pop(thread_id, None)
        
        try:
            await asyncio.to_thread(
                self.client.delete_all,
                user_id=thread_id
            )
        except Exception:
            pass


# ==================== SQLite Backend ====================

class AsyncSqliteMemory(BaseMemory):
    """
    Async SQLite memory backend.
    
    Uses aiosqlite for async operations, compatible with LangGraph's async patterns.
    """
    
    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        """Initialize async memory with SQLite backend."""
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialized = False
        self._preferences_cache: Dict[str, Dict[str, Any]] = {}
        self._cache_max_size = 100
    
    @asynccontextmanager
    async def _get_connection(self):
        """Get async database connection with proper cleanup."""
        if not AIOSQLITE_AVAILABLE:
            raise ImportError("aiosqlite not installed. Run: pip install aiosqlite")
        
        conn = await aiosqlite.connect(str(self.db_path))
        conn.row_factory = aiosqlite.Row
        try:
            yield conn
        finally:
            await conn.close()
    
    async def initialize(self):
        """Initialize database schema."""
        if self._initialized:
            return
            
        async with self._get_connection() as conn:
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS preferences (
                    thread_id TEXT PRIMARY KEY,
                    data JSON NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    query TEXT NOT NULL,
                    query_hash TEXT NOT NULL,
                    feedback TEXT NOT NULL,
                    context JSON,
                    created_at TEXT NOT NULL
                )
            """)
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_feedback_thread 
                ON feedback(thread_id, created_at DESC)
            """)
            
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS query_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    query TEXT NOT NULL,
                    query_hash TEXT NOT NULL,
                    analysis_summary TEXT,
                    feedback TEXT,
                    success BOOLEAN NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                )
            """)
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_history_thread 
                ON query_history(thread_id, created_at DESC)
            """)
            
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS learned_patterns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    pattern_type TEXT NOT NULL,
                    pattern_value TEXT NOT NULL,
                    weight REAL DEFAULT 1.0,
                    created_at TEXT NOT NULL,
                    UNIQUE(thread_id, pattern_type, pattern_value)
                )
            """)
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_patterns_thread 
                ON learned_patterns(thread_id)
            """)
            
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS conversation_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata TEXT,
                    created_at TEXT NOT NULL
                )
            """)
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_conversation_thread 
                ON conversation_history(thread_id, created_at ASC)
            """)
            
            await conn.commit()
        
        self._initialized = True
    
    async def get_user_preferences(self, thread_id: str) -> Dict[str, Any]:
        """Get learned preferences for a user/thread."""
        if thread_id in self._preferences_cache:
            return self._preferences_cache[thread_id].copy()
        
        await self.initialize()
        
        async with self._get_connection() as conn:
            cursor = await conn.execute(
                "SELECT data FROM preferences WHERE thread_id = ?",
                (thread_id,)
            )
            row = await cursor.fetchone()
            
            if row:
                prefs = json.loads(row["data"])
                self._update_cache(thread_id, prefs)
                return prefs
        
        return self._get_default_preferences()
    
    async def update_preferences(self, thread_id: str, updates: Dict[str, Any]) -> Dict[str, Any]:
        """Update user preferences with new learnings."""
        await self.initialize()
        
        current = await self.get_user_preferences(thread_id)
        current.update(updates)
        current["last_updated"] = datetime.now().isoformat()
        
        now = datetime.now().isoformat()
        
        conn = await aiosqlite.connect(str(self.db_path))
        conn.row_factory = aiosqlite.Row
        try:
            await conn.execute("""
                INSERT INTO preferences (thread_id, data, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    data = excluded.data,
                    updated_at = excluded.updated_at
            """, (thread_id, json.dumps(current), now, now))
            await conn.commit()
        finally:
            await conn.close()
        
        self._update_cache(thread_id, current)
        return current
    
    def _update_cache(self, thread_id: str, prefs: Dict[str, Any]):
        """Update LRU cache, evicting oldest if full."""
        if len(self._preferences_cache) >= self._cache_max_size:
            oldest = next(iter(self._preferences_cache))
            del self._preferences_cache[oldest]
        self._preferences_cache[thread_id] = prefs.copy()
    
    async def store_feedback(
        self, thread_id: str, query: str, feedback: str, context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Store feedback and extract learnings."""
        await self.initialize()
        
        now = datetime.now().isoformat()
        query_hash = self._hash_query(query)
        
        async with self._get_connection() as conn:
            await conn.execute("""
                INSERT INTO feedback (thread_id, query, query_hash, feedback, context, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (thread_id, query, query_hash, feedback, json.dumps(context), now))
            await conn.commit()
        
        learnings = self._extract_learnings(feedback, context)
        
        if learnings.get("patterns"):
            await self._store_patterns(thread_id, learnings["patterns"])
        
        if learnings.get("preference_updates"):
            await self.update_preferences(thread_id, learnings["preference_updates"])
        
        return learnings
    
    async def _store_patterns(self, thread_id: str, patterns: List[str]):
        """Store learned patterns in database."""
        now = datetime.now().isoformat()
        
        async with self._get_connection() as conn:
            for pattern in patterns:
                await conn.execute("""
                    INSERT INTO learned_patterns (thread_id, pattern_type, pattern_value, created_at)
                    VALUES (?, 'focus', ?, ?)
                    ON CONFLICT(thread_id, pattern_type, pattern_value) DO UPDATE SET
                        weight = weight + 0.1
                """, (thread_id, pattern, now))
            await conn.commit()
    
    async def find_similar_queries(self, query: str, thread_id: str, limit: int = 5) -> List[Dict]:
        """Find similar past queries for context."""
        await self.initialize()
        
        async with self._get_connection() as conn:
            cursor = await conn.execute("""
                SELECT query, analysis_summary, feedback, success, created_at
                FROM query_history
                WHERE thread_id = ?
                ORDER BY created_at DESC
                LIMIT 50
            """, (thread_id,))
            rows = await cursor.fetchall()
        
        if not rows:
            return []
        
        query_words = set(query.lower().split())
        scored_matches = []
        
        for row in rows:
            past_words = set(row["query"].lower().split())
            overlap = len(query_words & past_words)
            if overlap > 2:
                scored_matches.append({
                    "query": row["query"],
                    "analysis_summary": row["analysis_summary"],
                    "feedback": row["feedback"],
                    "success": row["success"],
                    "created_at": row["created_at"],
                    "similarity": overlap / max(len(query_words), len(past_words))
                })
        
        scored_matches.sort(key=lambda x: x["similarity"], reverse=True)
        return scored_matches[:limit]
    
    async def store_query_outcome(
        self, thread_id: str, query: str, analysis: str, feedback: Optional[str], success: bool
    ):
        """Store query outcome for future pattern matching."""
        await self.initialize()
        
        now = datetime.now().isoformat()
        query_hash = self._hash_query(query)
        
        async with self._get_connection() as conn:
            await conn.execute("""
                INSERT INTO query_history 
                (thread_id, query, query_hash, analysis_summary, feedback, success, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (thread_id, query, query_hash, analysis[:500] if analysis else "", feedback, success, now))
            
            await conn.execute("""
                DELETE FROM query_history 
                WHERE thread_id = ? AND id NOT IN (
                    SELECT id FROM query_history 
                    WHERE thread_id = ? 
                    ORDER BY created_at DESC 
                    LIMIT 100
                )
            """, (thread_id, thread_id))
            
            await conn.commit()
    
    async def get_context_for_query(self, query: str, thread_id: str) -> Dict[str, Any]:
        """Build complete context for a query."""
        prefs_task = self.get_user_preferences(thread_id)
        similar_task = self.find_similar_queries(query, thread_id)
        feedback_task = self._get_recent_feedback(thread_id, limit=5)
        patterns_task = self._get_learned_patterns(thread_id)
        
        prefs, similar, feedback, patterns = await asyncio.gather(
            prefs_task, similar_task, feedback_task, patterns_task
        )
        
        return {
            "preferences": prefs,
            "similar_queries": similar,
            "recent_feedback": feedback,
            "learned_patterns": patterns
        }
    
    async def _get_recent_feedback(self, thread_id: str, limit: int = 5) -> List[Dict]:
        """Get most recent feedback entries."""
        await self.initialize()
        
        async with self._get_connection() as conn:
            cursor = await conn.execute("""
                SELECT query, feedback, context, created_at
                FROM feedback
                WHERE thread_id = ?
                ORDER BY created_at DESC
                LIMIT ?
            """, (thread_id, limit))
            rows = await cursor.fetchall()
        
        return [
            {
                "query": row["query"],
                "feedback": row["feedback"],
                "context": json.loads(row["context"]) if row["context"] else {},
                "created_at": row["created_at"]
            }
            for row in rows
        ]
    
    async def _get_learned_patterns(self, thread_id: str) -> List[Dict]:
        """Get learned patterns for thread."""
        await self.initialize()
        
        async with self._get_connection() as conn:
            cursor = await conn.execute("""
                SELECT pattern_type, pattern_value, weight
                FROM learned_patterns
                WHERE thread_id = ?
                ORDER BY weight DESC
                LIMIT 20
            """, (thread_id,))
            rows = await cursor.fetchall()
        
        return [
            {"type": row["pattern_type"], "value": row["pattern_value"], "weight": row["weight"]}
            for row in rows
        ]
    
    async def store_conversation_turn(
        self, thread_id: str, role: str, content: str, metadata: Optional[Dict[str, Any]] = None
    ):
        """Store a conversation turn."""
        await self.initialize()
        
        now = datetime.now().isoformat()
        metadata_json = json.dumps(metadata) if metadata else None
        
        async with self._get_connection() as conn:
            await conn.execute("""
                INSERT INTO conversation_history (thread_id, role, content, metadata, created_at)
                VALUES (?, ?, ?, ?, ?)
            """, (thread_id, role, content, metadata_json, now))
            
            # Keep only last 100 messages per thread
            await conn.execute("""
                DELETE FROM conversation_history 
                WHERE thread_id = ? AND id NOT IN (
                    SELECT id FROM conversation_history 
                    WHERE thread_id = ? 
                    ORDER BY created_at DESC 
                    LIMIT 100
                )
            """, (thread_id, thread_id))
            
            await conn.commit()
    
    async def get_conversation_history(
        self, thread_id: str, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Retrieve conversation history for a thread."""
        await self.initialize()
        
        limit = limit or 50  # Default to last 50 messages
        
        async with self._get_connection() as conn:
            cursor = await conn.execute("""
                SELECT role, content, metadata, created_at
                FROM conversation_history
                WHERE thread_id = ?
                ORDER BY created_at DESC
                LIMIT ?
            """, (thread_id, limit))
            rows = await cursor.fetchall()
        
        # Reverse to get chronological order
        history = []
        for row in reversed(rows):
            entry = {
                "role": row["role"],
                "content": row["content"],
                "timestamp": row["created_at"]
            }
            if row["metadata"]:
                entry["metadata"] = json.loads(row["metadata"])
            history.append(entry)
        
        return history
    
    async def clear_thread_memory(self, thread_id: str):
        """Clear all memory for a thread."""
        await self.initialize()
        
        self._preferences_cache.pop(thread_id, None)
        
        async with self._get_connection() as conn:
            await conn.execute("DELETE FROM preferences WHERE thread_id = ?", (thread_id,))
            await conn.execute("DELETE FROM feedback WHERE thread_id = ?", (thread_id,))
            await conn.execute("DELETE FROM query_history WHERE thread_id = ?", (thread_id,))
            await conn.execute("DELETE FROM learned_patterns WHERE thread_id = ?", (thread_id,))
            await conn.execute("DELETE FROM conversation_history WHERE thread_id = ?", (thread_id,))
            await conn.commit()
    
    async def get_stats(self, thread_id: str) -> Dict[str, Any]:
        """Get memory statistics for a thread."""
        await self.initialize()
        
        async with self._get_connection() as conn:
            feedback_count = await conn.execute_fetchall(
                "SELECT COUNT(*) as cnt FROM feedback WHERE thread_id = ?", (thread_id,)
            )
            history_count = await conn.execute_fetchall(
                "SELECT COUNT(*) as cnt FROM query_history WHERE thread_id = ?", (thread_id,)
            )
            pattern_count = await conn.execute_fetchall(
                "SELECT COUNT(*) as cnt FROM learned_patterns WHERE thread_id = ?", (thread_id,)
            )
        
        return {
            "feedback_entries": feedback_count[0][0] if feedback_count else 0,
            "query_history_entries": history_count[0][0] if history_count else 0,
            "learned_patterns": pattern_count[0][0] if pattern_count else 0,
            "cached": thread_id in self._preferences_cache
        }


# ==================== Backend Factory ====================

MemoryBackend = Literal["auto", "mem0", "sqlite"]


def get_memory_backend(
    backend: MemoryBackend = "auto",
    **kwargs
) -> BaseMemory:
    """
    Get the appropriate memory backend.
    
    Args:
        backend: Which backend to use
            - "auto": Use Mem0 if MEM0_API_KEY is set, else SQLite
            - "mem0": Force Mem0 (requires MEM0_API_KEY)
            - "sqlite": Force local SQLite
        **kwargs: Backend-specific options
            - db_path: SQLite database path
            - api_key: Mem0 API key
    
    Returns:
        Memory backend instance
    """
    if backend == "auto":
        if MEM0_API_KEY and MEM0_AVAILABLE:
            backend = "mem0"
        else:
            backend = "sqlite"
    
    if backend == "mem0":
        api_key = kwargs.get("api_key", MEM0_API_KEY)
        return Mem0Memory(api_key=api_key)
    else:
        db_path = kwargs.get("db_path", DEFAULT_DB_PATH)
        return AsyncSqliteMemory(db_path=db_path)


# ==================== Sync Wrapper ====================

class SyncMemoryWrapper:
    """
    Synchronous wrapper for async memory backends.
    
    Provides sync interface for use in non-async contexts.
    """
    
    def __init__(self, async_backend: BaseMemory):
        self._async = async_backend
        self._loop: Optional[asyncio.AbstractEventLoop] = None
    
    def _run(self, coro):
        """Run coroutine in sync context."""
        # Always use asyncio.run - it will handle the event loop
        return asyncio.run(coro)
    
    def get_user_preferences(self, thread_id: str) -> Dict[str, Any]:
        return self._run(self._async.get_user_preferences(thread_id))
    
    def update_preferences(self, thread_id: str, updates: Dict[str, Any]) -> Dict[str, Any]:
        return self._run(self._async.update_preferences(thread_id, updates))
    
    def store_feedback(
        self, thread_id: str, query: str, feedback: str, context: Dict[str, Any]
    ) -> Dict[str, Any]:
        return self._run(self._async.store_feedback(thread_id, query, feedback, context))
    
    def find_similar_queries(self, query: str, thread_id: str, limit: int = 5) -> List[Dict]:
        return self._run(self._async.find_similar_queries(query, thread_id, limit))
    
    def store_query_outcome(
        self, thread_id: str, query: str, analysis: str, feedback: Optional[str], success: bool
    ):
        return self._run(self._async.store_query_outcome(thread_id, query, analysis, feedback, success))
    
    def get_context_for_query(self, query: str, thread_id: str) -> Dict[str, Any]:
        return self._run(self._async.get_context_for_query(query, thread_id))
    
    def store_conversation_turn(
        self, thread_id: str, role: str, content: str, metadata: Optional[Dict[str, Any]] = None
    ):
        return self._run(self._async.store_conversation_turn(thread_id, role, content, metadata))
    
    def get_conversation_history(
        self, thread_id: str, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        return self._run(self._async.get_conversation_history(thread_id, limit))
    
    def clear_thread_memory(self, thread_id: str):
        return self._run(self._async.clear_thread_memory(thread_id))


# ==================== Global Instances ====================

# Auto-select backend based on environment
async_memory: BaseMemory = get_memory_backend("auto")

# Sync wrapper for backward compatibility
memory = SyncMemoryWrapper(async_memory)

# Expose backend type for debugging
ACTIVE_BACKEND = "mem0" if isinstance(async_memory, Mem0Memory) else "sqlite"


# ==================== Interface Functions ====================

async def async_update_from_feedback(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Async: Update memory from agent state feedback.
    """
    thread_id = state.get("thread_id", "default")
    feedback = state.get("human_feedback")
    
    if feedback:
        learnings = await async_memory.store_feedback(
            thread_id=thread_id,
            query=state.get("original_query", ""),
            feedback=feedback,
            context={
                "quality_scores": state.get("quality_scores", {}),
                "confidence": state.get("confidence", 0),
                "current_node": state.get("current_node", "")
            }
        )
        
        if learnings.get("preference_updates"):
            current_prefs = state.get("learned_prefs", {})
            current_prefs.update(learnings["preference_updates"])
            state["learned_prefs"] = current_prefs
    
    return state


async def async_get_context(query: str, thread_id: str) -> Dict[str, Any]:
    """
    Async: Get contextualized approach for a query.
    """
    return await async_memory.get_context_for_query(query, thread_id)


def update_from_feedback(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Sync: Update memory from agent state feedback.
    """
    thread_id = state.get("thread_id", "default")
    feedback = state.get("human_feedback")
    
    if feedback:
        learnings = memory.store_feedback(
            thread_id=thread_id,
            query=state.get("original_query", ""),
            feedback=feedback,
            context={
                "quality_scores": state.get("quality_scores", {}),
                "confidence": state.get("confidence", 0),
                "current_node": state.get("current_node", "")
            }
        )
        
        if learnings.get("preference_updates"):
            current_prefs = state.get("learned_prefs", {})
            current_prefs.update(learnings["preference_updates"])
            state["learned_prefs"] = current_prefs
    
    return state


def get_context(query: str, thread_id: str) -> Dict[str, Any]:
    """
    Sync: Get contextualized approach for a query.
    """
    return memory.get_context_for_query(query, thread_id)
