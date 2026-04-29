import os
import json
import re
import traceback
from typing import List, Dict, Tuple, Optional, Union
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from src.utils import (
    get_logger,
    RAGError,
    DataProcessingError,
    ConfigurationError,
    ModelError,
    log_exception,
    safe_execute,
    retry_on_exception,
    ErrorHandler
)
from src.config import RAGConfig

logger = get_logger()


@dataclass
class DocumentChunk:
    """文档块"""
    text: str
    metadata: Dict = field(default_factory=dict)
    chunk_index: int = 0
    total_chunks: int = 1
    embedding: np.ndarray = None
    
    def to_dict(self) -> Dict:
        return {
            'text': self.text,
            'metadata': self.metadata,
            'chunk_index': self.chunk_index,
            'total_chunks': self.total_chunks
        }


@dataclass
class RetrievalResult:
    """检索结果"""
    document: Dict
    score: float
    rank: int = 0
    retrieval_method: str = "unknown"
    reranked_score: float = None
    
    def to_dict(self) -> Dict:
        return {
            'document': self.document,
            'score': self.score,
            'rank': self.rank,
            'retrieval_method': self.retrieval_method,
            'reranked_score': self.reranked_score
        }


class DocumentChunker:
    """文档分块器"""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        if self.chunk_overlap >= self.chunk_size:
            logger.warning(f"chunk_overlap ({chunk_overlap}) >= chunk_size ({chunk_size}), 调整为 chunk_size/2")
            self.chunk_overlap = self.chunk_size // 2
        
        logger.info(f"文档分块器初始化: chunk_size={chunk_size}, chunk_overlap={chunk_overlap}")
    
    def chunk_text(self, text: str) -> List[str]:
        """
        将文本分割成多个块
        
        Args:
            text: 输入文本
        
        Returns:
            文本块列表
        """
        if not text or len(text.strip()) == 0:
            logger.debug("空文本，跳过分块")
            return []
        
        try:
            sentences = self._split_sentences(text)
            
            if not sentences:
                logger.debug("无法分割成句子，直接使用原始文本")
                return [text.strip()]
            
            chunks = []
            current_chunk = ""
            
            for sentence in sentences:
                if len(current_chunk) + len(sentence) > self.chunk_size:
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                    
                    current_chunk = sentence
                else:
                    if current_chunk:
                        current_chunk += " " + sentence
                    else:
                        current_chunk = sentence
            
            if current_chunk:
                chunks.append(current_chunk.strip())
            
            if self.chunk_overlap > 0 and len(chunks) > 1:
                chunks = self._add_overlap(chunks)
            
            logger.debug(f"文本分块完成: {len(chunks)} 个块 (原始长度: {len(text)})")
            return chunks
            
        except Exception as e:
            logger.error(f"文本分块失败: {e}")
            logger.error(traceback.format_exc())
            return [text.strip()] if text.strip() else []
    
    def _add_overlap(self, chunks: List[str]) -> List[str]:
        """添加重叠"""
        overlapped_chunks = []
        
        for i, chunk in enumerate(chunks):
            if i > 0:
                prev_chunk = chunks[i-1]
                overlap_text = prev_chunk[-self.chunk_overlap:]
                
                if len(overlap_text) < self.chunk_overlap:
                    overlap_text = prev_chunk
                
                last_space = overlap_text.rfind(' ')
                if last_space != -1:
                    overlap_text = overlap_text[last_space+1:]
                
                chunk = overlap_text + " " + chunk
            
            overlapped_chunks.append(chunk)
        
        return overlapped_chunks
    
    def chunk_document(self, document: Dict) -> List[DocumentChunk]:
        """
        将文档分割成多个块
        
        Args:
            document: 文档字典，包含 'text' 和其他元数据
        
        Returns:
            DocumentChunk 列表
        """
        text = document.get('text', '') or document.get('summary', '')
        
        if not text:
            logger.warning(f"文档没有文本内容: {document.get('title', 'Unknown')}")
            return []
        
        try:
            chunks = self.chunk_text(text)
            
            if not chunks:
                return []
            
            chunked_docs = []
            for i, chunk in enumerate(chunks):
                chunked_doc = DocumentChunk(
                    text=chunk,
                    metadata={
                        **{k: v for k, v in document.items() if k not in ['text', 'summary']},
                        'original_text_length': len(text)
                    },
                    chunk_index=i,
                    total_chunks=len(chunks)
                )
                chunked_docs.append(chunked_doc)
            
            logger.debug(f"文档分块完成: {len(chunked_docs)} 个块")
            return chunked_docs
            
        except Exception as e:
            logger.error(f"文档分块失败: {e}")
            return []
    
    def _split_sentences(self, text: str) -> List[str]:
        """将文本分割成句子"""
        try:
            text = text.replace('\n', ' ')
            text = re.sub(r'\s+', ' ', text).strip()
            
            sentence_endings = r'(?<=[.!?])\s+(?=[A-Z])'
            sentences = re.split(sentence_endings, text)
            
            sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
            
            if not sentences:
                if len(text) > 50:
                    mid = len(text) // 2
                    last_space = text[:mid].rfind(' ')
                    if last_space != -1:
                        return [text[:last_space].strip(), text[last_space:].strip()]
                return [text]
            
            return sentences
            
        except Exception as e:
            logger.error(f"句子分割失败: {e}")
            return [text] if text else []


class BaseEmbeddingModel(ABC):
    """嵌入模型基类"""
    
    @abstractmethod
    def encode(self, texts: List[str]) -> List[np.ndarray]:
        """编码文本为嵌入向量"""
        pass
    
    @abstractmethod
    def encode_single(self, text: str) -> np.ndarray:
        """编码单个文本"""
        pass


class SimpleEmbeddingModel(BaseEmbeddingModel):
    """简单的嵌入模型"""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        self.model_name = model_name
        self.model = None
        self.dimension = 384
        self._initialized = False
        
        logger.info(f"嵌入模型初始化: {model_name}")
    
    def _load_model(self):
        """延迟加载模型"""
        if self._initialized:
            return
        
        try:
            from sentence_transformers import SentenceTransformer
            
            logger.info(f"正在加载嵌入模型: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            self.dimension = self.model.get_sentence_embedding_dimension()
            self._initialized = True
            
            logger.info(f"嵌入模型加载完成，维度: {self.dimension}")
            
        except ImportError as e:
            logger.warning(f"sentence-transformers 未安装: {e}")
            logger.warning("使用随机嵌入作为备用方案（仅用于演示）")
            self._initialized = True
        except Exception as e:
            logger.error(f"加载嵌入模型失败: {e}")
            logger.error(traceback.format_exc())
            self._initialized = True
    
    @log_exception(logger=logger)
    def encode(self, texts: List[str]) -> List[np.ndarray]:
        """
        编码文本为嵌入向量
        
        Args:
            texts: 文本列表
        
        Returns:
            嵌入向量列表
        """
        self._load_model()
        
        if not texts:
            return []
        
        try:
            if self.model is not None:
                logger.debug(f"编码 {len(texts)} 个文本")
                embeddings = self.model.encode(texts, show_progress_bar=False)
                return [emb.astype('float32') for emb in embeddings]
            else:
                logger.warning("使用随机嵌入")
                return [np.random.randn(self.dimension).astype('float32') for _ in texts]
                
        except Exception as e:
            logger.error(f"编码失败: {e}")
            logger.error(traceback.format_exc())
            return [np.random.randn(self.dimension).astype('float32') for _ in texts]
    
    def encode_single(self, text: str) -> np.ndarray:
        """编码单个文本"""
        results = self.encode([text])
        return results[0] if results else np.random.randn(self.dimension).astype('float32')


class BaseVectorStore(ABC):
    """向量存储基类"""
    
    @abstractmethod
    def add_documents(self, documents: List[Dict], embeddings: List[np.ndarray]) -> int:
        """添加文档和嵌入向量，返回添加的数量"""
        pass
    
    @abstractmethod
    def search(self, query_embedding: np.ndarray, top_k: int = 10) -> List[Tuple[int, float]]:
        """搜索相似文档，返回 (索引, 分数) 列表"""
        pass
    
    @abstractmethod
    def get_document(self, idx: int) -> Dict:
        """获取指定索引的文档"""
        pass
    
    @abstractmethod
    def save(self, path: str):
        """保存到文件"""
        pass
    
    @abstractmethod
    def load(self, path: str):
        """从文件加载"""
        pass
    
    @abstractmethod
    def __len__(self):
        """返回文档数量"""
        pass


class FAISSVectorStore(BaseVectorStore):
    """FAISS 向量存储"""
    
    def __init__(self, dimension: int = 768):
        self.dimension = dimension
        self.documents = []
        self.index = None
        self.embeddings = []
        self._initialized = False
        
        logger.info(f"FAISS 向量存储初始化，维度: {dimension}")
    
    def _initialize(self):
        """初始化 FAISS 索引"""
        if self._initialized:
            return
        
        try:
            import faiss
            
            logger.info("使用 FAISS 索引")
            self.index = faiss.IndexFlatIP(self.dimension)
            self._initialized = True
            
        except ImportError as e:
            logger.warning(f"FAISS 未安装: {e}")
            logger.warning("使用简单的余弦相似度搜索（较慢）")
            self._initialized = True
        except Exception as e:
            logger.error(f"初始化 FAISS 索引失败: {e}")
            self._initialized = True
    
    @log_exception(logger=logger)
    def add_documents(self, documents: List[Dict], embeddings: List[np.ndarray]) -> int:
        """添加文档和嵌入向量"""
        if not self._initialized:
            self._initialize()
        
        if not documents or not embeddings:
            logger.warning("没有文档或嵌入向量可添加")
            return 0
        
        if len(documents) != len(embeddings):
            logger.warning(f"文档数量 ({len(documents)}) 与嵌入数量 ({len(embeddings)}) 不匹配")
            return 0
        
        try:
            if self.index is not None:
                import faiss
                
                embeddings_array = np.array(embeddings).astype('float32')
                norms = np.linalg.norm(embeddings_array, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                embeddings_normalized = embeddings_array / norms
                
                self.index.add(embeddings_normalized)
            else:
                for emb in embeddings:
                    norm = np.linalg.norm(emb)
                    if norm > 0:
                        self.embeddings.append(emb / norm)
                    else:
                        self.embeddings.append(emb)
            
            self.documents.extend(documents)
            
            logger.info(f"添加了 {len(documents)} 个文档到向量存储")
            return len(documents)
            
        except Exception as e:
            logger.error(f"添加文档失败: {e}")
            logger.error(traceback.format_exc())
            return 0
    
    @log_exception(logger=logger)
    def search(self, query_embedding: np.ndarray, top_k: int = 10) -> List[Tuple[int, float]]:
        """搜索相似文档"""
        if len(self.documents) == 0:
            logger.debug("向量存储为空，无搜索结果")
            return []
        
        if top_k <= 0:
            return []
        
        actual_k = min(top_k, len(self.documents))
        
        try:
            if self.index is not None:
                import faiss
                
                query_array = np.array([query_embedding]).astype('float32')
                query_norm = np.linalg.norm(query_array)
                if query_norm > 0:
                    query_array = query_array / query_norm
                
                distances, indices = self.index.search(query_array, actual_k)
                
                results = []
                for idx, dist in zip(indices[0], distances[0]):
                    if idx != -1 and idx < len(self.documents):
                        results.append((int(idx), float(dist)))
                
                return results
            else:
                query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
                similarities = []
                
                for i, emb in enumerate(self.embeddings):
                    emb_norm = emb / (np.linalg.norm(emb) + 1e-8)
                    similarity = np.dot(query_norm, emb_norm)
                    similarities.append((i, similarity))
                
                similarities.sort(key=lambda x: x[1], reverse=True)
                return similarities[:actual_k]
                
        except Exception as e:
            logger.error(f"搜索失败: {e}")
            logger.error(traceback.format_exc())
            return []
    
    def get_document(self, idx: int) -> Dict:
        """获取指定索引的文档"""
        if 0 <= idx < len(self.documents):
            return self.documents[idx]
        return {}
    
    @safe_execute(logger=logger, default_return=None)
    def save(self, path: str):
        """保存到文件"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        if self.index is not None:
            try:
                import faiss
                faiss.write_index(self.index, f"{path}.faiss")
                logger.info(f"FAISS 索引已保存到: {path}.faiss")
            except Exception as e:
                logger.error(f"保存 FAISS 索引失败: {e}")
        
        documents_for_save = []
        for doc in self.documents:
            doc_copy = {}
            for key, value in doc.items():
                if hasattr(value, '__dict__') and not isinstance(value, (str, int, float, list, dict)):
                    doc_copy[key] = str(value)
                else:
                    doc_copy[key] = value
            documents_for_save.append(doc_copy)
        
        metadata = {
            'documents': documents_for_save,
            'dimension': self.dimension,
            'embeddings_count': len(self.embeddings) if hasattr(self, 'embeddings') else 0
        }
        
        with open(f"{path}.json", 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2, default=str)
        
        logger.info(f"向量存储元数据已保存到: {path}.json")
    
    @safe_execute(logger=logger, default_return=None)
    def load(self, path: str):
        """从文件加载"""
        json_path = f"{path}.json"
        if not os.path.exists(json_path):
            logger.warning(f"向量存储文件不存在: {json_path}")
            return
        
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.documents = data.get('documents', [])
        self.dimension = data.get('dimension', self.dimension)
        
        faiss_path = f"{path}.faiss"
        if os.path.exists(faiss_path):
            try:
                import faiss
                self.index = faiss.read_index(faiss_path)
                self._initialized = True
                logger.info(f"FAISS 索引已从 {faiss_path} 加载")
            except ImportError:
                logger.warning("FAISS 未安装，无法加载 FAISS 索引")
                self._initialize()
            except Exception as e:
                logger.error(f"加载 FAISS 索引失败: {e}")
                self._initialize()
        
        logger.info(f"向量存储已从 {path} 加载，包含 {len(self.documents)} 个文档")
    
    def __len__(self):
        return len(self.documents)


class HybridRetriever:
    """混合检索器 - 结合语义检索和关键词检索"""
    
    def __init__(self, vector_store: BaseVectorStore, 
                 embedding_model: BaseEmbeddingModel = None,
                 semantic_weight: float = 0.7,
                 keyword_weight: float = 0.3):
        self.vector_store = vector_store
        self.embedding_model = embedding_model or SimpleEmbeddingModel()
        self.idf = {}
        self.semantic_weight = semantic_weight
        self.keyword_weight = keyword_weight
        
        logger.info(f"混合检索器初始化: semantic_weight={semantic_weight}, keyword_weight={keyword_weight}")
    
    def build_idf(self, documents: List[Dict] = None):
        """
        构建 IDF (逆文档频率) 词典
        
        Args:
            documents: 文档列表，如果不提供则使用向量存储中的文档
        """
        if documents is None:
            documents = self.vector_store.documents
        
        if not documents:
            logger.warning("没有文档用于构建 IDF 词典")
            return
        
        doc_count = len(documents)
        word_doc_count = defaultdict(int)
        
        for doc in documents:
            text = doc.get('text', '').lower()
            words = set(re.findall(r'\b\w+\b', text))
            for word in words:
                word_doc_count[word] += 1
        
        for word, count in word_doc_count.items():
            self.idf[word] = np.log(doc_count / (count + 1))
        
        logger.info(f"IDF 词典构建完成，包含 {len(self.idf)} 个词")
    
    @log_exception(logger=logger)
    def semantic_search(self, query: str, top_k: int = 10) -> List[RetrievalResult]:
        """
        语义检索
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
        
        Returns:
            RetrievalResult 列表
        """
        if len(self.vector_store) == 0:
            logger.debug("向量存储为空，语义检索无结果")
            return []
        
        try:
            query_embedding = self.embedding_model.encode_single(query)
            results = self.vector_store.search(query_embedding, top_k)
            
            retrieval_results = []
            for rank, (idx, score) in enumerate(results):
                doc = self.vector_store.get_document(idx)
                if doc:
                    retrieval_results.append(RetrievalResult(
                        document=doc,
                        score=score,
                        rank=rank + 1,
                        retrieval_method='semantic'
                    ))
            
            logger.debug(f"语义检索完成，返回 {len(retrieval_results)} 个结果")
            return retrieval_results
            
        except Exception as e:
            logger.error(f"语义检索失败: {e}")
            logger.error(traceback.format_exc())
            return []
    
    @log_exception(logger=logger)
    def keyword_search(self, query: str, top_k: int = 10) -> List[RetrievalResult]:
        """
        关键词检索（基于 BM25 的简化版本）
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
        
        Returns:
            RetrievalResult 列表
        """
        if len(self.vector_store) == 0:
            logger.debug("向量存储为空，关键词检索无结果")
            return []
        
        if not self.idf:
            self.build_idf()
        
        try:
            query_words = set(re.findall(r'\b\w+\b', query.lower()))
            
            if not query_words:
                logger.debug("查询中没有有效词，关键词检索无结果")
                return []
            
            scores = []
            for i, doc in enumerate(self.vector_store.documents):
                text = doc.get('text', '').lower()
                words = re.findall(r'\b\w+\b', text)
                
                score = 0.0
                for word in query_words:
                    if word in self.idf:
                        tf = words.count(word) / (len(words) + 1)
                        score += tf * self.idf[word]
                
                if score > 0:
                    scores.append((i, score))
            
            scores.sort(key=lambda x: x[1], reverse=True)
            
            retrieval_results = []
            for rank, (idx, score) in enumerate(scores[:top_k]):
                doc = self.vector_store.get_document(idx)
                if doc:
                    retrieval_results.append(RetrievalResult(
                        document=doc,
                        score=score,
                        rank=rank + 1,
                        retrieval_method='keyword'
                    ))
            
            logger.debug(f"关键词检索完成，返回 {len(retrieval_results)} 个结果")
            return retrieval_results
            
        except Exception as e:
            logger.error(f"关键词检索失败: {e}")
            logger.error(traceback.format_exc())
            return []
    
    @log_exception(logger=logger)
    def hybrid_search(self, query: str, top_k: int = 10) -> List[RetrievalResult]:
        """
        混合检索 - 结合语义检索和关键词检索
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
        
        Returns:
            RetrievalResult 列表
        """
        semantic_results = self.semantic_search(query, top_k * 2)
        keyword_results = self.keyword_search(query, top_k * 2)
        
        all_docs = {}
        
        for result in semantic_results:
            doc = result.document
            doc_id = doc.get('id', str(doc))
            if doc_id not in all_docs:
                all_docs[doc_id] = {
                    'doc': doc,
                    'semantic_score': 0,
                    'keyword_score': 0
                }
            all_docs[doc_id]['semantic_score'] = result.score
        
        for result in keyword_results:
            doc = result.document
            doc_id = doc.get('id', str(doc))
            if doc_id not in all_docs:
                all_docs[doc_id] = {
                    'doc': doc,
                    'semantic_score': 0,
                    'keyword_score': 0
                }
            all_docs[doc_id]['keyword_score'] = result.score
        
        combined_results = []
        for doc_id, data in all_docs.items():
            semantic_score = data['semantic_score']
            keyword_score = data['keyword_score']
            
            if semantic_score > 0 and keyword_score > 0:
                combined_score = (
                    self.semantic_weight * semantic_score + 
                    self.keyword_weight * keyword_score
                )
            else:
                combined_score = max(semantic_score, keyword_score)
            
            retrieval_method = 'hybrid'
            if semantic_score > 0 and keyword_score == 0:
                retrieval_method = 'semantic'
            elif keyword_score > 0 and semantic_score == 0:
                retrieval_method = 'keyword'
            
            combined_results.append(RetrievalResult(
                document=data['doc'],
                score=combined_score,
                retrieval_method=retrieval_method
            ))
        
        combined_results.sort(key=lambda x: x.score, reverse=True)
        
        for rank, result in enumerate(combined_results[:top_k]):
            result.rank = rank + 1
        
        logger.debug(f"混合检索完成，返回 {len(combined_results[:top_k])} 个结果")
        return combined_results[:top_k]
    
    @log_exception(logger=logger)
    def rerank(self, query: str, results: List[RetrievalResult], 
               top_k: int = 10) -> List[RetrievalResult]:
        """
        重新排序结果（基于启发式规则）
        
        Args:
            query: 查询文本
            results: 原始结果列表
            top_k: 返回结果数量
        
        Returns:
            重新排序后的结果
        """
        if not results:
            return []
        
        query_words = set(re.findall(r'\b\w+\b', query.lower()))
        query_lower = query.lower()
        
        reranked = []
        for result in results:
            doc = result.document
            text = doc.get('text', '').lower()
            title = doc.get('title', '').lower()
            
            title_match_score = 0
            for word in query_words:
                if word in title:
                    title_match_score += 1
            
            category_match_score = 0
            categories = doc.get('categories', [])
            for cat in categories:
                if isinstance(cat, str):
                    cat_lower = cat.lower()
                    for word in query_words:
                        if word in cat_lower:
                            category_match_score += 1
            
            exact_match_bonus = 0
            if query_lower in title:
                exact_match_bonus = 0.5
            elif query_lower in text:
                exact_match_bonus = 0.25
            
            final_score = result.score + title_match_score * 0.1 + category_match_score * 0.05 + exact_match_bonus
            
            result.reranked_score = final_score
            reranked.append((result, final_score))
        
        reranked.sort(key=lambda x: x[1], reverse=True)
        
        final_results = []
        for rank, (result, score) in enumerate(reranked[:top_k]):
            result.rank = rank + 1
            final_results.append(result)
        
        logger.debug(f"重排序完成，返回 {len(final_results)} 个结果")
        return final_results


class RAGEngine:
    """RAG 检索增强生成引擎"""
    
    def __init__(self, config: RAGConfig = None):
        self.config = config or RAGConfig()
        
        self.chunker = DocumentChunker(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap
        )
        
        self.embedding_model = SimpleEmbeddingModel(
            model_name=self.config.embedding_model
        )
        
        self.vector_store = FAISSVectorStore(
            dimension=self.embedding_model.dimension
        )
        
        self.retriever = HybridRetriever(
            vector_store=self.vector_store,
            embedding_model=self.embedding_model,
            semantic_weight=self.config.semantic_weight,
            keyword_weight=self.config.keyword_weight
        )
        
        self.documents = []
        
        logger.info(f"RAG 引擎初始化完成: chunk_size={self.config.chunk_size}, "
                   f"chunk_overlap={self.config.chunk_overlap}, "
                   f"embedding_model={self.config.embedding_model}")
    
    @log_exception(logger=logger)
    def add_documents(self, documents: List[Dict]) -> int:
        """
        添加文档到 RAG 引擎
        
        Args:
            documents: 文档列表，每个文档包含 'text' 或 'summary' 字段
        
        Returns:
            添加的文档块数量
        """
        if not documents:
            logger.warning("没有文档可添加")
            return 0
        
        logger.info(f"正在处理 {len(documents)} 篇文档...")
        
        all_chunks = []
        skipped_count = 0
        
        for doc in documents:
            chunks = self.chunker.chunk_document(doc)
            if chunks:
                all_chunks.extend(chunks)
            else:
                skipped_count += 1
        
        if skipped_count > 0:
            logger.warning(f"跳过了 {skipped_count} 篇无内容的文档")
        
        if not all_chunks:
            logger.warning("没有有效的文档块可添加")
            return 0
        
        logger.info(f"生成了 {len(all_chunks)} 个文本块")
        
        texts = [chunk.text for chunk in all_chunks]
        embeddings = self.embedding_model.encode(texts)
        
        chunk_dicts = [chunk.to_dict() for chunk in all_chunks]
        
        added_count = self.vector_store.add_documents(chunk_dicts, embeddings)
        self.documents.extend(documents)
        
        self.retriever.build_idf(chunk_dicts)
        
        logger.info(f"文档已添加到向量存储，共 {len(self.vector_store)} 个文本块")
        return added_count
    
    @log_exception(logger=logger)
    def retrieve(self, query: str, top_k: int = 10, 
                 use_hybrid: bool = True,
                 enable_rerank: bool = True) -> List[RetrievalResult]:
        """
        检索相关文档
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            use_hybrid: 是否使用混合检索
            enable_rerank: 是否启用重排序
        
        Returns:
            RetrievalResult 列表
        """
        if len(self.vector_store) == 0:
            logger.warning("向量存储为空，无法检索")
            return []
        
        try:
            if use_hybrid:
                results = self.retriever.hybrid_search(query, top_k * 2)
            else:
                results = self.retriever.semantic_search(query, top_k * 2)
            
            if enable_rerank:
                results = self.retriever.rerank(query, results, top_k)
            else:
                results = results[:top_k]
            
            logger.debug(f"检索完成，返回 {len(results)} 个结果")
            return results
            
        except Exception as e:
            logger.error(f"检索失败: {e}")
            logger.error(traceback.format_exc())
            return []
    
    @log_exception(logger=logger)
    def retrieve_for_generation(self, query: str, top_k: int = 5,
                                 max_context_length: int = 4000) -> Tuple[str, List[Dict]]:
        """
        检索并格式化用于生成的上下文
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            max_context_length: 最大上下文长度
        
        Returns:
            (格式化的上下文文本, 源文档列表)
        """
        results = self.retrieve(query, top_k)
        
        if not results:
            logger.warning("没有检索结果")
            return "", []
        
        context_parts = []
        source_docs = []
        current_length = 0
        
        for i, result in enumerate(results):
            doc = result.document
            text = doc.get('text', '')
            title = doc.get('title', f"文档 {i+1}")
            authors = doc.get('authors', [])
            score = result.score
            method = result.retrieval_method
            
            context_part = f"【来源 {i+1}】{title}\n"
            if authors:
                context_part += f"作者: {', '.join(authors[:3])}\n"
            context_part += f"相关性: {score:.4f} ({method})\n"
            context_part += f"内容: {text}\n\n"
            
            part_length = len(context_part)
            if current_length + part_length > max_context_length:
                remaining = max_context_length - current_length
                if remaining > 100:
                    context_part = context_part[:remaining] + "\n...（内容截断）\n\n"
                    context_parts.append(context_part)
                    source_docs.append(doc)
                break
            
            context_parts.append(context_part)
            source_docs.append(doc)
            current_length += part_length
        
        context = "".join(context_parts)
        
        logger.debug(f"生成上下文完成，长度: {len(context)} 字符，来源数: {len(source_docs)}")
        return context, source_docs
    
    def get_statistics(self) -> Dict:
        """获取 RAG 引擎统计信息"""
        return {
            'total_documents': len(self.documents),
            'total_chunks': len(self.vector_store),
            'embedding_dimension': self.embedding_model.dimension,
            'chunk_size': self.chunker.chunk_size,
            'chunk_overlap': self.chunker.chunk_overlap,
            'semantic_weight': self.retriever.semantic_weight,
            'keyword_weight': self.retriever.keyword_weight,
            'idf_dictionary_size': len(self.retriever.idf)
        }
    
    @safe_execute(logger=logger, default_return=None)
    def save(self, path: str):
        """
        保存 RAG 引擎状态
        
        Args:
            path: 保存路径
        """
        os.makedirs(path, exist_ok=True)
        
        self.vector_store.save(os.path.join(path, 'vector_store'))
        
        metadata = {
            'chunk_size': self.chunker.chunk_size,
            'chunk_overlap': self.chunker.chunk_overlap,
            'embedding_model': self.embedding_model.model_name,
            'total_documents': len(self.documents),
            'semantic_weight': self.retriever.semantic_weight,
            'keyword_weight': self.retriever.keyword_weight,
            'idf': self.retriever.idf
        }
        
        with open(os.path.join(path, 'metadata.json'), 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        
        logger.info(f"RAG 引擎已保存到: {path}")
    
    @safe_execute(logger=logger, default_return=None)
    def load(self, path: str):
        """
        加载 RAG 引擎状态
        
        Args:
            path: 加载路径
        """
        metadata_path = os.path.join(path, 'metadata.json')
        
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
            
            self.chunker = DocumentChunker(
                chunk_size=metadata.get('chunk_size', 500),
                chunk_overlap=metadata.get('chunk_overlap', 100)
            )
            
            self.embedding_model = SimpleEmbeddingModel(
                model_name=metadata.get('embedding_model', 'all-MiniLM-L6-v2')
            )
            
            self.retriever.semantic_weight = metadata.get('semantic_weight', 0.7)
            self.retriever.keyword_weight = metadata.get('keyword_weight', 0.3)
            self.retriever.idf = metadata.get('idf', {})
        
        self.vector_store.load(os.path.join(path, 'vector_store'))
        
        logger.info(f"RAG 引擎已从 {path} 加载")
    
    def is_empty(self) -> bool:
        """检查是否为空"""
        return len(self.vector_store) == 0
