import os
import json
import re
from typing import List, Dict, Tuple, Optional
from abc import ABC, abstractmethod
from collections import defaultdict

import numpy as np


class DocumentChunker:
    """文档分块器"""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def chunk_text(self, text: str) -> List[str]:
        """
        将文本分割成多个块
        
        Args:
            text: 输入文本
        
        Returns:
            文本块列表
        """
        if not text or len(text.strip()) == 0:
            return []
        
        sentences = self._split_sentences(text)
        
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) > self.chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                
                current_chunk = sentence
            else:
                current_chunk += " " + sentence
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        overlapped_chunks = []
        for i, chunk in enumerate(chunks):
            if i > 0 and self.chunk_overlap > 0:
                prev_chunk = chunks[i-1]
                overlap_text = prev_chunk[-self.chunk_overlap:]
                chunk = overlap_text + " " + chunk
            
            overlapped_chunks.append(chunk)
        
        return overlapped_chunks
    
    def chunk_document(self, document: Dict) -> List[Dict]:
        """
        将文档分割成多个块
        
        Args:
            document: 文档字典，包含 'text' 和其他元数据
        
        Returns:
            带元数据的文本块列表
        """
        text = document.get('text', '') or document.get('summary', '')
        chunks = self.chunk_text(text)
        
        chunked_docs = []
        for i, chunk in enumerate(chunks):
            chunked_doc = {
                **document,
                'text': chunk,
                'chunk_index': i,
                'total_chunks': len(chunks)
            }
            chunked_docs.append(chunked_doc)
        
        return chunked_docs
    
    def _split_sentences(self, text: str) -> List[str]:
        """将文本分割成句子"""
        text = text.replace('\n', ' ')
        text = re.sub(r'\s+', ' ', text).strip()
        
        sentence_endings = r'(?<=[.!?])\s+(?=[A-Z])'
        sentences = re.split(sentence_endings, text)
        
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
        
        return sentences


class BaseVectorStore(ABC):
    """向量存储基类"""
    
    @abstractmethod
    def add_documents(self, documents: List[Dict], embeddings: List[np.ndarray]):
        """添加文档和嵌入向量"""
        pass
    
    @abstractmethod
    def search(self, query_embedding: np.ndarray, top_k: int = 10) -> List[Tuple[int, float]]:
        """搜索相似文档"""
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


class FAISSVectorStore(BaseVectorStore):
    """FAISS 向量存储"""
    
    def __init__(self, dimension: int = 768):
        self.dimension = dimension
        self.documents = []
        self.index = None
        self._initialized = False
    
    def _initialize(self):
        """初始化 FAISS 索引"""
        try:
            import faiss
            self.index = faiss.IndexFlatL2(self.dimension)
            self._initialized = True
        except ImportError:
            print("FAISS 未安装，使用简单的余弦相似度搜索")
            self.embeddings = []
            self._initialized = True
    
    def add_documents(self, documents: List[Dict], embeddings: List[np.ndarray]):
        """添加文档和嵌入向量"""
        if not self._initialized:
            self._initialize()
        
        if hasattr(self, 'index') and self.index is not None:
            import faiss
            embeddings_array = np.array(embeddings).astype('float32')
            faiss.normalize_L2(embeddings_array)
            self.index.add(embeddings_array)
        else:
            self.embeddings.extend(embeddings)
        
        self.documents.extend(documents)
    
    def search(self, query_embedding: np.ndarray, top_k: int = 10) -> List[Tuple[int, float]]:
        """搜索相似文档"""
        if len(self.documents) == 0:
            return []
        
        if hasattr(self, 'index') and self.index is not None:
            import faiss
            query_array = np.array([query_embedding]).astype('float32')
            faiss.normalize_L2(query_array)
            distances, indices = self.index.search(query_array, min(top_k, len(self.documents)))
            results = [(int(idx), float(dist)) for idx, dist in zip(indices[0], distances[0])]
        else:
            query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
            similarities = []
            
            for i, emb in enumerate(self.embeddings):
                emb_norm = emb / (np.linalg.norm(emb) + 1e-8)
                similarity = np.dot(query_norm, emb_norm)
                similarities.append((i, similarity))
            
            similarities.sort(key=lambda x: x[1], reverse=True)
            results = similarities[:top_k]
        
        return results
    
    def get_document(self, idx: int) -> Dict:
        """获取指定索引的文档"""
        if 0 <= idx < len(self.documents):
            return self.documents[idx]
        return {}
    
    def save(self, path: str):
        """保存到文件"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        if hasattr(self, 'index') and self.index is not None:
            import faiss
            faiss.write_index(self.index, f"{path}.faiss")
        
        with open(f"{path}.json", 'w', encoding='utf-8') as f:
            json.dump({
                'documents': self.documents,
                'dimension': self.dimension
            }, f, ensure_ascii=False, indent=2)
        
        print(f"向量存储已保存到: {path}")
    
    def load(self, path: str):
        """从文件加载"""
        with open(f"{path}.json", 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.documents = data['documents']
        self.dimension = data['dimension']
        
        faiss_path = f"{path}.faiss"
        if os.path.exists(faiss_path):
            try:
                import faiss
                self.index = faiss.read_index(faiss_path)
                self._initialized = True
            except ImportError:
                print("FAISS 未安装，无法加载 FAISS 索引")
                self._initialize()
        
        print(f"向量存储已从 {path} 加载，包含 {len(self.documents)} 个文档")
    
    def __len__(self):
        return len(self.documents)


class SimpleEmbeddingModel:
    """简单的嵌入模型（作为备用方案）"""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        self.model_name = model_name
        self.model = None
        self.dimension = 384
    
    def _load_model(self):
        """延迟加载模型"""
        if self.model is None:
            try:
                from sentence_transformers import SentenceTransformer
                print(f"正在加载嵌入模型: {self.model_name}")
                self.model = SentenceTransformer(self.model_name)
                self.dimension = self.model.get_sentence_embedding_dimension()
            except ImportError:
                print("sentence-transformers 未安装，使用随机嵌入作为备用")
                self.dimension = 384
    
    def encode(self, texts: List[str]) -> List[np.ndarray]:
        """
        编码文本为嵌入向量
        
        Args:
            texts: 文本列表
        
        Returns:
            嵌入向量列表
        """
        self._load_model()
        
        if self.model is not None:
            embeddings = self.model.encode(texts, show_progress_bar=False)
            return [emb.astype('float32') for emb in embeddings]
        else:
            return [np.random.randn(self.dimension).astype('float32') for _ in texts]
    
    def encode_single(self, text: str) -> np.ndarray:
        """编码单个文本"""
        return self.encode([text])[0]


class HybridRetriever:
    """混合检索器 - 结合语义检索和关键词检索"""
    
    def __init__(self, vector_store: BaseVectorStore, embedding_model: SimpleEmbeddingModel = None):
        self.vector_store = vector_store
        self.embedding_model = embedding_model or SimpleEmbeddingModel()
        self.idf = {}
    
    def build_idf(self, documents: List[Dict] = None):
        """
        构建 IDF (逆文档频率) 词典
        
        Args:
            documents: 文档列表，如果不提供则使用向量存储中的文档
        """
        if documents is None:
            documents = self.vector_store.documents
        
        doc_count = len(documents)
        word_doc_count = defaultdict(int)
        
        for doc in documents:
            text = doc.get('text', '').lower()
            words = set(re.findall(r'\b\w+\b', text))
            for word in words:
                word_doc_count[word] += 1
        
        for word, count in word_doc_count.items():
            self.idf[word] = np.log(doc_count / (count + 1))
    
    def semantic_search(self, query: str, top_k: int = 10) -> List[Tuple[Dict, float]]:
        """
        语义检索
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
        
        Returns:
            (文档, 相似度分数) 列表
        """
        query_embedding = self.embedding_model.encode_single(query)
        results = self.vector_store.search(query_embedding, top_k)
        
        return [
            (self.vector_store.get_document(idx), score)
            for idx, score in results
        ]
    
    def keyword_search(self, query: str, top_k: int = 10) -> List[Tuple[Dict, float]]:
        """
        关键词检索（基于 BM25 的简化版本）
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
        
        Returns:
            (文档, 分数) 列表
        """
        if not self.idf:
            self.build_idf()
        
        query_words = set(re.findall(r'\b\w+\b', query.lower()))
        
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
        
        return [
            (self.vector_store.get_document(idx), score)
            for idx, score in scores[:top_k]
        ]
    
    def hybrid_search(self, query: str, top_k: int = 10, 
                      semantic_weight: float = 0.7, 
                      keyword_weight: float = 0.3) -> List[Tuple[Dict, float]]:
        """
        混合检索 - 结合语义检索和关键词检索
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            semantic_weight: 语义检索权重
            keyword_weight: 关键词检索权重
        
        Returns:
            (文档, 综合分数) 列表
        """
        semantic_results = self.semantic_search(query, top_k * 2)
        keyword_results = self.keyword_search(query, top_k * 2)
        
        all_docs = {}
        
        for doc, score in semantic_results:
            doc_id = doc.get('id', str(doc))
            if doc_id not in all_docs:
                all_docs[doc_id] = {'doc': doc, 'semantic_score': 0, 'keyword_score': 0}
            all_docs[doc_id]['semantic_score'] = score
        
        for doc, score in keyword_results:
            doc_id = doc.get('id', str(doc))
            if doc_id not in all_docs:
                all_docs[doc_id] = {'doc': doc, 'semantic_score': 0, 'keyword_score': 0}
            all_docs[doc_id]['keyword_score'] = score
        
        combined_results = []
        for doc_id, data in all_docs.items():
            combined_score = (
                semantic_weight * data['semantic_score'] + 
                keyword_weight * data['keyword_score']
            )
            combined_results.append((data['doc'], combined_score))
        
        combined_results.sort(key=lambda x: x[1], reverse=True)
        
        return combined_results[:top_k]
    
    def rerank(self, query: str, results: List[Tuple[Dict, float]], 
               top_k: int = 10) -> List[Tuple[Dict, float]]:
        """
        重新排序结果（简单实现）
        
        Args:
            query: 查询文本
            results: 原始结果列表
            top_k: 返回结果数量
        
        Returns:
            重新排序后的结果
        """
        query_words = set(re.findall(r'\b\w+\b', query.lower()))
        
        reranked = []
        for doc, score in results:
            text = doc.get('text', '').lower()
            
            title = doc.get('title', '').lower()
            title_match = sum(1 for word in query_words if word in title)
            
            category_match = 0
            categories = doc.get('categories', [])
            for cat in categories:
                if isinstance(cat, str):
                    category_match += sum(1 for word in query_words if word in cat.lower())
            
            final_score = score + title_match * 0.1 + category_match * 0.05
            reranked.append((doc, final_score))
        
        reranked.sort(key=lambda x: x[1], reverse=True)
        
        return reranked[:top_k]


class RAGEngine:
    """RAG 检索增强生成引擎"""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        
        self.chunker = DocumentChunker(
            chunk_size=self.config.get('chunk_size', 500),
            chunk_overlap=self.config.get('chunk_overlap', 100)
        )
        
        self.embedding_model = SimpleEmbeddingModel(
            model_name=self.config.get('embedding_model', 'all-MiniLM-L6-v2')
        )
        
        self.vector_store = FAISSVectorStore(
            dimension=self.embedding_model.dimension
        )
        
        self.retriever = HybridRetriever(self.vector_store, self.embedding_model)
        
        self.documents = []
    
    def add_documents(self, documents: List[Dict]):
        """
        添加文档到 RAG 引擎
        
        Args:
            documents: 文档列表，每个文档包含 'text' 或 'summary' 字段
        """
        print(f"正在处理 {len(documents)} 篇文档...")
        
        all_chunks = []
        for doc in documents:
            chunks = self.chunker.chunk_document(doc)
            all_chunks.extend(chunks)
        
        print(f"生成了 {len(all_chunks)} 个文本块")
        
        texts = [chunk.get('text', '') for chunk in all_chunks]
        embeddings = self.embedding_model.encode(texts)
        
        self.vector_store.add_documents(all_chunks, embeddings)
        self.documents.extend(documents)
        
        self.retriever.build_idf(all_chunks)
        
        print(f"文档已添加到向量存储，共 {len(self.vector_store)} 个文本块")
    
    def retrieve(self, query: str, top_k: int = 10, 
                 use_hybrid: bool = True) -> List[Tuple[Dict, float]]:
        """
        检索相关文档
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            use_hybrid: 是否使用混合检索
        
        Returns:
            (文档, 分数) 列表
        """
        if use_hybrid:
            results = self.retriever.hybrid_search(query, top_k)
        else:
            results = self.retriever.semantic_search(query, top_k)
        
        results = self.retriever.rerank(query, results, top_k)
        
        return results
    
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
        
        context_parts = []
        source_docs = []
        current_length = 0
        
        for i, (doc, score) in enumerate(results):
            text = doc.get('text', '')
            title = doc.get('title', f"文档 {i+1}")
            authors = doc.get('authors', [])
            
            context_part = f"【来源 {i+1}】{title}\n"
            if authors:
                context_part += f"作者: {', '.join(authors[:3])}\n"
            context_part += f"内容: {text}\n\n"
            
            part_length = len(context_part)
            if current_length + part_length > max_context_length:
                break
            
            context_parts.append(context_part)
            source_docs.append(doc)
            current_length += part_length
        
        context = "".join(context_parts)
        
        return context, source_docs
    
    def get_statistics(self) -> Dict:
        """获取 RAG 引擎统计信息"""
        return {
            'total_documents': len(self.documents),
            'total_chunks': len(self.vector_store),
            'embedding_dimension': self.embedding_model.dimension,
            'chunk_size': self.chunker.chunk_size,
            'chunk_overlap': self.chunker.chunk_overlap
        }
    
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
            'idf': self.retriever.idf
        }
        
        with open(os.path.join(path, 'metadata.json'), 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        
        print(f"RAG 引擎已保存到: {path}")
    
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
            
            self.retriever.idf = metadata.get('idf', {})
        
        self.vector_store.load(os.path.join(path, 'vector_store'))
        
        print(f"RAG 引擎已从 {path} 加载")
