import os
from typing import Dict, Any
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CrawlerConfig:
    """爬虫配置"""
    delay: float = 1.0
    max_retries: int = 3
    max_results: int = 20
    sources: list = field(default_factory=lambda: ['arxiv', 'pubmed'])
    pubmed_api_key: str = None


@dataclass
class KnowledgeGraphConfig:
    """知识图谱配置"""
    entity_types: list = field(default_factory=lambda: [
        'research_topic', 'method', 'dataset', 'author', 'institution', 'concept'
    ])


@dataclass
class RAGConfig:
    """RAG 配置"""
    chunk_size: int = 500
    chunk_overlap: int = 100
    embedding_model: str = 'all-MiniLM-L6-v2'
    top_k: int = 5
    max_context_length: int = 4000


@dataclass
class LLMConfig:
    """LLM 配置"""
    model_type: str = 'simple'
    model_name: str = 'distilgpt2'
    device: str = 'cpu'
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    use_peft: bool = False
    peft_model_path: str = None
    max_new_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 0.9


@dataclass
class AnalyzerConfig:
    """分析器配置"""
    hot_topics_count: int = 10
    timeline_min_year: int = 2010


@dataclass
class OutputConfig:
    """输出配置"""
    output_dir: str = 'output'
    report_format: str = 'markdown'
    include_visualization: bool = True


@dataclass
class SystemConfig:
    """系统整体配置"""
    crawler: CrawlerConfig = field(default_factory=CrawlerConfig)
    knowledge_graph: KnowledgeGraphConfig = field(default_factory=KnowledgeGraphConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    analyzer: AnalyzerConfig = field(default_factory=AnalyzerConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'crawler': self.crawler.__dict__,
            'knowledge_graph': self.knowledge_graph.__dict__,
            'rag': self.rag.__dict__,
            'llm': self.llm.__dict__,
            'analyzer': self.analyzer.__dict__,
            'output': self.output.__dict__
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SystemConfig':
        """从字典创建配置"""
        config = cls()
        
        if 'crawler' in data:
            config.crawler = CrawlerConfig(**data['crawler'])
        if 'knowledge_graph' in data:
            config.knowledge_graph = KnowledgeGraphConfig(**data['knowledge_graph'])
        if 'rag' in data:
            config.rag = RAGConfig(**data['rag'])
        if 'llm' in data:
            config.llm = LLMConfig(**data['llm'])
        if 'analyzer' in data:
            config.analyzer = AnalyzerConfig(**data['analyzer'])
        if 'output' in data:
            config.output = OutputConfig(**data['output'])
        
        return config


_default_config = None


def get_default_config() -> SystemConfig:
    """获取默认配置"""
    global _default_config
    if _default_config is None:
        _default_config = SystemConfig()
    return _default_config


def load_config(config_path: str = None) -> SystemConfig:
    """
    从文件加载配置
    
    Args:
        config_path: 配置文件路径（JSON 格式）
    
    Returns:
        配置对象
    """
    import json
    
    if config_path is None:
        config_path = os.environ.get('LITERATURE_REVIEW_CONFIG', 'config.json')
    
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return SystemConfig.from_dict(data)
    
    print(f"配置文件 {config_path} 不存在，使用默认配置")
    return get_default_config()


def save_config(config: SystemConfig, config_path: str = 'config.json'):
    """
    保存配置到文件
    
    Args:
        config: 配置对象
        config_path: 输出文件路径
    """
    import json
    
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config.to_dict(), f, ensure_ascii=False, indent=2)
    
    print(f"配置已保存到: {config_path}")
