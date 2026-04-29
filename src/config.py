import os
import json
import copy
from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass, field, asdict, fields
from pathlib import Path
from enum import Enum

from src.utils import (
    get_logger,
    ConfigurationError,
    safe_execute,
    log_exception
)

logger = get_logger()


class DomainType(Enum):
    """领域类型枚举"""
    GENERAL = "general"
    COMPUTER_SCIENCE = "computer_science"
    MEDICINE = "medicine"
    BIOLOGY = "biology"
    CHEMISTRY = "chemistry"
    PHYSICS = "physics"
    ECONOMICS = "economics"
    SOCIAL_SCIENCE = "social_science"
    ENGINEERING = "engineering"


@dataclass
class EntityPattern:
    """实体抽取模式配置"""
    entity_type: str
    name: str = ""
    description: str = ""
    keywords: List[str] = field(default_factory=list)
    regex_patterns: List[str] = field(default_factory=list)
    extract_from_metadata: bool = True
    extract_from_text: bool = True
    confidence: float = 0.7
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'EntityPattern':
        return cls(**data)


@dataclass
class RelationPattern:
    """关系抽取模式配置"""
    relation_type: str
    name: str = ""
    description: str = ""
    trigger_words: List[str] = field(default_factory=list)
    regex_patterns: List[str] = field(default_factory=list)
    source_entity_types: List[str] = field(default_factory=list)
    target_entity_types: List[str] = field(default_factory=list)
    confidence: float = 0.6
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'RelationPattern':
        return cls(**data)


@dataclass
class PromptTemplate:
    """LLM 提示词模板配置"""
    template_id: str
    name: str = ""
    description: str = ""
    template: str = ""
    variables: List[str] = field(default_factory=list)
    max_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 0.9
    
    def format(self, **kwargs) -> str:
        """格式化模板"""
        try:
            return self.template.format(**kwargs)
        except KeyError as e:
            logger.warning(f"模板变量缺失: {e}")
            return self.template
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'PromptTemplate':
        return cls(**data)


@dataclass
class DomainTemplate:
    """领域模板配置"""
    domain_id: str
    domain_name: str = ""
    description: str = ""
    domain_type: str = "general"
    
    entity_patterns: Dict[str, EntityPattern] = field(default_factory=dict)
    relation_patterns: Dict[str, RelationPattern] = field(default_factory=dict)
    prompt_templates: Dict[str, PromptTemplate] = field(default_factory=dict)
    
    search_keywords: List[str] = field(default_factory=list)
    exclude_keywords: List[str] = field(default_factory=list)
    
    custom_settings: Dict[str, Any] = field(default_factory=dict)
    
    def get_entity_pattern(self, entity_type: str) -> Optional[EntityPattern]:
        """获取实体抽取模式"""
        return self.entity_patterns.get(entity_type)
    
    def get_relation_pattern(self, relation_type: str) -> Optional[RelationPattern]:
        """获取关系抽取模式"""
        return self.relation_patterns.get(relation_type)
    
    def get_prompt_template(self, template_id: str) -> Optional[PromptTemplate]:
        """获取提示词模板"""
        return self.prompt_templates.get(template_id)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'domain_id': self.domain_id,
            'domain_name': self.domain_name,
            'description': self.description,
            'domain_type': self.domain_type,
            'entity_patterns': {k: v.to_dict() for k, v in self.entity_patterns.items()},
            'relation_patterns': {k: v.to_dict() for k, v in self.relation_patterns.items()},
            'prompt_templates': {k: v.to_dict() for k, v in self.prompt_templates.items()},
            'search_keywords': self.search_keywords,
            'exclude_keywords': self.exclude_keywords,
            'custom_settings': self.custom_settings
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'DomainTemplate':
        """从字典创建领域模板"""
        template = cls(
            domain_id=data.get('domain_id', 'custom'),
            domain_name=data.get('domain_name', ''),
            description=data.get('description', ''),
            domain_type=data.get('domain_type', 'general'),
            search_keywords=data.get('search_keywords', []),
            exclude_keywords=data.get('exclude_keywords', []),
            custom_settings=data.get('custom_settings', {})
        )
        
        for entity_type, pattern_data in data.get('entity_patterns', {}).items():
            template.entity_patterns[entity_type] = EntityPattern.from_dict(pattern_data)
        
        for relation_type, pattern_data in data.get('relation_patterns', {}).items():
            template.relation_patterns[relation_type] = RelationPattern.from_dict(pattern_data)
        
        for template_id, template_data in data.get('prompt_templates', {}).items():
            template.prompt_templates[template_id] = PromptTemplate.from_dict(template_data)
        
        return template


def create_default_domain_template() -> DomainTemplate:
    """创建默认领域模板"""
    template = DomainTemplate(
        domain_id="default",
        domain_name="通用领域",
        description="默认的通用领域模板，适用于大多数场景",
        domain_type="general"
    )
    
    template.entity_patterns = {
        'research_topic': EntityPattern(
            entity_type='research_topic',
            name='研究主题',
            description='研究领域和主题',
            keywords=[],
            extract_from_metadata=True,
            extract_from_text=False,
            confidence=0.9
        ),
        'method': EntityPattern(
            entity_type='method',
            name='方法/技术',
            description='研究中使用的方法和技术',
            keywords=[
                'algorithm', 'method', 'approach', 'technique', 'framework',
                'model', 'network', 'system', 'architecture', 'strategy',
                'neural network', 'deep learning', 'machine learning',
                'transformer', 'CNN', 'RNN', 'LSTM', 'GAN', 'BERT',
                'random forest', 'SVM', 'regression', 'classification',
                'clustering', 'reinforcement learning', 'optimization'
            ],
            extract_from_metadata=False,
            extract_from_text=True,
            confidence=0.7
        ),
        'dataset': EntityPattern(
            entity_type='dataset',
            name='数据集',
            description='研究中使用的数据集',
            keywords=[
                'dataset', 'corpus', 'benchmark', 'collection', 'data set',
                'ImageNet', 'COCO', 'MNIST', 'CIFAR', 'WikiText',
                'PubMed', 'ArXiv', 'Common Crawl', 'SQuAD', 'GLUE'
            ],
            extract_from_metadata=False,
            extract_from_text=True,
            confidence=0.7
        ),
        'author': EntityPattern(
            entity_type='author',
            name='作者',
            description='论文作者',
            keywords=[],
            extract_from_metadata=True,
            extract_from_text=False,
            confidence=1.0
        ),
        'institution': EntityPattern(
            entity_type='institution',
            name='机构',
            description='研究机构',
            keywords=[],
            extract_from_metadata=False,
            extract_from_text=True,
            confidence=0.6
        ),
        'concept': EntityPattern(
            entity_type='concept',
            name='关键概念',
            description='文中提到的关键概念',
            keywords=[],
            extract_from_metadata=False,
            extract_from_text=True,
            confidence=0.5
        )
    }
    
    template.relation_patterns = {
        'uses_method': RelationPattern(
            relation_type='uses_method',
            name='使用方法',
            description='研究使用了某种方法',
            trigger_words=['use', 'using', 'used', 'employ', 'utilize', 'apply'],
            source_entity_types=['research_topic', 'paper'],
            target_entity_types=['method'],
            confidence=0.6
        ),
        'proposes': RelationPattern(
            relation_type='proposes',
            name='提出',
            description='研究提出了某种方法或概念',
            trigger_words=['propose', 'proposed', 'introduce', 'introduce', 'present'],
            source_entity_types=['paper', 'author'],
            target_entity_types=['method', 'concept', 'dataset'],
            confidence=0.6
        ),
        'improves': RelationPattern(
            relation_type='improves',
            name='改进',
            description='方法改进了现有工作',
            trigger_words=['improve', 'improved', 'outperform', 'better', 'enhance'],
            source_entity_types=['method'],
            target_entity_types=['method'],
            confidence=0.5
        ),
        'extends': RelationPattern(
            relation_type='extends',
            name='扩展',
            description='方法扩展了现有工作',
            trigger_words=['extend', 'extended', 'build on', 'based on'],
            source_entity_types=['method'],
            target_entity_types=['method'],
            confidence=0.5
        ),
        'evaluated_on': RelationPattern(
            relation_type='evaluated_on',
            name='评估于',
            description='方法在某个数据集上评估',
            trigger_words=['evaluate', 'test', 'benchmark'],
            source_entity_types=['method'],
            target_entity_types=['dataset'],
            confidence=0.5
        ),
        'researches': RelationPattern(
            relation_type='researches',
            name='研究',
            description='作者研究某个主题',
            trigger_words=['study', 'research', 'investigate'],
            source_entity_types=['author'],
            target_entity_types=['research_topic'],
            confidence=0.4
        ),
        'contains': RelationPattern(
            relation_type='contains',
            name='包含',
            description='论文包含某个实体',
            trigger_words=[],
            source_entity_types=['paper'],
            target_entity_types=['method', 'dataset', 'concept'],
            confidence=0.8
        )
    }
    
    template.prompt_templates = {
        'summarize': PromptTemplate(
            template_id='summarize',
            name='文本摘要',
            description='对学术文献进行摘要',
            template="""请对以下学术文献进行简洁的摘要，限制在 {max_length} 字以内。
要求：
1. 准确概括研究目的
2. 说明主要方法
3. 总结关键结果
4. 指出主要贡献

文献内容：
{text}

摘要：""",
            variables=['text', 'max_length'],
            max_tokens=300,
            temperature=0.3,
            top_p=0.9
        ),
        'extract_key_points': PromptTemplate(
            template_id='extract_key_points',
            name='提取关键要点',
            description='从文献中提取关键要点',
            template="""请从以下学术文献中提取 3-5 个关键要点。
要求：
1. 每个要点用一句话概括
2. 涵盖研究问题、方法、结果、贡献等方面
3. 要点清晰，逻辑分明

文献内容：
{text}

关键要点：
1.""",
            variables=['text'],
            max_tokens=500,
            temperature=0.3,
            top_p=0.9
        ),
        'generate_introduction': PromptTemplate(
            template_id='generate_introduction',
            name='生成综述引言',
            description='生成文献综述的引言部分',
            template="""请基于以下文献资料，撰写关于 '{topic}' 的研究背景与意义介绍。

要求：
1. 阐述该研究领域的重要性和研究意义
2. 说明当前研究面临的主要挑战
3. 概述现有研究的主要方向和发展趋势
4. 语言正式、专业，符合学术规范
5. 字数控制在 300-500 字

参考文献资料：
{context}

请撰写引言：""",
            variables=['topic', 'context'],
            max_tokens=800,
            temperature=0.7,
            top_p=0.9
        ),
        'generate_method_review': PromptTemplate(
            template_id='generate_method_review',
            name='生成方法综述',
            description='生成技术方法综述部分',
            template="""请基于以下文献资料，撰写关于 '{topic}' 的核心技术方法综述。

要求：
1. 系统梳理该领域的主要技术方法
2. 按时间线或技术流派分类阐述
3. 分析各方法的优缺点和适用场景
4. 指出技术发展的关键里程碑
5. 语言专业、逻辑清晰

参考文献资料：
{context}

请撰写技术方法综述：""",
            variables=['topic', 'context'],
            max_tokens=1500,
            temperature=0.7,
            top_p=0.9
        ),
        'generate_comparison': PromptTemplate(
            template_id='generate_comparison',
            name='生成对比分析',
            description='生成研究对比分析部分',
            template="""请基于以下文献资料，对各项研究进行对比分析。

要求：
1. 从方法学角度对比各研究的差异
2. 分析各方法在不同指标上的表现
3. 指出各研究的创新点和局限性
4. 可以使用表格或结构化方式呈现
5. 提供深入的分析和见解

参考文献资料：
{context}

请撰写对比分析：""",
            variables=['context'],
            max_tokens=1000,
            temperature=0.6,
            top_p=0.9
        ),
        'generate_conclusion': PromptTemplate(
            template_id='generate_conclusion',
            name='生成总结展望',
            description='生成综述的总结与展望部分',
            template="""请基于以下文献资料，撰写关于 '{topic}' 的总结与展望。

要求：
1. 总结该领域的主要研究成果和贡献
2. 分析当前研究存在的局限性和挑战
3. 展望未来的研究方向和发展机会
4. 提出有价值的见解和建议
5. 语言专业、具有前瞻性

参考文献资料：
{context}

请撰写总结与展望：""",
            variables=['topic', 'context'],
            max_tokens=800,
            temperature=0.7,
            top_p=0.9
        ),
        'extract_entities': PromptTemplate(
            template_id='extract_entities',
            name='实体抽取',
            description='从文本中抽取实体',
            template="""请从以下学术文献文本中抽取以下类型的实体：

实体类型：
- 研究主题 (research_topic): 研究领域和主题
- 方法/技术 (method): 研究中使用的方法和技术
- 数据集 (dataset): 研究中使用的数据集
- 作者 (author): 论文作者
- 机构 (institution): 研究机构
- 关键概念 (concept): 文中提到的关键概念

要求：
1. 以 JSON 格式输出
2. 每个实体包含 text（文本）、type（类型）、confidence（置信度 0-1）
3. 只抽取文本中明确提到的实体

文本内容：
{text}

请以 JSON 格式输出抽取结果：
""",
            variables=['text'],
            max_tokens=1000,
            temperature=0.3,
            top_p=0.9
        ),
        'extract_relations': PromptTemplate(
            template_id='extract_relations',
            name='关系抽取',
            description='从文本中抽取实体关系',
            template="""请从以下学术文献文本中抽取实体之间的关系。

关系类型：
- uses_method: 研究使用了某种方法
- proposes: 研究提出了某种方法或概念
- improves: 方法改进了现有工作
- extends: 方法扩展了现有工作
- evaluated_on: 方法在某个数据集上评估
- researches: 作者研究某个主题
- contains: 论文包含某个实体

已知实体：
{entities}

文本内容：
{text}

要求：
1. 以 JSON 格式输出
2. 每个关系包含 source（源实体文本）、target（目标实体文本）、relation（关系类型）、confidence（置信度 0-1）
3. 只抽取文本中明确表达的关系

请以 JSON 格式输出抽取结果：
""",
            variables=['text', 'entities'],
            max_tokens=1000,
            temperature=0.3,
            top_p=0.9
        )
    }
    
    return template


def create_cs_domain_template() -> DomainTemplate:
    """创建计算机科学领域模板"""
    template = create_default_domain_template()
    
    template.domain_id = "computer_science"
    template.domain_name = "计算机科学"
    template.domain_type = "computer_science"
    template.description = "计算机科学领域专用模板"
    
    method_pattern = template.entity_patterns.get('method')
    if method_pattern:
        method_pattern.keywords.extend([
            'transformer', 'attention mechanism', 'self-attention',
            'convolutional', 'CNN', 'RCNN', 'YOLO', 'ResNet', 'VGG',
            'recurrent', 'LSTM', 'GRU', 'bidirectional',
            'generative adversarial', 'GAN', 'diffusion model', 'stable diffusion',
            'variational autoencoder', 'VAE', 'autoencoder',
            'graph neural network', 'GNN', 'GCN', 'GAT',
            'reinforcement learning', 'DQN', 'policy gradient', 'PPO', 'A2C',
            'transfer learning', 'domain adaptation', 'few-shot', 'zero-shot',
            'pre-training', 'fine-tuning', 'BERT', 'GPT', 'RoBERTa', 'ALBERT',
            'knowledge distillation', 'pruning', 'quantization',
            'federated learning', 'continual learning', 'lifelong learning',
            'contrastive learning', 'self-supervised learning', 'unsupervised',
            'multi-modal', 'vision-language', 'visual grounding'
        ])
    
    dataset_pattern = template.entity_patterns.get('dataset')
    if dataset_pattern:
        dataset_pattern.keywords.extend([
            'ImageNet', 'COCO', 'VOC', 'CIFAR', 'MNIST', 'Fashion-MNIST',
            'SQuAD', 'GLUE', 'SuperGLUE', 'MMLU', 'HellaSwag',
            'WikiText', 'BookCorpus', 'Common Crawl', 'CC-100',
            'PubMed Central', 'PMC', 'ArXiv',
            'Kinetics', 'UCF101', 'ActivityNet',
            'Conceptual Captions', 'LAION', 'LAION-5B'
        ])
    
    return template


def create_medicine_domain_template() -> DomainTemplate:
    """创建医学领域模板"""
    template = create_default_domain_template()
    
    template.domain_id = "medicine"
    template.domain_name = "医学"
    template.domain_type = "medicine"
    template.description = "医学领域专用模板"
    
    method_pattern = template.entity_patterns.get('method')
    if method_pattern:
        method_pattern.keywords.extend([
            'clinical trial', 'randomized controlled trial', 'RCT',
            'meta-analysis', 'systematic review',
            'cohort study', 'case-control study', 'retrospective', 'prospective',
            'in vitro', 'in vivo', 'in silico',
            'machine learning in healthcare', 'medical imaging',
            'diagnosis model', 'prognosis model',
            'drug discovery', 'drug repurposing',
            'electronic health record', 'EHR', 'EMR',
            'genome sequencing', 'GWAS', 'CRISPR',
            'PCR', 'ELISA', 'Western blot', 'flow cytometry',
            'MRI', 'CT scan', 'X-ray', 'ultrasound', 'PET scan'
        ])
    
    dataset_pattern = template.entity_patterns.get('dataset')
    if dataset_pattern:
        dataset_pattern.keywords.extend([
            'MIMIC', 'MIMIC-III', 'MIMIC-IV',
            'eICU', 'Synthea',
            'ChestX-ray', 'ChestX-ray8', 'ChestX-ray14',
            'ISIC', 'TCGA', 'GEO',
            'OMIM', 'UMLS', 'SNOMED-CT',
            'DrugBank', 'PubChem', 'ChEMBL',
            'ClinVar', 'dbSNP', '1000 Genomes'
        ])
    
    return template


class DomainTemplateManager:
    """领域模板管理器"""
    
    _instance: Optional['DomainTemplateManager'] = None
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        self._templates: Dict[str, DomainTemplate] = {}
        self._default_template = create_default_domain_template()
        self._predefined_templates: Dict[str, callable] = {
            'default': create_default_domain_template,
            'computer_science': create_cs_domain_template,
            'medicine': create_medicine_domain_template,
            'cs': create_cs_domain_template,
            'med': create_medicine_domain_template
        }
    
    def get_template(self, template_id: str) -> DomainTemplate:
        """获取领域模板"""
        if template_id in self._templates:
            return self._templates[template_id]
        
        if template_id in self._predefined_templates:
            template = self._predefined_templates[template_id]()
            self._templates[template_id] = template
            return template
        
        logger.warning(f"未找到领域模板 '{template_id}'，使用默认模板")
        return self._default_template
    
    def register_template(self, template: DomainTemplate):
        """注册自定义领域模板"""
        self._templates[template.domain_id] = template
        logger.info(f"已注册领域模板: {template.domain_id}")
    
    def load_template_from_file(self, filepath: str) -> DomainTemplate:
        """从文件加载领域模板"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            template = DomainTemplate.from_dict(data)
            self._templates[template.domain_id] = template
            logger.info(f"已从文件加载领域模板: {template.domain_id}")
            return template
            
        except Exception as e:
            logger.error(f"加载领域模板失败: {e}")
            raise ConfigurationError(f"无法加载领域模板文件: {filepath}", {'error': str(e)})
    
    def save_template_to_file(self, template: DomainTemplate, filepath: str):
        """保存领域模板到文件"""
        try:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(template.to_dict(), f, ensure_ascii=False, indent=2)
            
            logger.info(f"领域模板已保存到: {filepath}")
            
        except Exception as e:
            logger.error(f"保存领域模板失败: {e}")
            raise ConfigurationError(f"无法保存领域模板到文件: {filepath}", {'error': str(e)})
    
    def list_available_templates(self) -> List[str]:
        """列出所有可用的领域模板"""
        return list(self._predefined_templates.keys()) + list(self._templates.keys())


def get_template_manager() -> DomainTemplateManager:
    """获取领域模板管理器单例"""
    return DomainTemplateManager()


@dataclass
class CrawlerConfig:
    """爬虫配置"""
    delay: float = 1.0
    max_retries: int = 3
    max_results: int = 20
    sources: List[str] = field(default_factory=lambda: ['arxiv', 'pubmed'])
    pubmed_api_key: Optional[str] = None
    timeout: int = 30
    verify_ssl: bool = True
    custom_headers: Dict[str, str] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class KnowledgeGraphConfig:
    """知识图谱配置"""
    entity_types: List[str] = field(default_factory=lambda: [
        'research_topic', 'method', 'dataset', 'author', 'institution', 'concept'
    ])
    use_llm_for_extraction: bool = True
    llm_extraction_threshold: float = 0.5
    enable_rule_based: bool = True
    min_entity_confidence: float = 0.3
    min_relation_confidence: float = 0.3
    deduplicate_entities: bool = True
    deduplicate_relations: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RAGConfig:
    """RAG 配置"""
    chunk_size: int = 500
    chunk_overlap: int = 100
    chunk_strategy: str = 'sentence'
    
    embedding_model: str = 'all-MiniLM-L6-v2'
    embedding_device: str = 'cpu'
    embedding_batch_size: int = 32
    
    vector_store_type: str = 'faiss'
    faiss_index_type: str = 'FlatL2'
    normalize_embeddings: bool = True
    
    top_k: int = 5
    rerank_top_k: int = 3
    max_context_length: int = 4000
    
    use_hybrid_search: bool = True
    semantic_weight: float = 0.7
    keyword_weight: float = 0.3
    
    enable_reranking: bool = False
    rerank_model: str = ''
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LLMConfig:
    """LLM 配置"""
    model_type: str = 'simple'
    model_name: str = 'distilgpt2'
    model_path: Optional[str] = None
    
    device: str = 'cpu'
    device_map: Optional[str] = None
    
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    bnb_4bit_compute_dtype: str = 'float16'
    bnb_4bit_quant_type: str = 'nf4'
    bnb_4bit_use_double_quant: bool = True
    
    use_peft: bool = False
    peft_model_path: Optional[str] = None
    peft_adapter_name: str = 'default'
    
    max_new_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.1
    do_sample: bool = True
    num_beams: int = 1
    early_stopping: bool = False
    
    trust_remote_code: bool = False
    use_auth_token: Optional[str] = None
    low_cpu_mem_usage: bool = True
    
    default_system_prompt: str = """你是一个专业的学术研究助手，擅长分析学术文献、提取关键信息、撰写综述报告。
请基于提供的文献资料，以专业、客观、准确的方式回答问题或完成任务。
输出格式要清晰、结构化，符合学术规范。"""
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AnalyzerConfig:
    """分析器配置"""
    hot_topics_count: int = 10
    timeline_min_year: int = 2000
    max_authors_for_collaboration: int = 50
    wordcloud_max_words: int = 100
    method_evolution_min_mentions: int = 2
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OutputConfig:
    """输出配置"""
    output_dir: str = 'output'
    report_format: str = 'markdown'
    include_visualization: bool = True
    include_references: bool = True
    max_references: int = 50
    include_appendix: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LoggingConfig:
    """日志配置"""
    log_level: str = 'INFO'
    log_to_console: bool = True
    log_to_file: bool = True
    log_file: Optional[str] = None
    log_format: str = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    use_color: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SystemConfig:
    """系统整体配置"""
    domain_template_id: str = 'default'
    
    crawler: CrawlerConfig = field(default_factory=CrawlerConfig)
    knowledge_graph: KnowledgeGraphConfig = field(default_factory=KnowledgeGraphConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    analyzer: AnalyzerConfig = field(default_factory=AnalyzerConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    
    custom_settings: Dict[str, Any] = field(default_factory=dict)
    
    _domain_template: Optional[DomainTemplate] = None
    
    def get_domain_template(self) -> DomainTemplate:
        """获取领域模板"""
        if self._domain_template is None:
            manager = get_template_manager()
            self._domain_template = manager.get_template(self.domain_template_id)
        return self._domain_template
    
    def set_domain_template(self, template: DomainTemplate):
        """设置领域模板"""
        self._domain_template = template
        self.domain_template_id = template.domain_id
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'domain_template_id': self.domain_template_id,
            'crawler': asdict(self.crawler),
            'knowledge_graph': asdict(self.knowledge_graph),
            'rag': asdict(self.rag),
            'llm': asdict(self.llm),
            'analyzer': asdict(self.analyzer),
            'output': asdict(self.output),
            'logging': asdict(self.logging),
            'custom_settings': self.custom_settings
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SystemConfig':
        """从字典创建配置"""
        config = cls(
            domain_template_id=data.get('domain_template_id', 'default'),
            custom_settings=data.get('custom_settings', {})
        )
        
        if 'crawler' in data:
            config.crawler = cls._dict_to_dataclass(CrawlerConfig, data['crawler'])
        if 'knowledge_graph' in data:
            config.knowledge_graph = cls._dict_to_dataclass(KnowledgeGraphConfig, data['knowledge_graph'])
        if 'rag' in data:
            config.rag = cls._dict_to_dataclass(RAGConfig, data['rag'])
        if 'llm' in data:
            config.llm = cls._dict_to_dataclass(LLMConfig, data['llm'])
        if 'analyzer' in data:
            config.analyzer = cls._dict_to_dataclass(AnalyzerConfig, data['analyzer'])
        if 'output' in data:
            config.output = cls._dict_to_dataclass(OutputConfig, data['output'])
        if 'logging' in data:
            config.logging = cls._dict_to_dataclass(LoggingConfig, data['logging'])
        
        return config
    
    @staticmethod
    def _dict_to_dataclass(datacls, data: Dict[str, Any]):
        """将字典转换为 dataclass 实例"""
        field_names = {f.name for f in fields(datacls)}
        filtered_data = {k: v for k, v in data.items() if k in field_names}
        return datacls(**filtered_data)
    
    def merge(self, other: 'SystemConfig') -> 'SystemConfig':
        """合并另一个配置（覆盖当前配置）"""
        for field_name in ['crawler', 'knowledge_graph', 'rag', 'llm', 'analyzer', 'output', 'logging']:
            current = getattr(self, field_name)
            other_val = getattr(other, field_name)
            
            for f in fields(other_val):
                if hasattr(other_val, f.name):
                    setattr(current, f.name, getattr(other_val, f.name))
        
        self.domain_template_id = other.domain_template_id
        self.custom_settings.update(other.custom_settings)
        
        self._domain_template = None
        
        return self
    
    def validate(self) -> Tuple[bool, List[str]]:
        """验证配置"""
        errors = []
        
        if self.rag.chunk_size <= 0:
            errors.append("chunk_size 必须大于 0")
        if self.rag.chunk_overlap >= self.rag.chunk_size:
            errors.append("chunk_overlap 必须小于 chunk_size")
        
        if self.llm.temperature < 0 or self.llm.temperature > 2:
            errors.append("temperature 必须在 0-2 之间")
        
        if self.llm.load_in_8bit and self.llm.load_in_4bit:
            errors.append("不能同时启用 8位 和 4位 量化")
        
        if self.rag.top_k <= 0:
            errors.append("top_k 必须大于 0")
        
        return len(errors) == 0, errors


_default_config: Optional[SystemConfig] = None


def get_default_config() -> SystemConfig:
    """获取默认配置"""
    global _default_config
    if _default_config is None:
        _default_config = SystemConfig()
    return _default_config


def load_config(config_path: str = None, 
                domain_template_path: str = None,
                validate: bool = True) -> SystemConfig:
    """
    从文件加载配置
    
    Args:
        config_path: 主配置文件路径
        domain_template_path: 领域模板文件路径（可选）
        validate: 是否验证配置
    
    Returns:
        配置对象
    """
    if config_path is None:
        config_path = os.environ.get('LITERATURE_REVIEW_CONFIG', 'config.json')
    
    config = get_default_config()
    
    if os.path.exists(config_path):
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            loaded_config = SystemConfig.from_dict(data)
            config.merge(loaded_config)
            
            logger.info(f"已从 {config_path} 加载配置")
            
        except Exception as e:
            logger.warning(f"加载配置文件失败: {e}，使用默认配置")
    else:
        logger.info(f"配置文件 {config_path} 不存在，使用默认配置")
    
    if domain_template_path and os.path.exists(domain_template_path):
        try:
            manager = get_template_manager()
            template = manager.load_template_from_file(domain_template_path)
            config.set_domain_template(template)
            logger.info(f"已从 {domain_template_path} 加载领域模板")
        except Exception as e:
            logger.warning(f"加载领域模板失败: {e}")
    
    if validate:
        valid, errors = config.validate()
        if not valid:
            for error in errors:
                logger.warning(f"配置验证警告: {error}")
    
    return config


def save_config(config: SystemConfig, config_path: str = 'config.json',
                include_domain_template: bool = False):
    """
    保存配置到文件
    
    Args:
        config: 配置对象
        config_path: 输出文件路径
        include_domain_template: 是否同时保存领域模板
    """
    try:
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config.to_dict(), f, ensure_ascii=False, indent=2)
        
        logger.info(f"配置已保存到: {config_path}")
        
        if include_domain_template and config._domain_template:
            template_path = os.path.join(
                os.path.dirname(config_path),
                f"domain_template_{config.domain_template_id}.json"
            )
            manager = get_template_manager()
            manager.save_template_to_file(config._domain_template, template_path)
            
    except Exception as e:
        logger.error(f"保存配置失败: {e}")
        raise ConfigurationError(f"无法保存配置到文件: {config_path}", {'error': str(e)})


def initialize_logging(config: LoggingConfig = None):
    """初始化日志系统"""
    if config is None:
        config = LoggingConfig()
    
    log_file = config.log_file
    if log_file is None and config.log_to_file:
        log_file = os.path.join('logs', f'app_{datetime.now().strftime("%Y%m%d")}.log')
    
    from src.utils.logger import setup_logger
    
    logger = setup_logger(
        name='literature_review',
        log_level=config.log_level,
        log_file=log_file if config.log_to_file else None,
        include_console=config.log_to_console,
        include_color=config.use_color
    )
    
    return logger
