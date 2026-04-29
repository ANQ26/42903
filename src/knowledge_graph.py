import re
import json
import os
from abc import ABC, abstractmethod
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum

import networkx as nx

from src.utils import (
    get_logger,
    KnowledgeGraphError,
    DataProcessingError,
    safe_execute,
    log_exception,
    ErrorHandler
)
from src.config import (
    KnowledgeGraphConfig,
    DomainTemplate,
    EntityPattern,
    RelationPattern,
    get_template_manager
)
from src.llm import LLMService, GenerationResult

logger = get_logger()


class ExtractionMethod(Enum):
    """抽取方法枚举"""
    RULE_BASED = "rule_based"
    LLM_BASED = "llm_based"
    HYBRID = "hybrid"


@dataclass
class ExtractedEntity:
    """抽取的实体"""
    text: str
    entity_type: str
    start: int = -1
    end: int = -1
    confidence: float = 0.5
    source: str = "unknown"
    metadata: Dict = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            'text': self.text,
            'entity_type': self.entity_type,
            'start': self.start,
            'end': self.end,
            'confidence': self.confidence,
            'source': self.source,
            'metadata': self.metadata
        }


@dataclass
class ExtractedRelation:
    """抽取的关系"""
    source_text: str
    target_text: str
    relation_type: str
    source_type: str = "unknown"
    target_type: str = "unknown"
    confidence: float = 0.5
    source: str = "unknown"
    metadata: Dict = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            'source_text': self.source_text,
            'target_text': self.target_text,
            'relation_type': self.relation_type,
            'source_type': self.source_type,
            'target_type': self.target_type,
            'confidence': self.confidence,
            'source': self.source,
            'metadata': self.metadata
        }


class BaseEntityExtractor(ABC):
    """实体抽取器基类"""
    
    def __init__(self, config: KnowledgeGraphConfig = None, 
                 domain_template: DomainTemplate = None):
        self.config = config or KnowledgeGraphConfig()
        self.domain_template = domain_template
        
        if self.domain_template is None:
            manager = get_template_manager()
            self.domain_template = manager.get_template('default')
    
    @abstractmethod
    def extract(self, text: str, paper_info: Dict = None) -> List[ExtractedEntity]:
        """从文本中抽取实体"""
        pass
    
    @abstractmethod
    def extract_from_metadata(self, paper_info: Dict) -> List[ExtractedEntity]:
        """从元数据中抽取实体"""
        pass


class RuleBasedEntityExtractor(BaseEntityExtractor):
    """基于规则的实体抽取器"""
    
    def extract(self, text: str, paper_info: Dict = None) -> List[ExtractedEntity]:
        """从文本中抽取实体"""
        entities = []
        
        for entity_type in self.config.entity_types:
            pattern = self.domain_template.get_entity_pattern(entity_type)
            if pattern is None or not pattern.extract_from_text:
                continue
            
            entities.extend(self._extract_by_keywords(text, pattern, entity_type))
            entities.extend(self._extract_by_regex(text, pattern, entity_type))
        
        if 'concept' in self.config.entity_types:
            entities.extend(self._extract_quoted_concepts(text))
        
        return self._deduplicate(entities)
    
    def extract_from_metadata(self, paper_info: Dict) -> List[ExtractedEntity]:
        """从元数据中抽取实体"""
        entities = []
        
        if paper_info is None:
            return entities
        
        for entity_type in self.config.entity_types:
            pattern = self.domain_template.get_entity_pattern(entity_type)
            if pattern is None or not pattern.extract_from_metadata:
                continue
            
            if entity_type == 'research_topic':
                entities.extend(self._extract_topics_from_metadata(paper_info))
            elif entity_type == 'author':
                entities.extend(self._extract_authors_from_metadata(paper_info))
        
        return entities
    
    def _extract_by_keywords(self, text: str, pattern: EntityPattern, 
                             entity_type: str) -> List[ExtractedEntity]:
        """通过关键词匹配抽取实体"""
        entities = []
        text_lower = text.lower()
        
        for keyword in pattern.keywords:
            keyword_lower = keyword.lower()
            
            start = 0
            while True:
                idx = text_lower.find(keyword_lower, start)
                if idx == -1:
                    break
                
                entities.append(ExtractedEntity(
                    text=text[idx:idx+len(keyword)],
                    entity_type=entity_type,
                    start=idx,
                    end=idx + len(keyword),
                    confidence=pattern.confidence,
                    source='rule_keyword',
                    metadata={'matched_keyword': keyword}
                ))
                
                start = idx + 1
        
        return entities
    
    def _extract_by_regex(self, text: str, pattern: EntityPattern,
                          entity_type: str) -> List[ExtractedEntity]:
        """通过正则表达式抽取实体"""
        entities = []
        
        for regex_pattern in pattern.regex_patterns:
            try:
                matches = re.finditer(regex_pattern, text, re.IGNORECASE)
                for match in matches:
                    matched_text = match.group(0)
                    if len(matched_text.strip()) < 2:
                        continue
                    
                    entities.append(ExtractedEntity(
                        text=matched_text.strip(),
                        entity_type=entity_type,
                        start=match.start(),
                        end=match.end(),
                        confidence=pattern.confidence,
                        source='rule_regex',
                        metadata={'pattern': regex_pattern}
                    ))
            except re.error as e:
                logger.warning(f"正则表达式错误: {regex_pattern}, 错误: {e}")
        
        return entities
    
    def _extract_quoted_concepts(self, text: str) -> List[ExtractedEntity]:
        """抽取引号中的概念"""
        entities = []
        
        patterns = [
            r'"([^"]{3,100})"',
            r"'([^']{3,100})'",
            r'`([^`]{3,100})`',
        ]
        
        for pattern in patterns:
            matches = re.finditer(pattern, text)
            for match in matches:
                concept = match.group(1).strip()
                if len(concept.split()) <= 10 and len(concept) > 2:
                    entities.append(ExtractedEntity(
                        text=concept,
                        entity_type='concept',
                        start=match.start(1),
                        end=match.end(1),
                        confidence=0.5,
                        source='rule_quoted'
                    ))
        
        return entities
    
    def _extract_topics_from_metadata(self, paper_info: Dict) -> List[ExtractedEntity]:
        """从元数据中抽取研究主题"""
        entities = []
        
        categories = paper_info.get('categories', [])
        for cat in categories:
            if isinstance(cat, str) and cat.strip():
                entities.append(ExtractedEntity(
                    text=cat.strip(),
                    entity_type='research_topic',
                    confidence=0.9,
                    source='metadata_categories'
                ))
        
        title = paper_info.get('title', '')
        if title.strip():
            entities.append(ExtractedEntity(
                text=title.strip(),
                entity_type='research_topic',
                confidence=0.85,
                source='metadata_title'
            ))
        
        return entities
    
    def _extract_authors_from_metadata(self, paper_info: Dict) -> List[ExtractedEntity]:
        """从元数据中抽取作者"""
        entities = []
        
        authors = paper_info.get('authors', [])
        for author in authors:
            if isinstance(author, str) and author.strip():
                entities.append(ExtractedEntity(
                    text=author.strip(),
                    entity_type='author',
                    confidence=1.0,
                    source='metadata_authors'
                ))
        
        return entities
    
    def _deduplicate(self, entities: List[ExtractedEntity]) -> List[ExtractedEntity]:
        """实体去重"""
        seen = {}
        unique_entities = []
        
        for entity in entities:
            key = (entity.text.lower(), entity.entity_type)
            
            if key not in seen or entity.confidence > seen[key].confidence:
                seen[key] = entity
        
        return list(seen.values())


class LLMEntityExtractor(BaseEntityExtractor):
    """基于 LLM 的实体抽取器"""
    
    def __init__(self, config: KnowledgeGraphConfig = None,
                 domain_template: DomainTemplate = None,
                 llm_service: LLMService = None):
        super().__init__(config, domain_template)
        self.llm_service = llm_service or LLMService()
    
    @log_exception(logger=logger)
    def extract(self, text: str, paper_info: Dict = None) -> List[ExtractedEntity]:
        """从文本中抽取实体"""
        entities = []
        
        try:
            entities_json = self.llm_service.extract_entities(text)
            
            for entity_data in entities_json:
                try:
                    entity = ExtractedEntity(
                        text=entity_data.get('text', ''),
                        entity_type=entity_data.get('type', entity_data.get('entity_type', 'unknown')),
                        confidence=entity_data.get('confidence', 0.5),
                        source='llm_extraction',
                        metadata=entity_data
                    )
                    
                    if entity.text.strip() and entity.confidence >= self.config.llm_extraction_threshold:
                        entities.append(entity)
                        
                except Exception as e:
                    logger.warning(f"解析实体数据失败: {e}, 数据: {entity_data}")
                    
        except Exception as e:
            logger.error(f"LLM 实体抽取失败: {e}")
        
        return entities
    
    def extract_from_metadata(self, paper_info: Dict) -> List[ExtractedEntity]:
        """从元数据中抽取实体（LLM 模式下仍使用规则抽取）"""
        rule_extractor = RuleBasedEntityExtractor(self.config, self.domain_template)
        return rule_extractor.extract_from_metadata(paper_info)


class HybridEntityExtractor(BaseEntityExtractor):
    """混合实体抽取器"""
    
    def __init__(self, config: KnowledgeGraphConfig = None,
                 domain_template: DomainTemplate = None,
                 llm_service: LLMService = None):
        super().__init__(config, domain_template)
        self.rule_extractor = RuleBasedEntityExtractor(config, domain_template)
        self.llm_extractor = LLMEntityExtractor(config, domain_template, llm_service)
    
    def extract(self, text: str, paper_info: Dict = None) -> List[ExtractedEntity]:
        """混合抽取"""
        rule_entities = self.rule_extractor.extract(text, paper_info)
        
        try:
            llm_entities = self.llm_extractor.extract(text, paper_info)
        except Exception as e:
            logger.warning(f"LLM 抽取失败，仅使用规则抽取: {e}")
            llm_entities = []
        
        all_entities = rule_entities + llm_entities
        
        return self._merge_entities(all_entities)
    
    def extract_from_metadata(self, paper_info: Dict) -> List[ExtractedEntity]:
        """从元数据中抽取"""
        return self.rule_extractor.extract_from_metadata(paper_info)
    
    def _merge_entities(self, entities: List[ExtractedEntity]) -> List[ExtractedEntity]:
        """合并实体，保留置信度高的"""
        seen = {}
        
        for entity in entities:
            key = (entity.text.lower(), entity.entity_type)
            
            if key not in seen or entity.confidence > seen[key].confidence:
                if 'llm' in entity.source:
                    entity.confidence = min(entity.confidence + 0.1, 1.0)
                seen[key] = entity
        
        return list(seen.values())


class BaseRelationExtractor(ABC):
    """关系抽取器基类"""
    
    def __init__(self, config: KnowledgeGraphConfig = None,
                 domain_template: DomainTemplate = None):
        self.config = config or KnowledgeGraphConfig()
        self.domain_template = domain_template
        
        if self.domain_template is None:
            manager = get_template_manager()
            self.domain_template = manager.get_template('default')
    
    @abstractmethod
    def extract(self, text: str, entities: List[ExtractedEntity]) -> List[ExtractedRelation]:
        """从文本和实体中抽取关系"""
        pass


class RuleBasedRelationExtractor(BaseRelationExtractor):
    """基于规则的关系抽取器"""
    
    def extract(self, text: str, entities: List[ExtractedEntity]) -> List[ExtractedRelation]:
        """抽取关系"""
        relations = []
        
        relations.extend(self._extract_explicit_relations(text))
        relations.extend(self._extract_entity_context_relations(text, entities))
        relations.extend(self._extract_implicit_relations(entities))
        
        return self._deduplicate(relations)
    
    def _extract_explicit_relations(self, text: str) -> List[ExtractedRelation]:
        """抽取显式关系"""
        relations = []
        
        text_lower = text.lower()
        
        relation_patterns = [
            {
                'pattern': r'(\w+(?:\s+\w+){0,2})\s+(use|uses|using|used|employ|employs|employing|employed|utilize|utilizes|utilizing|utilized|apply|applies|applying|applied)\s+(?:a\s+|an\s+|the\s+)?(\w+(?:\s+\w+){0,2})',
                'relation': 'uses_method',
                'source_group': 1,
                'target_group': 3
            },
            {
                'pattern': r'(\w+(?:\s+\w+){0,2})\s+(propose|proposes|proposing|proposed|introduce|introduces|introducing|introduced|present|presents|presenting|presented)\s+(?:a\s+|an\s+|the\s+)?(\w+(?:\s+\w+){0,2})',
                'relation': 'proposes',
                'source_group': 1,
                'target_group': 3
            },
            {
                'pattern': r'(\w+(?:\s+\w+){0,2})\s+(improve|improves|improving|improved|outperform|outperforms|outperforming|outperformed|enhance|enhances|enhancing|enhanced)\s+(?:on\s+|over\s+|upon\s+)?(?:a\s+|an\s+|the\s+)?(\w+(?:\s+\w+){0,2})',
                'relation': 'improves',
                'source_group': 1,
                'target_group': 3
            },
            {
                'pattern': r'(\w+(?:\s+\w+){0,2})\s+(based\s+on|builds?\s+on|extends?\s+|extends?)\s+(?:a\s+|an\s+|the\s+)?(\w+(?:\s+\w+){0,2})',
                'relation': 'extends',
                'source_group': 1,
                'target_group': 3
            },
            {
                'pattern': r'(\w+(?:\s+\w+){0,2})\s+(evaluate|evaluates|evaluating|evaluated|test|tests|testing|tested|benchmark|benchmarks|benchmarking|benchmarked)\s+(?:on\s+|using\s+)?(?:a\s+|an\s+|the\s+)?(\w+(?:\s+\w+){0,2})',
                'relation': 'evaluated_on',
                'source_group': 1,
                'target_group': 3
            }
        ]
        
        for pattern_info in relation_patterns:
            try:
                matches = re.finditer(pattern_info['pattern'], text_lower, re.IGNORECASE)
                for match in matches:
                    try:
                        source = match.group(pattern_info['source_group']).strip()
                        target = match.group(pattern_info['target_group']).strip()
                        
                        if source and target and source.lower() != target.lower():
                            if len(source.split()) <= 3 and len(target.split()) <= 3:
                                relations.append(ExtractedRelation(
                                    source_text=source,
                                    target_text=target,
                                    relation_type=pattern_info['relation'],
                                    confidence=0.6,
                                    source='rule_pattern'
                                ))
                    except (IndexError, AttributeError):
                        continue
            except re.error as e:
                logger.warning(f"正则表达式错误: {e}")
        
        return relations
    
    def _extract_entity_context_relations(self, text: str, 
                                          entities: List[ExtractedEntity]) -> List[ExtractedRelation]:
        """基于实体上下文抽取关系"""
        relations = []
        
        entities_with_pos = [e for e in entities if e.start >= 0]
        entities_with_pos.sort(key=lambda x: x.start)
        
        for i, entity1 in enumerate(entities_with_pos):
            for entity2 in entities_with_pos[i+1:]:
                distance = entity2.start - entity1.end
                
                if distance <= 150:
                    context = text[entity1.end:entity2.start].lower()
                    
                    if any(kw in context for kw in ['use', 'using', 'used', 'employ', 'utilize', 'apply']):
                        relations.append(ExtractedRelation(
                            source_text=entity1.text,
                            target_text=entity2.text,
                            relation_type='uses_method',
                            source_type=entity1.entity_type,
                            target_type=entity2.entity_type,
                            confidence=0.5,
                            source='rule_context'
                        ))
                    
                    if any(kw in context for kw in ['propose', 'proposed', 'introduce', 'present']):
                        relations.append(ExtractedRelation(
                            source_text=entity1.text,
                            target_text=entity2.text,
                            relation_type='proposes',
                            source_type=entity1.entity_type,
                            target_type=entity2.entity_type,
                            confidence=0.5,
                            source='rule_context'
                        ))
                    
                    if any(kw in context for kw in ['improve', 'better', 'outperform', 'enhance']):
                        relations.append(ExtractedRelation(
                            source_text=entity1.text,
                            target_text=entity2.text,
                            relation_type='improves',
                            source_type=entity1.entity_type,
                            target_type=entity2.entity_type,
                            confidence=0.5,
                            source='rule_context'
                        ))
        
        return relations
    
    def _extract_implicit_relations(self, entities: List[ExtractedEntity]) -> List[ExtractedRelation]:
        """抽取隐含关系"""
        relations = []
        
        authors = [e for e in entities if e.entity_type == 'author']
        topics = [e for e in entities if e.entity_type == 'research_topic']
        methods = [e for e in entities if e.entity_type == 'method']
        
        for author in authors:
            for topic in topics:
                relations.append(ExtractedRelation(
                    source_text=author.text,
                    target_text=topic.text,
                    relation_type='researches',
                    source_type='author',
                    target_type='research_topic',
                    confidence=0.4,
                    source='rule_inference'
                ))
        
        for method in methods:
            for topic in topics:
                relations.append(ExtractedRelation(
                    source_text=method.text,
                    target_text=topic.text,
                    relation_type='applied_to',
                    source_type='method',
                    target_type='research_topic',
                    confidence=0.4,
                    source='rule_inference'
                ))
        
        return relations
    
    def _deduplicate(self, relations: List[ExtractedRelation]) -> List[ExtractedRelation]:
        """关系去重"""
        seen = {}
        
        for relation in relations:
            key = (
                relation.source_text.lower(),
                relation.target_text.lower(),
                relation.relation_type
            )
            
            if key not in seen or relation.confidence > seen[key].confidence:
                seen[key] = relation
        
        return list(seen.values())


class LLMRrelationExtractor(BaseRelationExtractor):
    """基于 LLM 的关系抽取器"""
    
    def __init__(self, config: KnowledgeGraphConfig = None,
                 domain_template: DomainTemplate = None,
                 llm_service: LLMService = None):
        super().__init__(config, domain_template)
        self.llm_service = llm_service or LLMService()
    
    @log_exception(logger=logger)
    def extract(self, text: str, entities: List[ExtractedEntity]) -> List[ExtractedRelation]:
        """使用 LLM 抽取关系"""
        relations = []
        
        try:
            entities_for_llm = [e.to_dict() for e in entities]
            
            relations_json = self.llm_service.extract_relations(text, entities_for_llm)
            
            for relation_data in relations_json:
                try:
                    relation = ExtractedRelation(
                        source_text=relation_data.get('source', relation_data.get('source_text', '')),
                        target_text=relation_data.get('target', relation_data.get('target_text', '')),
                        relation_type=relation_data.get('relation', relation_data.get('relation_type', 'unknown')),
                        confidence=relation_data.get('confidence', 0.5),
                        source='llm_extraction',
                        metadata=relation_data
                    )
                    
                    if (relation.source_text.strip() and 
                        relation.target_text.strip() and 
                        relation.confidence >= self.config.llm_extraction_threshold):
                        relations.append(relation)
                        
                except Exception as e:
                    logger.warning(f"解析关系数据失败: {e}, 数据: {relation_data}")
                    
        except Exception as e:
            logger.error(f"LLM 关系抽取失败: {e}")
        
        return relations


class HybridRelationExtractor(BaseRelationExtractor):
    """混合关系抽取器"""
    
    def __init__(self, config: KnowledgeGraphConfig = None,
                 domain_template: DomainTemplate = None,
                 llm_service: LLMService = None):
        super().__init__(config, domain_template)
        self.rule_extractor = RuleBasedRelationExtractor(config, domain_template)
        self.llm_extractor = LLMRrelationExtractor(config, domain_template, llm_service)
    
    def extract(self, text: str, entities: List[ExtractedEntity]) -> List[ExtractedRelation]:
        """混合抽取"""
        rule_relations = self.rule_extractor.extract(text, entities)
        
        try:
            llm_relations = self.llm_extractor.extract(text, entities)
        except Exception as e:
            logger.warning(f"LLM 关系抽取失败，仅使用规则抽取: {e}")
            llm_relations = []
        
        all_relations = rule_relations + llm_relations
        
        return self._merge_relations(all_relations)
    
    def _merge_relations(self, relations: List[ExtractedRelation]) -> List[ExtractedRelation]:
        """合并关系"""
        seen = {}
        
        for relation in relations:
            key = (
                relation.source_text.lower(),
                relation.target_text.lower(),
                relation.relation_type
            )
            
            if key not in seen or relation.confidence > seen[key].confidence:
                if 'llm' in relation.source:
                    relation.confidence = min(relation.confidence + 0.1, 1.0)
                seen[key] = relation
        
        return list(seen.values())


class KnowledgeGraphBuilder:
    """知识图谱构建器"""
    
    def __init__(self, config: KnowledgeGraphConfig = None,
                 domain_template: DomainTemplate = None,
                 llm_service: LLMService = None,
                 extraction_method: ExtractionMethod = ExtractionMethod.HYBRID):
        self.config = config or KnowledgeGraphConfig()
        self.domain_template = domain_template
        self.llm_service = llm_service
        self.extraction_method = extraction_method
        
        if self.domain_template is None:
            manager = get_template_manager()
            self.domain_template = manager.get_template('default')
        
        self.graph = nx.DiGraph()
        self._initialize_extractors()
        
        logger.info(f"知识图谱构建器初始化完成，抽取方法: {extraction_method.value}")
    
    def _initialize_extractors(self):
        """初始化抽取器"""
        if self.extraction_method == ExtractionMethod.RULE_BASED:
            self.entity_extractor = RuleBasedEntityExtractor(
                self.config, self.domain_template
            )
            self.relation_extractor = RuleBasedRelationExtractor(
                self.config, self.domain_template
            )
        elif self.extraction_method == ExtractionMethod.LLM_BASED:
            self.entity_extractor = LLMEntityExtractor(
                self.config, self.domain_template, self.llm_service
            )
            self.relation_extractor = LLMRrelationExtractor(
                self.config, self.domain_template, self.llm_service
            )
        else:
            self.entity_extractor = HybridEntityExtractor(
                self.config, self.domain_template, self.llm_service
            )
            self.relation_extractor = HybridRelationExtractor(
                self.config, self.domain_template, self.llm_service
            )
    
    @log_exception(logger=logger)
    def add_paper(self, paper: Dict) -> bool:
        """
        添加一篇论文到知识图谱
        
        Args:
            paper: 论文数据
        
        Returns:
            是否成功添加
        """
        try:
            paper_id = paper.get('id', f"paper_{len(self.graph.nodes)}")
            paper_title = paper.get('title', 'Untitled')
            
            logger.debug(f"添加论文到知识图谱: {paper_title[:50]}...")
            
            self.graph.add_node(
                paper_id,
                type='paper',
                title=paper_title,
                summary=paper.get('summary', ''),
                authors=paper.get('authors', []),
                published=paper.get('published', ''),
                source=paper.get('source', 'unknown'),
                categories=paper.get('categories', [])
            )
            
            text = f"{paper_title} {paper.get('summary', '')}"
            
            entities = []
            
            metadata_entities = self.entity_extractor.extract_from_metadata(paper)
            entities.extend(metadata_entities)
            logger.debug(f"从元数据抽取到 {len(metadata_entities)} 个实体")
            
            if text.strip():
                text_entities = self.entity_extractor.extract(text, paper)
                entities.extend(text_entities)
                logger.debug(f"从文本抽取到 {len(text_entities)} 个实体")
            
            entities = self._filter_entities(entities)
            
            entity_map = {}
            for entity in entities:
                entity_node_id = self._create_entity_node(entity)
                entity_map[entity.text.lower()] = entity_node_id
                
                self.graph.add_edge(
                    paper_id,
                    entity_node_id,
                    relation='contains',
                    source_type='paper',
                    target_type=entity.entity_type,
                    confidence=entity.confidence
                )
            
            if entities and text.strip():
                relations = self.relation_extractor.extract(text, entities)
                logger.debug(f"抽取到 {len(relations)} 个关系")
                
                relations = self._filter_relations(relations)
                
                for relation in relations:
                    self._create_relation_edge(relation, entity_map)
            
            return True
            
        except Exception as e:
            logger.error(f"添加论文到知识图谱失败: {e}")
            logger.error(traceback.format_exc())
            return False
    
    def _filter_entities(self, entities: List[ExtractedEntity]) -> List[ExtractedEntity]:
        """过滤实体"""
        filtered = []
        seen = set()
        
        for entity in entities:
            key = (entity.text.lower(), entity.entity_type)
            
            if key in seen:
                continue
            
            if not entity.text.strip():
                continue
            
            if len(entity.text.strip()) < 2:
                continue
            
            if entity.confidence < self.config.min_entity_confidence:
                continue
            
            seen.add(key)
            filtered.append(entity)
        
        return filtered
    
    def _filter_relations(self, relations: List[ExtractedRelation]) -> List[ExtractedRelation]:
        """过滤关系"""
        filtered = []
        seen = set()
        
        for relation in relations:
            key = (
                relation.source_text.lower(),
                relation.target_text.lower(),
                relation.relation_type
            )
            
            if key in seen:
                continue
            
            if not relation.source_text.strip() or not relation.target_text.strip():
                continue
            
            if relation.source_text.lower() == relation.target_text.lower():
                continue
            
            if relation.confidence < self.config.min_relation_confidence:
                continue
            
            seen.add(key)
            filtered.append(relation)
        
        return filtered
    
    def _create_entity_node(self, entity: ExtractedEntity) -> str:
        """创建实体节点"""
        node_id = f"{entity.entity_type}_{entity.text.lower().replace(' ', '_').replace('/', '_')}"
        
        if not self.graph.has_node(node_id):
            self.graph.add_node(
                node_id,
                type=entity.entity_type,
                text=entity.text,
                source=entity.source,
                confidence=entity.confidence,
                **entity.metadata
            )
            logger.debug(f"创建实体节点: {node_id}")
        else:
            current_confidence = self.graph.nodes[node_id].get('confidence', 0)
            if entity.confidence > current_confidence:
                self.graph.nodes[node_id]['confidence'] = entity.confidence
        
        return node_id
    
    def _create_relation_edge(self, relation: ExtractedRelation, entity_map: Dict[str, str]):
        """创建关系边"""
        source_id = entity_map.get(relation.source_text.lower())
        target_id = entity_map.get(relation.target_text.lower())
        
        if source_id and target_id and source_id != target_id:
            if not self.graph.has_edge(source_id, target_id):
                self.graph.add_edge(
                    source_id,
                    target_id,
                    relation=relation.relation_type,
                    source_type=relation.source_type,
                    target_type=relation.target_type,
                    confidence=relation.confidence,
                    source=relation.source,
                    **relation.metadata
                )
                logger.debug(f"创建关系边: {source_id} -> {target_id} ({relation.relation_type})")
            else:
                current_confidence = self.graph.edges[source_id, target_id].get('confidence', 0)
                if relation.confidence > current_confidence:
                    self.graph.edges[source_id, target_id]['confidence'] = relation.confidence
    
    def add_multiple_papers(self, papers: List[Dict]) -> int:
        """批量添加论文"""
        success_count = 0
        total_count = len(papers)
        
        logger.info(f"开始批量添加 {total_count} 篇论文到知识图谱")
        
        for i, paper in enumerate(papers, 1):
            title = paper.get('title', 'Untitled')[:50]
            logger.info(f"处理论文 {i}/{total_count}: {title}...")
            
            if self.add_paper(paper):
                success_count += 1
        
        logger.info(f"批量添加完成: 成功 {success_count}/{total_count}")
        return success_count
    
    def get_statistics(self) -> Dict:
        """获取知识图谱统计信息"""
        node_types = defaultdict(int)
        for node, attrs in self.graph.nodes(data=True):
            node_types[attrs.get('type', 'unknown')] += 1
        
        relation_types = defaultdict(int)
        for u, v, attrs in self.graph.edges(data=True):
            relation_types[attrs.get('relation', 'unknown')] += 1
        
        return {
            'total_nodes': self.graph.number_of_nodes(),
            'total_edges': self.graph.number_of_edges(),
            'node_types': dict(node_types),
            'relation_types': dict(relation_types),
            'is_empty': self.graph.number_of_nodes() == 0
        }
    
    def query(self, node_id: str = None, node_type: str = None,
              relation: str = None, depth: int = 1) -> Dict:
        """查询知识图谱"""
        result = {
            'nodes': [],
            'edges': [],
            'success': False
        }
        
        try:
            if node_id and self.graph.has_node(node_id):
                subgraph = nx.ego_graph(self.graph, node_id, radius=depth, undirected=True)
                
                for node in subgraph.nodes(data=True):
                    result['nodes'].append({
                        'id': node[0],
                        'attributes': node[1]
                    })
                
                for edge in subgraph.edges(data=True):
                    result['edges'].append({
                        'source': edge[0],
                        'target': edge[1],
                        'attributes': edge[2]
                    })
                
                result['success'] = True
                
            elif node_type:
                for node, attrs in self.graph.nodes(data=True):
                    if attrs.get('type') == node_type:
                        result['nodes'].append({
                            'id': node,
                            'attributes': attrs
                        })
                        
                        for neighbor in self.graph.neighbors(node):
                            edge_attrs = self.graph.get_edge_data(node, neighbor)
                            if relation is None or edge_attrs.get('relation') == relation:
                                result['edges'].append({
                                    'source': node,
                                    'target': neighbor,
                                    'attributes': edge_attrs
                                })
                
                result['success'] = True
            
        except Exception as e:
            logger.error(f"查询知识图谱失败: {e}")
            result['error'] = str(e)
        
        return result
    
    def visualize(self, output_path: str = 'knowledge_graph.html',
                  node_id: str = None, max_nodes: int = 200):
        """可视化知识图谱"""
        try:
            from pyvis.network import Network
            
            if node_id and self.graph.has_node(node_id):
                subgraph = nx.ego_graph(self.graph, node_id, radius=2, undirected=True)
            else:
                if len(self.graph.nodes()) > max_nodes:
                    logger.warning(f"节点数超过 {max_nodes}，将显示随机子图")
                    import random
                    nodes = random.sample(list(self.graph.nodes()), min(max_nodes, len(self.graph.nodes())))
                    subgraph = self.graph.subgraph(nodes)
                else:
                    subgraph = self.graph
            
            net = Network(
                directed=True,
                height='800px',
                width='100%',
                bgcolor='#ffffff',
                font_color='#000000',
                select_menu=True,
                filter_menu=True
            )
            
            net.barnes_hut()
            
            type_colors = {
                'paper': '#3498db',
                'author': '#e74c3c',
                'research_topic': '#2ecc71',
                'method': '#f39c12',
                'dataset': '#9b59b6',
                'institution': '#1abc9c',
                'concept': '#e67e22',
                'unknown': '#95a5a6'
            }
            
            for node, attrs in subgraph.nodes(data=True):
                node_type = attrs.get('type', 'unknown')
                color = type_colors.get(node_type, type_colors['unknown'])
                
                label = attrs.get('title', attrs.get('text', node))
                if len(label) > 30:
                    label = label[:27] + '...'
                
                net.add_node(
                    node,
                    label=label,
                    title=f"{node}\nType: {node_type}",
                    color=color,
                    group=node_type
                )
            
            for source, target, attrs in subgraph.edges(data=True):
                relation = attrs.get('relation', 'unknown')
                net.add_edge(
                    source,
                    target,
                    title=relation,
                    label=relation[:10] if len(relation) > 10 else relation
                )
            
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            net.write_html(output_path)
            
            logger.info(f"知识图谱已保存到: {output_path}")
            return True
            
        except ImportError:
            logger.warning("pyvis 未安装，无法生成可视化")
            return False
        except Exception as e:
            logger.error(f"可视化知识图谱失败: {e}")
            return False
    
    def save(self, filepath: str):
        """保存知识图谱"""
        try:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            if filepath.endswith('.gml'):
                nx.write_gml(self.graph, filepath)
            else:
                data = {
                    'nodes': [],
                    'edges': [],
                    'metadata': {
                        'saved_at': __import__('datetime').datetime.now().isoformat(),
                        'statistics': self.get_statistics()
                    }
                }
                
                for node, attrs in self.graph.nodes(data=True):
                    data['nodes'].append({
                        'id': node,
                        'attributes': self._make_json_serializable(attrs)
                    })
                
                for source, target, attrs in self.graph.edges(data=True):
                    data['edges'].append({
                        'source': source,
                        'target': target,
                        'attributes': self._make_json_serializable(attrs)
                    })
                
                with open(filepath, 'w', encoding='utf-8') as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
            
            logger.info(f"知识图谱已保存到: {filepath}")
            
        except Exception as e:
            logger.error(f"保存知识图谱失败: {e}")
            raise KnowledgeGraphError(f"无法保存知识图谱到: {filepath}", {'error': str(e)})
    
    def load(self, filepath: str):
        """加载知识图谱"""
        try:
            if filepath.endswith('.gml'):
                self.graph = nx.read_gml(filepath)
            else:
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                self.graph = nx.DiGraph()
                
                for node_data in data['nodes']:
                    self.graph.add_node(node_data['id'], **node_data['attributes'])
                
                for edge_data in data['edges']:
                    self.graph.add_edge(
                        edge_data['source'],
                        edge_data['target'],
                        **edge_data['attributes']
                    )
            
            stats = self.get_statistics()
            logger.info(f"知识图谱已从 {filepath} 加载，包含 {stats['total_nodes']} 个节点和 {stats['total_edges']} 条边")
            
        except Exception as e:
            logger.error(f"加载知识图谱失败: {e}")
            raise KnowledgeGraphError(f"无法从 {filepath} 加载知识图谱", {'error': str(e)})
    
    def _make_json_serializable(self, obj):
        """使对象可序列化为 JSON"""
        if isinstance(obj, (list, dict, str, int, float, bool, type(None))):
            return obj
        elif isinstance(obj, (set, tuple)):
            return list(obj)
        else:
            return str(obj)
    
    def get_networkx_graph(self) -> nx.DiGraph:
        """获取 NetworkX 图对象"""
        return self.graph.copy()
