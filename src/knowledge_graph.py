import re
import json
import os
from abc import ABC, abstractmethod
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict

import networkx as nx
from pyvis.network import Network


class EntityExtractor:
    """实体抽取器"""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.entity_types = {
            'research_topic': self._extract_research_topics,
            'method': self._extract_methods,
            'dataset': self._extract_datasets,
            'author': self._extract_authors,
            'institution': self._extract_institutions,
            'concept': self._extract_concepts
        }
        
        self.method_keywords = [
            'algorithm', 'method', 'approach', 'technique', 'framework',
            'model', 'network', 'system', 'architecture', 'strategy',
            'neural network', 'deep learning', 'machine learning',
            'transformer', 'CNN', 'RNN', 'LSTM', 'GAN', 'BERT',
            'random forest', 'SVM', 'regression', 'classification',
            'clustering', 'reinforcement learning', 'optimization'
        ]
        
        self.dataset_keywords = [
            'dataset', 'corpus', 'benchmark', 'collection', 'data set',
            'ImageNet', 'COCO', 'MNIST', 'CIFAR', 'WikiText',
            'PubMed', 'ArXiv', 'Common Crawl', 'SQuAD', 'GLUE'
        ]
    
    def extract(self, text: str, paper_info: Dict = None) -> Dict[str, List[Dict]]:
        """
        从文本中抽取实体
        
        Args:
            text: 输入文本
            paper_info: 论文元数据
        
        Returns:
            按类型分组的实体列表
        """
        entities = defaultdict(list)
        
        for entity_type, extractor in self.entity_types.items():
            extracted = extractor(text, paper_info)
            entities[entity_type] = self._deduplicate_entities(extracted)
        
        return dict(entities)
    
    def _extract_research_topics(self, text: str, paper_info: Dict = None) -> List[Dict]:
        """提取研究主题"""
        topics = []
        
        if paper_info:
            categories = paper_info.get('categories', [])
            for cat in categories:
                if isinstance(cat, str):
                    topics.append({
                        'text': cat,
                        'type': 'research_topic',
                        'source': 'categories',
                        'confidence': 0.9
                    })
            
            title = paper_info.get('title', '')
            if title:
                topics.append({
                    'text': title,
                    'type': 'research_topic',
                    'source': 'title',
                    'confidence': 0.85
                })
        
        return topics
    
    def _extract_methods(self, text: str, paper_info: Dict = None) -> List[Dict]:
        """提取方法/技术实体"""
        methods = []
        
        for keyword in self.method_keywords:
            pattern = r'\b' + re.escape(keyword) + r'\b'
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                methods.append({
                    'text': match.group(),
                    'type': 'method',
                    'start': match.start(),
                    'end': match.end(),
                    'source': 'text',
                    'confidence': 0.7
                })
        
        return methods
    
    def _extract_datasets(self, text: str, paper_info: Dict = None) -> List[Dict]:
        """提取数据集实体"""
        datasets = []
        
        for keyword in self.dataset_keywords:
            pattern = r'\b' + re.escape(keyword) + r'\b'
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                datasets.append({
                    'text': match.group(),
                    'type': 'dataset',
                    'start': match.start(),
                    'end': match.end(),
                    'source': 'text',
                    'confidence': 0.7
                })
        
        return datasets
    
    def _extract_authors(self, text: str, paper_info: Dict = None) -> List[Dict]:
        """提取作者实体"""
        authors = []
        
        if paper_info:
            author_list = paper_info.get('authors', [])
            for author in author_list:
                if isinstance(author, str):
                    authors.append({
                        'text': author,
                        'type': 'author',
                        'source': 'metadata',
                        'confidence': 1.0
                    })
        
        return authors
    
    def _extract_institutions(self, text: str, paper_info: Dict = None) -> List[Dict]:
        """提取机构实体"""
        institutions = []
        
        institution_patterns = [
            r'\bUniversity\s+of\s+[\w\s]+?(?=\s*[,;\.])',
            r'\b[\w\s]+?\s+University\b',
            r'\bInstitute\s+of\s+[\w\s]+?(?=\s*[,;\.])',
            r'\b[\w\s]+?\s+Institute\b',
            r'\bLab(oratory)?\s+of\s+[\w\s]+?(?=\s*[,;\.])',
            r'\b[\w\s]+?\s+Lab(oratory)?\b',
            r'\bMicrosoft\s+Research\b',
            r'\bGoogle\s+(Research|Brain|DeepMind)\b',
            r'\bFacebook\s+(AI\s+)?Research\b',
            r'\bIBM\s+Research\b',
            r'\bAmazon\s+(Web\s+Services|AWS|Research)\b'
        ]
        
        for pattern in institution_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                institutions.append({
                    'text': match.group().strip(),
                    'type': 'institution',
                    'start': match.start(),
                    'end': match.end(),
                    'source': 'text',
                    'confidence': 0.6
                })
        
        return institutions
    
    def _extract_concepts(self, text: str, paper_info: Dict = None) -> List[Dict]:
        """提取概念实体"""
        concepts = []
        
        concept_patterns = [
            r'"([^"]+)"',
            r'`([^`]+)`',
            r"'([^']+)'",
        ]
        
        for pattern in concept_patterns:
            matches = re.finditer(pattern, text)
            for match in matches:
                concept_text = match.group(1)
                if len(concept_text.split()) <= 5 and len(concept_text) > 2:
                    concepts.append({
                        'text': concept_text,
                        'type': 'concept',
                        'start': match.start(1),
                        'end': match.end(1),
                        'source': 'quoted_text',
                        'confidence': 0.5
                    })
        
        return concepts
    
    def _deduplicate_entities(self, entities: List[Dict]) -> List[Dict]:
        """实体去重"""
        seen = set()
        unique_entities = []
        
        for entity in entities:
            key = (entity.get('text', '').lower(), entity.get('type', ''))
            if key not in seen:
                seen.add(key)
                unique_entities.append(entity)
        
        return unique_entities


class RelationExtractor:
    """关系抽取器"""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        
        self.relation_patterns = [
            {
                'pattern': r'(\w+)\s+(use|uses|using|used)\s+(the\s+)?(\w+)',
                'relation': 'uses_method',
                'source_group': 1,
                'target_group': 4
            },
            {
                'pattern': r'(\w+)\s+(propose|proposes|proposed)\s+(a\s+)?(\w+)',
                'relation': 'proposes',
                'source_group': 1,
                'target_group': 4
            },
            {
                'pattern': r'(\w+)\s+(evaluate|evaluates|evaluated)\s+(on|using)\s+(the\s+)?(\w+)',
                'relation': 'evaluated_on',
                'source_group': 1,
                'target_group': 5
            },
            {
                'pattern': r'(\w+)\s+(improve|improves|improved)\s+(on|over|upon)\s+(the\s+)?(\w+)',
                'relation': 'improves',
                'source_group': 1,
                'target_group': 5
            },
            {
                'pattern': r'(\w+)\s+(based\s+on|builds\s+on|extends)\s+(the\s+)?(\w+)',
                'relation': 'extends',
                'source_group': 1,
                'target_group': 4
            },
            {
                'pattern': r'(\w+)\s+(outperform|outperforms|outperformed)\s+(\w+)',
                'relation': 'outperforms',
                'source_group': 1,
                'target_group': 3
            },
            {
                'pattern': r'(\w+)\s+(achieve|achieves|achieved)\s+(\w+)',
                'relation': 'achieves',
                'source_group': 1,
                'target_group': 3
            }
        ]
    
    def extract(self, text: str, entities: Dict[str, List[Dict]]) -> List[Dict]:
        """
        从文本和实体中抽取关系
        
        Args:
            text: 输入文本
            entities: 已抽取的实体
        
        Returns:
            关系列表
        """
        relations = []
        
        relations.extend(self._extract_explicit_relations(text))
        relations.extend(self._extract_entity_relations(text, entities))
        relations.extend(self._extract_implicit_relations(entities))
        
        return self._deduplicate_relations(relations)
    
    def _extract_explicit_relations(self, text: str) -> List[Dict]:
        """提取显式关系（基于模式匹配）"""
        relations = []
        
        for pattern_info in self.relation_patterns:
            pattern = pattern_info['pattern']
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                try:
                    source = match.group(pattern_info['source_group'])
                    target = match.group(pattern_info['target_group'])
                    
                    if source and target and source.lower() != target.lower():
                        relations.append({
                            'source': source,
                            'target': target,
                            'relation': pattern_info['relation'],
                            'source_type': 'unknown',
                            'target_type': 'unknown',
                            'confidence': 0.6,
                            'source_method': 'pattern_match'
                        })
                except IndexError:
                    continue
        
        return relations
    
    def _extract_entity_relations(self, text: str, entities: Dict[str, List[Dict]]) -> List[Dict]:
        """基于实体上下文抽取关系"""
        relations = []
        
        all_entities = []
        for entity_type, entity_list in entities.items():
            for entity in entity_list:
                all_entities.append({
                    **entity,
                    'entity_type': entity_type
                })
        
        all_entities = [e for e in all_entities if 'start' in e and 'end' in e]
        all_entities.sort(key=lambda x: x['start'])
        
        for i, entity1 in enumerate(all_entities):
            for entity2 in all_entities[i+1:]:
                distance = entity2['start'] - entity1['end']
                
                if distance <= 100:
                    context = text[entity1['end']:entity2['start']].lower()
                    
                    if 'use' in context or 'using' in context or 'used' in context:
                        relations.append({
                            'source': entity1['text'],
                            'target': entity2['text'],
                            'relation': 'uses',
                            'source_type': entity1['entity_type'],
                            'target_type': entity2['entity_type'],
                            'confidence': 0.5,
                            'source_method': 'context_analysis'
                        })
                    
                    if 'propose' in context or 'proposed' in context or 'introduce' in context:
                        relations.append({
                            'source': entity1['text'],
                            'target': entity2['text'],
                            'relation': 'proposes',
                            'source_type': entity1['entity_type'],
                            'target_type': entity2['entity_type'],
                            'confidence': 0.5,
                            'source_method': 'context_analysis'
                        })
                    
                    if 'improve' in context or 'better' in context or 'outperform' in context:
                        relations.append({
                            'source': entity1['text'],
                            'target': entity2['text'],
                            'relation': 'improves',
                            'source_type': entity1['entity_type'],
                            'target_type': entity2['entity_type'],
                            'confidence': 0.5,
                            'source_method': 'context_analysis'
                        })
        
        return relations
    
    def _extract_implicit_relations(self, entities: Dict[str, List[Dict]]) -> List[Dict]:
        """抽取隐含关系（基于实体类型）"""
        relations = []
        
        authors = entities.get('author', [])
        topics = entities.get('research_topic', [])
        methods = entities.get('method', [])
        
        for author in authors:
            for topic in topics:
                relations.append({
                    'source': author['text'],
                    'target': topic['text'],
                    'relation': 'researches',
                    'source_type': 'author',
                    'target_type': 'research_topic',
                    'confidence': 0.4,
                    'source_method': 'type_inference'
                })
        
        for method in methods:
            for topic in topics:
                relations.append({
                    'source': method['text'],
                    'target': topic['text'],
                    'relation': 'applied_to',
                    'source_type': 'method',
                    'target_type': 'research_topic',
                    'confidence': 0.4,
                    'source_method': 'type_inference'
                })
        
        return relations
    
    def _deduplicate_relations(self, relations: List[Dict]) -> List[Dict]:
        """关系去重"""
        seen = set()
        unique_relations = []
        
        for relation in relations:
            key = (
                relation['source'].lower(),
                relation['target'].lower(),
                relation['relation']
            )
            if key not in seen:
                seen.add(key)
                unique_relations.append(relation)
        
        return unique_relations


class KnowledgeGraphBuilder:
    """知识图谱构建器"""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.graph = nx.DiGraph()
        self.entity_extractor = EntityExtractor(config)
        self.relation_extractor = RelationExtractor(config)
        
        self.node_attributes = defaultdict(dict)
        self.edge_attributes = defaultdict(dict)
    
    def add_paper(self, paper: Dict):
        """
        添加一篇论文到知识图谱
        
        Args:
            paper: 论文数据，包含 title, summary, authors 等字段
        """
        paper_id = paper.get('id', f"paper_{len(self.graph.nodes)}")
        paper_title = paper.get('title', 'Untitled')
        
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
        
        entities = self.entity_extractor.extract(text, paper)
        
        for entity_type, entity_list in entities.items():
            for entity in entity_list:
                entity_text = entity['text']
                entity_id = f"{entity_type}_{entity_text.lower().replace(' ', '_')}"
                
                if not self.graph.has_node(entity_id):
                    self.graph.add_node(
                        entity_id,
                        type=entity_type,
                        text=entity_text,
                        source=entity.get('source', 'extracted'),
                        confidence=entity.get('confidence', 0.5)
                    )
                
                self.graph.add_edge(
                    paper_id,
                    entity_id,
                    relation='contains',
                    source_type='paper',
                    target_type=entity_type,
                    confidence=entity.get('confidence', 0.5)
                )
        
        relations = self.relation_extractor.extract(text, entities)
        
        for relation in relations:
            source_text = relation['source']
            target_text = relation['target']
            
            source_id = self._find_entity_node(source_text)
            target_id = self._find_entity_node(target_text)
            
            if source_id and target_id and source_id != target_id:
                edge_key = (source_id, target_id, relation['relation'])
                
                if not self.graph.has_edge(source_id, target_id):
                    self.graph.add_edge(
                        source_id,
                        target_id,
                        relation=relation['relation'],
                        source_type=relation['source_type'],
                        target_type=relation['target_type'],
                        confidence=relation['confidence'],
                        source_method=relation.get('source_method', 'unknown')
                    )
    
    def _find_entity_node(self, text: str) -> Optional[str]:
        """根据文本查找实体节点"""
        for node, attrs in self.graph.nodes(data=True):
            if attrs.get('type') != 'paper':
                node_text = attrs.get('text', '')
                if node_text.lower() == text.lower():
                    return node
        return None
    
    def add_multiple_papers(self, papers: List[Dict]):
        """批量添加论文"""
        for i, paper in enumerate(papers):
            print(f"正在处理论文 {i+1}/{len(papers)}: {paper.get('title', 'Untitled')[:50]}...")
            self.add_paper(paper)
        print(f"已添加 {len(papers)} 篇论文到知识图谱")
    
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
            'relation_types': dict(relation_types)
        }
    
    def query(self, node_id: str = None, node_type: str = None, 
              relation: str = None, depth: int = 1) -> Dict:
        """
        查询知识图谱
        
        Args:
            node_id: 节点ID
            node_type: 节点类型
            relation: 关系类型
            depth: 查询深度
        
        Returns:
            查询结果
        """
        result = {
            'nodes': [],
            'edges': []
        }
        
        if node_id:
            if self.graph.has_node(node_id):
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
        
        return result
    
    def visualize(self, output_path: str = 'knowledge_graph.html', 
                  node_id: str = None, max_nodes: int = 100):
        """
        可视化知识图谱
        
        Args:
            output_path: 输出HTML文件路径
            node_id: 可选的中心节点ID，用于子图可视化
            max_nodes: 最大显示节点数
        """
        if node_id:
            subgraph = nx.ego_graph(self.graph, node_id, radius=2, undirected=True)
        else:
            if len(self.graph.nodes()) > max_nodes:
                print(f"节点数超过 {max_nodes}，将显示随机子图")
                nodes = list(self.graph.nodes())[:max_nodes]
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
        print(f"知识图谱已保存到: {output_path}")
    
    def save(self, filepath: str):
        """
        保存知识图谱到文件
        
        Args:
            filepath: 输出文件路径 (.gml 或 .json)
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        if filepath.endswith('.gml'):
            nx.write_gml(self.graph, filepath)
        else:
            data = {
                'nodes': [],
                'edges': []
            }
            
            for node, attrs in self.graph.nodes(data=True):
                data['nodes'].append({
                    'id': node,
                    'attributes': attrs
                })
            
            for source, target, attrs in self.graph.edges(data=True):
                data['edges'].append({
                    'source': source,
                    'target': target,
                    'attributes': attrs
                })
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"知识图谱已保存到: {filepath}")
    
    def load(self, filepath: str):
        """
        从文件加载知识图谱
        
        Args:
            filepath: 输入文件路径 (.gml 或 .json)
        """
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
        
        print(f"知识图谱已从 {filepath} 加载，包含 {self.graph.number_of_nodes()} 个节点和 {self.graph.number_of_edges()} 条边")
