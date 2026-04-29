import os
import json
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
from datetime import datetime

import networkx as nx


class ResearchVisualizer:
    """研究可视化器"""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
    
    def generate_timeline_data(self, papers: List[Dict]) -> Dict:
        """
        生成时间线数据
        
        Args:
            papers: 论文列表
        
        Returns:
            时间线数据字典
        """
        from src.review_generator import ResearchContextAnalyzer
        analyzer = ResearchContextAnalyzer()
        
        timeline = analyzer.build_research_timeline(papers)
        
        return {
            'timeline': timeline,
            'years': [item['year'] for item in timeline],
            'paper_counts': [item['paper_count'] for item in timeline]
        }
    
    def generate_hotspot_data(self, papers: List[Dict], 
                               knowledge_graph=None,
                               top_n: int = 20) -> Dict:
        """
        生成热点数据
        
        Args:
            papers: 论文列表
            knowledge_graph: 知识图谱构建器（可选）
            top_n: 前 N 个热点
        
        Returns:
            热点数据字典
        """
        from src.review_generator import ResearchContextAnalyzer
        analyzer = ResearchContextAnalyzer()
        
        hot_topics = analyzer.identify_hot_topics(papers, knowledge_graph, top_n=top_n)
        
        return {
            'hot_topics': [{'topic': topic, 'count': count} for topic, count in hot_topics],
            'labels': [topic for topic, count in hot_topics],
            'values': [count for topic, count in hot_topics]
        }
    
    def generate_method_evolution_data(self, papers: List[Dict],
                                        knowledge_graph=None) -> Dict:
        """
        生成方法演变数据
        
        Args:
            papers: 论文列表
            knowledge_graph: 知识图谱构建器（可选）
        
        Returns:
            方法演变数据字典
        """
        from src.review_generator import ResearchContextAnalyzer
        analyzer = ResearchContextAnalyzer()
        
        method_evolution = analyzer.analyze_method_evolution(papers, knowledge_graph)
        
        all_years = set()
        for method in method_evolution:
            all_years.update(method['yearly_distribution'].keys())
        
        sorted_years = sorted(all_years)
        
        trends_data = []
        for method in method_evolution[:10]:
            yearly_counts = []
            for year in sorted_years:
                yearly_counts.append(method['yearly_distribution'].get(year, 0))
            
            trends_data.append({
                'method': method['method'],
                'total_mentions': method['total_mentions'],
                'first_mentioned': method['first_mentioned'],
                'last_mentioned': method['last_mentioned'],
                'trend': method['trend'],
                'yearly_counts': yearly_counts,
                'years': sorted_years
            })
        
        return {
            'methods': method_evolution,
            'trends': trends_data,
            'all_years': sorted_years
        }
    
    def generate_comparison_data(self, papers: List[Dict]) -> Dict:
        """
        生成方法对比数据
        
        Args:
            papers: 论文列表
        
        Returns:
            对比数据字典
        """
        from src.review_generator import ResearchContextAnalyzer
        analyzer = ResearchContextAnalyzer()
        
        method_comparison = analyzer.compare_methods(papers)
        
        return {
            'comparison': method_comparison,
            'table_data': [
                {
                    'method': m['method'],
                    'paper_count': m['paper_count'],
                    'top_categories': ', '.join(m['top_categories'][:2]) if m['top_categories'] else '-',
                    'representative_papers': len(m['representative_papers'])
                }
                for m in method_comparison
            ]
        }
    
    def generate_knowledge_graph_data(self, knowledge_graph) -> Dict:
        """
        生成知识图谱数据（用于前端可视化）
        
        Args:
            knowledge_graph: 知识图谱构建器
        
        Returns:
            节点和边数据字典
        """
        graph = knowledge_graph.graph
        
        nodes = []
        for node, attrs in graph.nodes(data=True):
            nodes.append({
                'id': node,
                'label': attrs.get('title', attrs.get('text', node)),
                'type': attrs.get('type', 'unknown'),
                'attributes': {k: v for k, v in attrs.items()}
            })
        
        edges = []
        for source, target, attrs in graph.edges(data=True):
            edges.append({
                'source': source,
                'target': target,
                'relation': attrs.get('relation', 'unknown'),
                'attributes': {k: v for k, v in attrs.items()}
            })
        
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
        
        node_types = defaultdict(int)
        for node in nodes:
            node_types[node['type']] += 1
        
        relation_types = defaultdict(int)
        for edge in edges:
            relation_types[edge['relation']] += 1
        
        return {
            'nodes': nodes,
            'edges': edges,
            'node_count': len(nodes),
            'edge_count': len(edges),
            'node_types': dict(node_types),
            'relation_types': dict(relation_types),
            'type_colors': type_colors
        }
    
    def generate_word_cloud_data(self, papers: List[Dict], 
                                  max_words: int = 100) -> Dict:
        """
        生成词云数据
        
        Args:
            papers: 论文列表
            max_words: 最大词数
        
        Returns:
            词云数据字典
        """
        import re
        from collections import Counter
        
        stopwords = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'be',
            'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
            'would', 'could', 'should', 'may', 'might', 'must', 'shall', 'can',
            'need', 'dare', 'ought', 'used', 'this', 'that', 'these', 'those',
            'i', 'you', 'he', 'she', 'it', 'we', 'they', 'what', 'which', 'who',
            'whom', 'whose', 'where', 'when', 'why', 'how', 'all', 'each', 'every',
            'both', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor',
            'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 'just',
            'also', 'now', 'here', 'there', 'then', 'once', 'if', 'because', 'as',
            'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against',
            'between', 'into', 'through', 'during', 'before', 'after', 'above',
            'below', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under',
            'again', 'further', 'then', 'once', 'paper', 'study', 'research',
            'method', 'approach', 'system', 'model', 'based', 'using', 'use',
            'used', 'propose', 'proposed', 'show', 'shown', 'results', 'result',
            'data', 'performance', 'state', 'art', 'state-of-the-art', 'task',
            'tasks', 'new', 'novel', 'first', 'one', 'two', 'three', 'four',
            'five', 'six', 'seven', 'eight', 'nine', 'ten', 'many', 'much',
            'more', 'most', 'less', 'least', 'our', 'ours', 'their', 'theirs',
            'his', 'her', 'its', 'mine', 'yours'
        }
        
        all_words = []
        
        for paper in papers:
            text = f"{paper.get('title', '')} {paper.get('summary', '')}".lower()
            words = re.findall(r'\b[a-zA-Z]{3,}\b', text)
            
            for word in words:
                if word not in stopwords and len(word) > 2:
                    all_words.append(word)
        
        word_counts = Counter(all_words)
        top_words = word_counts.most_common(max_words)
        
        if not top_words:
            return {'words': [], 'max_count': 0}
        
        max_count = top_words[0][1]
        
        return {
            'words': [{'word': word, 'count': count} for word, count in top_words],
            'max_count': max_count,
            'total_unique_words': len(word_counts)
        }
    
    def generate_author_collaboration_data(self, papers: List[Dict]) -> Dict:
        """
        生成作者合作数据
        
        Args:
            papers: 论文列表
        
        Returns:
            作者合作数据字典
        """
        from collections import defaultdict
        
        author_papers = defaultdict(list)
        collaborations = defaultdict(int)
        
        for paper_idx, paper in enumerate(papers):
            authors = paper.get('authors', [])
            
            for author in authors:
                author_papers[author].append(paper_idx)
            
            for i, author1 in enumerate(authors):
                for author2 in authors[i+1:]:
                    key = tuple(sorted([author1, author2]))
                    collaborations[key] += 1
        
        top_authors = sorted(
            author_papers.items(), 
            key=lambda x: len(x[1]), 
            reverse=True
        )[:20]
        
        return {
            'author_papers': dict(author_papers),
            'collaborations': [
                {'authors': list(key), 'count': count}
                for key, count in collaborations.items()
            ],
            'top_authors': [
                {'author': author, 'paper_count': len(papers)}
                for author, papers in top_authors
            ],
            'total_authors': len(author_papers),
            'total_collaborations': len(collaborations)
        }


class DashboardGenerator:
    """可视化仪表盘生成器"""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.visualizer = ResearchVisualizer(config)
    
    def generate_dashboard_data(self, papers: List[Dict], 
                                 knowledge_graph=None,
                                 review_report=None) -> Dict:
        """
        生成完整的仪表盘数据
        
        Args:
            papers: 论文列表
            knowledge_graph: 知识图谱构建器（可选）
            review_report: 综述报告（可选）
        
        Returns:
            完整仪表盘数据字典
        """
        dashboard = {
            'generated_at': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'total_papers': len(papers),
            'summary': {}
        }
        
        print("正在生成时间线数据...")
        dashboard['timeline'] = self.visualizer.generate_timeline_data(papers)
        
        print("正在生成热点数据...")
        dashboard['hotspots'] = self.visualizer.generate_hotspot_data(papers, knowledge_graph)
        
        print("正在生成方法演变数据...")
        dashboard['method_evolution'] = self.visualizer.generate_method_evolution_data(
            papers, knowledge_graph
        )
        
        print("正在生成方法对比数据...")
        dashboard['comparison'] = self.visualizer.generate_comparison_data(papers)
        
        print("正在生成词云数据...")
        dashboard['word_cloud'] = self.visualizer.generate_word_cloud_data(papers)
        
        print("正在生成作者合作数据...")
        dashboard['author_collaboration'] = self.visualizer.generate_author_collaboration_data(papers)
        
        if knowledge_graph:
            print("正在生成知识图谱数据...")
            dashboard['knowledge_graph'] = self.visualizer.generate_knowledge_graph_data(
                knowledge_graph
            )
        
        if review_report:
            dashboard['report'] = {
                'title': review_report.title,
                'generated_at': review_report.generated_at,
                'topic': review_report.topic,
                'total_papers': review_report.total_papers,
                'section_count': len(review_report.sections),
                'key_insights': review_report.key_insights,
                'research_gaps': review_report.research_gaps,
                'future_directions': review_report.future_directions
            }
        
        dashboard['summary'] = {
            'total_papers': len(papers),
            'total_topics': len(dashboard['hotspots']['hot_topics']),
            'total_methods': len(dashboard['method_evolution']['methods']),
            'total_authors': dashboard['author_collaboration']['total_authors'],
            'time_span': {
                'start': dashboard['timeline']['years'][0] if dashboard['timeline']['years'] else None,
                'end': dashboard['timeline']['years'][-1] if dashboard['timeline']['years'] else None,
                'total_years': len(dashboard['timeline']['years'])
            }
        }
        
        return dashboard
    
    def save_dashboard(self, dashboard: Dict, filepath: str):
        """
        保存仪表盘数据到文件
        
        Args:
            dashboard: 仪表盘数据
            filepath: 输出文件路径
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(dashboard, f, ensure_ascii=False, indent=2, default=str)
        
        print(f"仪表盘数据已保存到: {filepath}")
    
    def load_dashboard(self, filepath: str) -> Dict:
        """
        从文件加载仪表盘数据
        
        Args:
            filepath: 输入文件路径
        
        Returns:
            仪表盘数据字典
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
