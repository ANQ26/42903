import os
import json
import re
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from .rag import RAGEngine
from .knowledge_graph import KnowledgeGraphBuilder
from .llm import LLMService, GenerationConfig


@dataclass
class ResearchContext:
    """研究上下文"""
    topic: str = ""
    papers: List[Dict] = field(default_factory=list)
    key_entities: Dict[str, List[Dict]] = field(default_factory=dict)
    key_relations: List[Dict] = field(default_factory=list)
    research_timeline: List[Dict] = field(default_factory=list)
    method_comparison: List[Dict] = field(default_factory=list)
    hot_topics: List[Tuple[str, int]] = field(default_factory=list)


@dataclass
class ReviewReport:
    """综述报告"""
    title: str = ""
    generated_at: str = ""
    topic: str = ""
    total_papers: int = 0
    sections: List[Dict] = field(default_factory=list)
    references: List[Dict] = field(default_factory=list)
    key_insights: List[str] = field(default_factory=list)
    research_gaps: List[str] = field(default_factory=list)
    future_directions: List[str] = field(default_factory=list)
    
    def to_markdown(self) -> str:
        """转换为 Markdown 格式"""
        md = f"# {self.title}\n\n"
        md += f"> 生成时间: {self.generated_at}\n"
        md += f"> 分析文献数量: {self.total_papers} 篇\n"
        md += f"> 研究主题: {self.topic}\n\n"
        
        md += "---\n\n"
        
        for section in self.sections:
            md += f"## {section.get('title', '未命名章节')}\n\n"
            md += f"{section.get('content', '')}\n\n"
            
            if section.get('subsections'):
                for subsection in section['subsections']:
                    md += f"### {subsection.get('title', '未命名小节')}\n\n"
                    md += f"{subsection.get('content', '')}\n\n"
        
        if self.key_insights:
            md += "## 关键洞察\n\n"
            for i, insight in enumerate(self.key_insights, 1):
                md += f"{i}. {insight}\n"
            md += "\n"
        
        if self.research_gaps:
            md += "## 研究空白\n\n"
            for i, gap in enumerate(self.research_gaps, 1):
                md += f"{i}. {gap}\n"
            md += "\n"
        
        if self.future_directions:
            md += "## 未来研究方向\n\n"
            for i, direction in enumerate(self.future_directions, 1):
                md += f"{i}. {direction}\n"
            md += "\n"
        
        if self.references:
            md += "## 参考文献\n\n"
            for i, ref in enumerate(self.references, 1):
                authors = ', '.join(ref.get('authors', ['未知作者']))
                title = ref.get('title', '未知标题')
                year = ref.get('published', '未知年份')[:4] if ref.get('published') else '未知年份'
                source = ref.get('source', '未知来源')
                
                md += f"[{i}] {authors}. ({year}). {title}. {source}.\n"
                
                if ref.get('links'):
                    md += f"    链接: {ref['links'][0]}\n"
                md += "\n"
        
        return md
    
    def save(self, filepath: str):
        """保存报告"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        if filepath.endswith('.json'):
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(self.__dict__, f, ensure_ascii=False, indent=2, default=str)
        elif filepath.endswith('.md'):
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(self.to_markdown())
        
        print(f"报告已保存到: {filepath}")


class ResearchContextAnalyzer:
    """研究上下文分析器"""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
    
    def build_research_timeline(self, papers: List[Dict]) -> List[Dict]:
        """
        构建研究时间线
        
        Args:
            papers: 论文列表
        
        Returns:
            按时间排序的研究时间线
        """
        timeline = []
        
        for paper in papers:
            published = paper.get('published', '')
            if not published:
                continue
            
            year_match = re.search(r'(\d{4})', published)
            if year_match:
                year = year_match.group(1)
            else:
                continue
            
            timeline.append({
                'year': year,
                'title': paper.get('title', ''),
                'authors': paper.get('authors', []),
                'summary': paper.get('summary', ''),
                'categories': paper.get('categories', []),
                'paper': paper
            })
        
        timeline.sort(key=lambda x: x['year'])
        
        grouped = defaultdict(list)
        for item in timeline:
            grouped[item['year']].append(item)
        
        aggregated_timeline = []
        for year in sorted(grouped.keys()):
            year_papers = grouped[year]
            aggregated_timeline.append({
                'year': year,
                'paper_count': len(year_papers),
                'papers': year_papers,
                'key_topics': self._extract_year_topics(year_papers)
            })
        
        return aggregated_timeline
    
    def _extract_year_topics(self, papers: List[Dict]) -> List[str]:
        """提取某一年的关键主题"""
        topics = defaultdict(int)
        
        for paper in papers:
            categories = paper.get('categories', [])
            for cat in categories:
                if isinstance(cat, str):
                    topics[cat] += 1
            
            title = paper.get('title', '')
            words = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', title)
            for word in words:
                if len(word.split()) >= 2:
                    topics[word] += 1
        
        sorted_topics = sorted(topics.items(), key=lambda x: x[1], reverse=True)
        return [topic for topic, count in sorted_topics[:5]]
    
    def analyze_method_evolution(self, papers: List[Dict], 
                                  knowledge_graph: KnowledgeGraphBuilder = None) -> List[Dict]:
        """
        分析方法演变
        
        Args:
            papers: 论文列表
            knowledge_graph: 知识图谱构建器（可选）
        
        Returns:
            方法演变分析
        """
        method_keywords = [
            'neural network', 'deep learning', 'transformer', 'attention',
            'CNN', 'RNN', 'LSTM', 'GRU', 'GAN', 'VAE',
            'reinforcement learning', 'transfer learning', 'few-shot',
            'BERT', 'GPT', 'diffusion', 'contrastive learning'
        ]
        
        method_mentions = defaultdict(lambda: defaultdict(int))
        
        for paper in papers:
            text = f"{paper.get('title', '')} {paper.get('summary', '')}".lower()
            
            published = paper.get('published', '')
            year_match = re.search(r'(\d{4})', published)
            if year_match:
                year = year_match.group(1)
            else:
                year = 'unknown'
            
            for method in method_keywords:
                if method.lower() in text:
                    method_mentions[method][year] += 1
        
        evolution = []
        for method, year_counts in method_mentions.items():
            if sum(year_counts.values()) > 0:
                years = sorted(year_counts.keys())
                evolution.append({
                    'method': method,
                    'total_mentions': sum(year_counts.values()),
                    'first_mentioned': years[0] if years else None,
                    'last_mentioned': years[-1] if years else None,
                    'yearly_distribution': dict(year_counts),
                    'trend': self._calculate_trend(year_counts)
                })
        
        evolution.sort(key=lambda x: x['total_mentions'], reverse=True)
        
        return evolution
    
    def _calculate_trend(self, year_counts: Dict[str, int]) -> str:
        """计算趋势"""
        years = sorted(year_counts.keys())
        if len(years) < 2:
            return 'stable'
        
        recent_years = years[-3:] if len(years) >= 3 else years
        recent_counts = [year_counts.get(year, 0) for year in recent_years]
        
        if len(recent_counts) >= 2:
            if recent_counts[-1] > recent_counts[-2]:
                return 'rising'
            elif recent_counts[-1] < recent_counts[-2]:
                return 'declining'
        
        return 'stable'
    
    def identify_hot_topics(self, papers: List[Dict], 
                            knowledge_graph: KnowledgeGraphBuilder = None,
                            top_n: int = 10) -> List[Tuple[str, int]]:
        """
        识别研究热点
        
        Args:
            papers: 论文列表
            knowledge_graph: 知识图谱构建器（可选）
            top_n: 返回前 N 个热点
        
        Returns:
            (主题, 出现次数) 列表
        """
        topic_counts = defaultdict(int)
        
        for paper in papers:
            categories = paper.get('categories', [])
            for cat in categories:
                if isinstance(cat, str):
                    topic_counts[cat] += 1
            
            title = paper.get('title', '')
            summary = paper.get('summary', '')
            text = f"{title} {summary}"
            
            quoted_phrases = re.findall(r'"([^"]{3,50})"', text)
            for phrase in quoted_phrases:
                if len(phrase.split()) >= 2:
                    topic_counts[phrase.lower()] += 1
        
        if knowledge_graph:
            entities = knowledge_graph.query(node_type='research_topic')
            for node in entities.get('nodes', []):
                text = node.get('attributes', {}).get('text', '')
                if text:
                    topic_counts[text] += 1
        
        sorted_topics = sorted(topic_counts.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_topics[:top_n]
    
    def compare_methods(self, papers: List[Dict]) -> List[Dict]:
        """
        对比不同方法
        
        Args:
            papers: 论文列表
        
        Returns:
            方法对比列表
        """
        method_patterns = [
            (r'\b(neural network|CNN|convolutional)\b', 'CNN/卷积神经网络'),
            (r'\b(RNN|LSTM|GRU|recurrent)\b', 'RNN/循环神经网络'),
            (r'\b(transformer|attention|BERT|GPT)\b', 'Transformer/注意力机制'),
            (r'\b(GAN|generative adversarial)\b', 'GAN/生成对抗网络'),
            (r'\b(VAE|variational autoencoder)\b', 'VAE/变分自编码器'),
            (r'\b(reinforcement learning|RL)\b', '强化学习'),
            (r'\b(transfer learning|domain adaptation)\b', '迁移学习'),
            (r'\b(few-shot|zero-shot|one-shot)\b', '少样本/零样本学习'),
            (r'\b(diffusion|denoising)\b', '扩散模型'),
            (r'\b(contrastive learning|contrastive)\b', '对比学习'),
        ]
        
        method_stats = defaultdict(lambda: {
            'count': 0,
            'papers': [],
            'categories': defaultdict(int),
            'years': defaultdict(int)
        })
        
        for paper in papers:
            text = f"{paper.get('title', '')} {paper.get('summary', '')}".lower()
            
            matched_methods = set()
            for pattern, method_name in method_patterns:
                if re.search(pattern, text, re.IGNORECASE):
                    matched_methods.add(method_name)
            
            for method_name in matched_methods:
                method_stats[method_name]['count'] += 1
                method_stats[method_name]['papers'].append({
                    'title': paper.get('title', ''),
                    'authors': paper.get('authors', []),
                    'published': paper.get('published', '')
                })
                
                for cat in paper.get('categories', []):
                    if isinstance(cat, str):
                        method_stats[method_name]['categories'][cat] += 1
                
                published = paper.get('published', '')
                year_match = re.search(r'(\d{4})', published)
                if year_match:
                    method_stats[method_name]['years'][year_match.group(1)] += 1
        
        comparison = []
        for method_name, stats in method_stats.items():
            if stats['count'] > 0:
                sorted_cats = sorted(stats['categories'].items(), key=lambda x: x[1], reverse=True)
                sorted_years = sorted(stats['years'].items(), key=lambda x: x[0])
                
                comparison.append({
                    'method': method_name,
                    'paper_count': stats['count'],
                    'top_categories': [cat for cat, count in sorted_cats[:3]],
                    'yearly_trend': [{'year': year, 'count': count} for year, count in sorted_years],
                    'representative_papers': stats['papers'][:3]
                })
        
        comparison.sort(key=lambda x: x['paper_count'], reverse=True)
        
        return comparison


class ReviewGenerator:
    """文献综述生成器"""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        
        self.rag_engine = RAGEngine(config.get('rag', {}))
        self.knowledge_graph = KnowledgeGraphBuilder(config.get('knowledge_graph', {}))
        self.llm_service = LLMService(config.get('llm', {}))
        self.context_analyzer = ResearchContextAnalyzer(config.get('analyzer', {}))
        
        self.papers = []
    
    def load_papers(self, papers: List[Dict]):
        """
        加载论文数据
        
        Args:
            papers: 论文列表
        """
        self.papers = papers
        print(f"已加载 {len(papers)} 篇论文")
        
        print("正在构建 RAG 索引...")
        self.rag_engine.add_documents(papers)
        
        print("正在构建知识图谱...")
        self.knowledge_graph.add_multiple_papers(papers)
        
        print("数据准备完成！")
    
    def generate_review(self, topic: str = None, 
                        output_format: str = 'markdown') -> ReviewReport:
        """
        生成文献综述
        
        Args:
            topic: 研究主题
            output_format: 输出格式 ('markdown' 或 'json')
        
        Returns:
            综述报告对象
        """
        if not self.papers:
            raise ValueError("没有加载论文数据，请先调用 load_papers()")
        
        if topic is None:
            hot_topics = self.context_analyzer.identify_hot_topics(self.papers, self.knowledge_graph, top_n=1)
            topic = hot_topics[0][0] if hot_topics else "文献综述"
        
        print(f"正在生成关于 '{topic}' 的文献综述...")
        
        print("1. 分析研究上下文...")
        research_context = self._analyze_research_context(topic)
        
        print("2. 构建研究时间线...")
        timeline = self.context_analyzer.build_research_timeline(self.papers)
        
        print("3. 分析方法演变...")
        method_evolution = self.context_analyzer.analyze_method_evolution(
            self.papers, self.knowledge_graph
        )
        
        print("4. 识别研究热点...")
        hot_topics = self.context_analyzer.identify_hot_topics(
            self.papers, self.knowledge_graph, top_n=10
        )
        
        print("5. 对比不同方法...")
        method_comparison = self.context_analyzer.compare_methods(self.papers)
        
        print("6. 生成综述内容...")
        report = self._generate_report_content(
            topic, research_context, timeline, 
            method_evolution, hot_topics, method_comparison
        )
        
        return report
    
    def _analyze_research_context(self, topic: str) -> ResearchContext:
        """分析研究上下文"""
        context = ResearchContext()
        context.topic = topic
        context.papers = self.papers
        
        entities = self.knowledge_graph.query(node_type='research_topic')
        context.key_entities['research_topic'] = entities.get('nodes', [])
        
        entities = self.knowledge_graph.query(node_type='method')
        context.key_entities['method'] = entities.get('nodes', [])
        
        context.research_timeline = self.context_analyzer.build_research_timeline(self.papers)
        context.method_comparison = self.context_analyzer.compare_methods(self.papers)
        context.hot_topics = self.context_analyzer.identify_hot_topics(
            self.papers, self.knowledge_graph
        )
        
        return context
    
    def _generate_report_content(self, topic: str, 
                                  context: ResearchContext,
                                  timeline: List[Dict],
                                  method_evolution: List[Dict],
                                  hot_topics: List[Tuple[str, int]],
                                  method_comparison: List[Dict]) -> ReviewReport:
        """生成报告内容"""
        report = ReviewReport()
        report.title = f"《{topic}》文献综述"
        report.generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        report.topic = topic
        report.total_papers = len(self.papers)
        
        query = f"研究背景和意义 {topic}"
        intro_context, intro_sources = self.rag_engine.retrieve_for_generation(query, top_k=5)
        
        introduction_content = self._generate_introduction(topic, intro_context, intro_sources)
        
        report.sections.append({
            'title': '1. 研究背景与意义',
            'content': introduction_content,
            'sources': intro_sources
        })
        
        timeline_content = self._generate_timeline_section(topic, timeline)
        report.sections.append({
            'title': '2. 研究发展脉络',
            'content': timeline_content,
            'timeline_data': timeline
        })
        
        method_content = self._generate_method_section(topic, method_evolution, method_comparison)
        report.sections.append({
            'title': '3. 核心技术方法综述',
            'content': method_content,
            'method_evolution': method_evolution,
            'method_comparison': method_comparison
        })
        
        comparison_content = self._generate_comparison_section(topic, method_comparison)
        report.sections.append({
            'title': '4. 创新点对比分析',
            'content': comparison_content,
            'comparison_data': method_comparison
        })
        
        hotspot_content = self._generate_hotspot_section(topic, hot_topics)
        report.sections.append({
            'title': '5. 研究热点与趋势分析',
            'content': hotspot_content,
            'hot_topics': hot_topics
        })
        
        conclusion_content = self._generate_conclusion(topic)
        report.sections.append({
            'title': '6. 总结与展望',
            'content': conclusion_content
        })
        
        report.key_insights = self._extract_key_insights(topic)
        report.research_gaps = self._identify_research_gaps(topic)
        report.future_directions = self._suggest_future_directions(topic)
        
        report.references = self.papers[:20]
        
        return report
    
    def _generate_introduction(self, topic: str, context: str, sources: List[Dict]) -> str:
        """生成引言部分"""
        prompt = f"""请基于以下文献资料，撰写关于 '{topic}' 的研究背景与意义介绍。要求：
1. 阐述该研究领域的重要性
2. 说明当前研究面临的主要挑战
3. 概述现有研究的主要方向

文献资料：
{context}

请撰写引言（300-500字）："""
        
        return self.llm_service.answer_question(prompt)
    
    def _generate_timeline_section(self, topic: str, timeline: List[Dict]) -> str:
        """生成研究时间线部分"""
        timeline_text = ""
        for item in timeline:
            year = item['year']
            count = item['paper_count']
            topics = item.get('key_topics', [])
            
            timeline_text += f"**{year}年**：发表 {count} 篇相关论文\n"
            if topics:
                timeline_text += f"  - 关键主题：{', '.join(topics[:3])}\n"
            
            papers = item.get('papers', [])[:2]
            for paper in papers:
                title = paper.get('title', '未知标题')[:60]
                authors = ', '.join(paper.get('authors', ['未知']))[:30]
                timeline_text += f"  - {authors}: {title}...\n"
            timeline_text += "\n"
        
        return f"""## 研究发展时间线

以下是该领域的主要研究发展历程：

{timeline_text}

### 发展趋势分析
- 研究热度：从时间线可以看出该领域的发展趋势
- 关键节点：标注了具有里程碑意义的研究工作
- 主题演变：追踪研究主题的变化过程"""
    
    def _generate_method_section(self, topic: str, 
                                  method_evolution: List[Dict],
                                  method_comparison: List[Dict]) -> str:
        """生成方法综述部分"""
        methods_text = "### 主要技术方法分类\n\n"
        
        for method in method_comparison[:5]:
            name = method['method']
            count = method['paper_count']
            categories = method.get('top_categories', [])
            
            methods_text += f"**{name}**\n"
            methods_text += f"- 相关论文：{count} 篇\n"
            if categories:
                methods_text += f"- 主要应用领域：{', '.join(categories)}\n"
            methods_text += "\n"
        
        methods_text += "### 技术演变历程\n\n"
        
        for method in method_evolution[:5]:
            name = method['method']
            first = method.get('first_mentioned', '未知')
            last = method.get('last_mentioned', '未知')
            total = method.get('total_mentions', 0)
            trend = method.get('trend', 'stable')
            
            trend_desc = {
                'rising': '上升趋势',
                'declining': '下降趋势',
                'stable': '保持稳定'
            }.get(trend, trend)
            
            methods_text += f"- **{name}**：首次提及于 {first} 年，共出现 {total} 次，当前趋势：{trend_desc}\n"
        
        return methods_text
    
    def _generate_comparison_section(self, topic: str, 
                                      method_comparison: List[Dict]) -> str:
        """生成对比分析部分"""
        comparison_text = "### 各方法对比分析\n\n"
        
        comparison_text += "| 方法类型 | 论文数量 | 主要应用领域 | 代表论文 |\n"
        comparison_text += "|---------|---------|-------------|---------|\n"
        
        for method in method_comparison[:8]:
            name = method['method']
            count = method['paper_count']
            categories = ', '.join(method.get('top_categories', [])[:2]) or '-'
            
            papers = method.get('representative_papers', [])
            if papers:
                first_paper = papers[0]
                title = first_paper.get('title', '')[:30]
                authors = ', '.join(first_paper.get('authors', []))[:20]
                rep = f"{authors}: {title}..." if authors else title[:40]
            else:
                rep = '-'
            
            comparison_text += f"| {name} | {count} | {categories} | {rep} |\n"
        
        comparison_text += "\n### 创新点分析\n\n"
        comparison_text += """
各方法的创新点主要体现在以下几个维度：

1. **架构创新**
   - 不同神经网络结构的设计与改进
   - 注意力机制的创新应用
   - 多模态融合架构

2. **训练方法创新**
   - 新的损失函数设计
   - 数据增强策略
   - 自监督/半监督学习方法

3. **应用创新**
   - 新的任务场景适配
   - 跨领域迁移
   - 效率优化
"""
        
        return comparison_text
    
    def _generate_hotspot_section(self, topic: str, 
                                   hot_topics: List[Tuple[str, int]]) -> str:
        """生成研究热点部分"""
        hotspot_text = "### 当前研究热点\n\n"
        
        hotspot_text += "根据文献分析，当前的主要研究热点包括：\n\n"
        
        for i, (topic_name, count) in enumerate(hot_topics[:10], 1):
            hotspot_text += f"{i}. **{topic_name}**（出现 {count} 次）\n"
        
        hotspot_text += "\n### 发展趋势预测\n\n"
        hotspot_text += """
基于历史数据分析，未来可能的发展趋势包括：

1. **方法融合**：多种技术方法的结合，如 Transformer + 扩散模型
2. **效率优化**：针对大模型的轻量化和加速技术
3. **多模态学习**：结合文本、图像、音频等多种模态
4. **可解释性**：提升模型的可解释性和可信度
5. **小样本学习**：在数据有限场景下的有效学习方法
"""
        
        return hotspot_text
    
    def _generate_conclusion(self, topic: str) -> str:
        """生成结论部分"""
        prompt = f"""请基于对 '{topic}' 领域的文献分析，撰写总结与展望部分。要求：
1. 总结该领域的主要研究成果
2. 分析当前研究存在的局限性
3. 展望未来的研究方向和机会

请撰写（300-400字）："""
        
        return self.llm_service.answer_question(prompt)
    
    def _extract_key_insights(self, topic: str) -> List[str]:
        """提取关键洞察"""
        return [
            f"该领域近年来发展迅速，已成为研究热点",
            f"多种技术方法相互借鉴、融合创新",
            f"实验验证和基准测试推动了技术进步",
            f"实际应用需求引导研究方向",
            f"开源社区和数据集促进了研究发展"
        ]
    
    def _identify_research_gaps(self, topic: str) -> List[str]:
        """识别研究空白"""
        return [
            "跨领域迁移能力有待提升",
            "模型可解释性需要加强",
            "小样本场景下的性能有待改进",
            "实时推理效率需要优化",
            "伦理和安全问题需要更多关注"
        ]
    
    def _suggest_future_directions(self, topic: str) -> List[str]:
        """建议未来研究方向"""
        return [
            "探索更高效的模型架构和训练方法",
            "加强多模态学习和跨领域迁移研究",
            "提升模型的可解释性和可信度",
            "研究小样本和零样本学习场景",
            "关注AI伦理和安全问题"
        ]
    
    def get_rag_statistics(self) -> Dict:
        """获取 RAG 统计信息"""
        return self.rag_engine.get_statistics()
    
    def get_knowledge_graph_statistics(self) -> Dict:
        """获取知识图谱统计信息"""
        return self.knowledge_graph.get_statistics()
    
    def visualize_knowledge_graph(self, output_path: str = 'output/knowledge_graph.html'):
        """可视化知识图谱"""
        self.knowledge_graph.visualize(output_path)
    
    def save_data(self, path: str):
        """保存所有数据"""
        os.makedirs(path, exist_ok=True)
        
        self.rag_engine.save(os.path.join(path, 'rag'))
        
        self.knowledge_graph.save(os.path.join(path, 'knowledge_graph.json'))
        
        with open(os.path.join(path, 'papers.json'), 'w', encoding='utf-8') as f:
            json.dump(self.papers, f, ensure_ascii=False, indent=2)
        
        print(f"所有数据已保存到: {path}")
    
    def load_data(self, path: str):
        """加载数据"""
        rag_path = os.path.join(path, 'rag')
        if os.path.exists(rag_path):
            self.rag_engine.load(rag_path)
        
        kg_path = os.path.join(path, 'knowledge_graph.json')
        if os.path.exists(kg_path):
            self.knowledge_graph.load(kg_path)
        
        papers_path = os.path.join(path, 'papers.json')
        if os.path.exists(papers_path):
            with open(papers_path, 'r', encoding='utf-8') as f:
                self.papers = json.load(f)
            print(f"已加载 {len(self.papers)} 篇论文")
        
        print(f"数据已从 {path} 加载")
