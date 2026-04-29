import os
import json
import re
import traceback
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime
from abc import ABC, abstractmethod

from src.rag import RAGEngine
from src.knowledge_graph import KnowledgeGraphBuilder
from src.llm import LLMService
from src.utils import (
    get_logger,
    DataProcessingError,
    safe_execute,
    log_exception,
    ErrorHandler
)
from src.config import (
    AnalyzerConfig,
    DomainTemplate,
    get_template_manager
)

logger = get_logger()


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
    
    def to_dict(self) -> Dict:
        return {
            'topic': self.topic,
            'papers': self.papers,
            'key_entities': self.key_entities,
            'key_relations': self.key_relations,
            'research_timeline': self.research_timeline,
            'method_comparison': self.method_comparison,
            'hot_topics': self.hot_topics
        }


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
    
    def to_dict(self) -> Dict:
        return {
            'title': self.title,
            'generated_at': self.generated_at,
            'topic': self.topic,
            'total_papers': self.total_papers,
            'sections': self.sections,
            'references': self.references,
            'key_insights': self.key_insights,
            'research_gaps': self.research_gaps,
            'future_directions': self.future_directions
        }
    
    def save(self, filepath: str):
        """保存报告"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        if filepath.endswith('.json'):
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(self.to_dict(), f, ensure_ascii=False, indent=2, default=str)
        elif filepath.endswith('.md'):
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(self.to_markdown())
        
        logger.info(f"报告已保存到: {filepath}")


class BaseSectionGenerator(ABC):
    """章节生成器基类"""
    
    def __init__(self, llm_service: LLMService = None, 
                 domain_template: DomainTemplate = None):
        self.llm_service = llm_service or LLMService()
        self.domain_template = domain_template
        
        if self.domain_template is None:
            manager = get_template_manager()
            self.domain_template = manager.get_template('default')
    
    @abstractmethod
    def generate(self, context: ResearchContext, rag_context: str = "", 
                 sources: List[Dict] = None) -> str:
        """生成章节内容"""
        pass
    
    def _get_prompt_template(self, template_name: str) -> str:
        """获取提示词模板"""
        template = self.domain_template.get_prompt_template(template_name)
        if template is None:
            return self._get_default_template(template_name)
        return template.template
    
    def _get_default_template(self, template_name: str) -> str:
        """获取默认提示词模板"""
        default_templates = {
            'introduction': """请基于以下文献资料，撰写关于 '{topic}' 的研究背景与意义介绍。要求：
1. 阐述该研究领域的重要性
2. 说明当前研究面临的主要挑战
3. 概述现有研究的主要方向

文献资料：
{context}

请撰写引言（300-500字）：""",
            'timeline': """请基于以下研究时间线数据，撰写该领域的研究发展脉络分析。要求：
1. 按时间顺序梳理关键研究节点
2. 分析各阶段的研究特点和贡献
3. 总结技术演变趋势

时间线数据：
{timeline_data}

请撰写（400-600字）：""",
            'method_review': """请基于以下方法分析数据，撰写核心技术方法综述。要求：
1. 分类介绍主要技术方法
2. 分析各方法的优缺点和适用场景
3. 总结技术演变趋势

方法数据：
{method_data}

请撰写（500-800字）：""",
            'comparison': """请基于以下对比数据，撰写创新点对比分析。要求：
1. 对比各方法的创新点
2. 分析技术演进的关键突破
3. 总结当前技术发展的特点

对比数据：
{comparison_data}

请撰写（400-600字）：""",
            'hotspots': """请基于以下研究热点数据，撰写研究热点与趋势分析。要求：
1. 总结当前主要研究热点
2. 分析热点形成的原因
3. 预测未来发展趋势

热点数据：
{hotspot_data}

请撰写（300-500字）：""",
            'conclusion': """请基于对 '{topic}' 领域的文献分析，撰写总结与展望部分。要求：
1. 总结该领域的主要研究成果
2. 分析当前研究存在的局限性
3. 展望未来的研究方向和机会

请撰写（300-400字）：""",
            'key_insights': """请从以下研究上下文中提取3-5个关键洞察。要求：
1. 每个洞察简洁明了（一句话）
2. 涵盖研究的主要发现
3. 具有学术价值

研究上下文：
{context}

请以 JSON 数组格式返回，例如：
["洞察1", "洞察2", "洞察3"]""",
            'research_gaps': """请基于以下研究分析，识别当前领域存在的3-5个研究空白。要求：
1. 每个空白简洁明了（一句话）
2. 具有实际研究价值
3. 可以作为未来研究方向

研究分析：
{context}

请以 JSON 数组格式返回，例如：
["空白1", "空白2", "空白3"]""",
            'future_directions': """请基于以下研究分析，建议3-5个未来研究方向。要求：
1. 每个方向简洁明了（一句话）
2. 具有可行性
3. 符合领域发展趋势

研究分析：
{context}

请以 JSON 数组格式返回，例如：
["方向1", "方向2", "方向3"]"""
        }
        return default_templates.get(template_name, '')


class IntroductionGenerator(BaseSectionGenerator):
    """引言生成器"""
    
    def generate(self, context: ResearchContext, rag_context: str = "", 
                 sources: List[Dict] = None) -> str:
        """生成引言"""
        try:
            template = self._get_prompt_template('introduction')
            prompt = template.format(topic=context.topic, context=rag_context[:5000])
            
            result = self.llm_service.generate(prompt)
            content = result.text.strip()
            
            if not content or len(content) < 50:
                logger.warning("LLM 生成的引言内容过短，使用模板生成")
                content = self._generate_fallback(context, rag_context)
            
            return content
            
        except Exception as e:
            logger.error(f"生成引言失败: {e}")
            return self._generate_fallback(context, rag_context)
    
    def _generate_fallback(self, context: ResearchContext, rag_context: str) -> str:
        """备用生成方法"""
        papers_count = len(context.papers)
        topic = context.topic
        
        return f"""## 研究背景与意义

### 1.1 研究背景

近年来，{topic} 领域受到了学术界和工业界的广泛关注。基于对 {papers_count} 篇相关文献的分析，可以看出该领域的研究活动日益活跃，研究成果不断涌现。

### 1.2 研究意义

{topic} 的研究具有重要的理论意义和实践价值：

**理论意义：**
- 推动相关理论的发展和完善
- 为其他领域提供方法借鉴
- 深化对相关问题的理解

**实践价值：**
- 解决实际应用中的关键问题
- 提高现有系统的性能
- 促进技术创新和产业发展

### 1.3 主要挑战

尽管该领域已经取得了显著进展，但仍面临诸多挑战：
- 方法的鲁棒性和泛化能力有待提升
- 计算资源需求较高
- 可解释性需要加强
- 实际应用场景的复杂性

本综述旨在系统梳理该领域的研究进展，为后续研究提供参考。"""


class TimelineGenerator(BaseSectionGenerator):
    """时间线生成器"""
    
    def generate(self, context: ResearchContext, rag_context: str = "", 
                 sources: List[Dict] = None) -> str:
        """生成时间线章节"""
        try:
            timeline_data = json.dumps(context.research_timeline[:10], ensure_ascii=False, indent=2)
            
            template = self._get_prompt_template('timeline')
            prompt = template.format(timeline_data=timeline_data)
            
            result = self.llm_service.generate(prompt)
            content = result.text.strip()
            
            if not content or len(content) < 50:
                logger.warning("LLM 生成的时间线内容过短，使用模板生成")
                content = self._generate_fallback(context)
            
            return content
            
        except Exception as e:
            logger.error(f"生成时间线失败: {e}")
            return self._generate_fallback(context)
    
    def _generate_fallback(self, context: ResearchContext) -> str:
        """备用生成方法"""
        timeline_text = "### 2.1 研究发展时间线\n\n"
        
        for item in context.research_timeline:
            year = item.get('year', '未知')
            count = item.get('paper_count', 0)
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
        
        timeline_text += "### 2.2 发展趋势分析\n\n"
        timeline_text += """
从时间线可以看出该领域的几个发展趋势：

1. **研究热度持续增长**：近年来相关论文数量持续增加，表明该领域的研究活动日益活跃。

2. **技术演变加速**：新的方法和技术不断涌现，迭代速度加快。

3. **跨领域融合**：该领域的研究越来越多地借鉴其他领域的技术和方法。

4. **应用导向增强**：研究越来越关注实际应用场景的需求。
"""
        
        return timeline_text


class MethodReviewGenerator(BaseSectionGenerator):
    """方法综述生成器"""
    
    def generate(self, context: ResearchContext, rag_context: str = "", 
                 sources: List[Dict] = None) -> str:
        """生成方法综述"""
        try:
            method_data = json.dumps({
                'method_evolution': context.method_comparison[:8],
                'papers_count': len(context.papers)
            }, ensure_ascii=False, indent=2)
            
            template = self._get_prompt_template('method_review')
            prompt = template.format(method_data=method_data)
            
            result = self.llm_service.generate(prompt)
            content = result.text.strip()
            
            if not content or len(content) < 50:
                logger.warning("LLM 生成的方法综述内容过短，使用模板生成")
                content = self._generate_fallback(context)
            
            return content
            
        except Exception as e:
            logger.error(f"生成方法综述失败: {e}")
            return self._generate_fallback(context)
    
    def _generate_fallback(self, context: ResearchContext) -> str:
        """备用生成方法"""
        methods_text = "### 3.1 主要技术方法分类\n\n"
        
        for method in context.method_comparison[:5]:
            name = method.get('method', '未知方法')
            count = method.get('paper_count', 0)
            categories = method.get('top_categories', [])
            
            methods_text += f"**{name}**\n"
            methods_text += f"- 相关论文：{count} 篇\n"
            if categories:
                methods_text += f"- 主要应用领域：{', '.join(categories)}\n"
            methods_text += "\n"
        
        methods_text += "### 3.2 技术演变历程\n\n"
        methods_text += """
各技术方法的发展呈现以下特点：

1. **早期阶段**：传统方法为主，注重理论基础
2. **发展阶段**：新方法不断涌现，性能显著提升
3. **融合阶段**：多种方法相互借鉴，综合性能提升

### 3.3 各方法优缺点分析

| 方法类型 | 优势 | 局限 |
|---------|------|------|
| 传统方法 | 可解释性好、理论基础扎实 | 性能有限、适应能力弱 |
| 深度学习方法 | 性能优异、适应能力强 | 可解释性差、数据需求大 |
| 混合方法 | 综合性能好、适用性广 | 复杂度高、调试困难 |
"""
        
        return methods_text


class ComparisonGenerator(BaseSectionGenerator):
    """对比分析生成器"""
    
    def generate(self, context: ResearchContext, rag_context: str = "", 
                 sources: List[Dict] = None) -> str:
        """生成对比分析"""
        try:
            comparison_data = json.dumps(context.method_comparison[:8], ensure_ascii=False, indent=2)
            
            template = self._get_prompt_template('comparison')
            prompt = template.format(comparison_data=comparison_data)
            
            result = self.llm_service.generate(prompt)
            content = result.text.strip()
            
            if not content or len(content) < 50:
                logger.warning("LLM 生成的对比分析内容过短，使用模板生成")
                content = self._generate_fallback(context)
            
            return content
            
        except Exception as e:
            logger.error(f"生成对比分析失败: {e}")
            return self._generate_fallback(context)
    
    def _generate_fallback(self, context: ResearchContext) -> str:
        """备用生成方法"""
        comparison_text = "### 4.1 各方法对比分析\n\n"
        
        comparison_text += "| 方法类型 | 论文数量 | 主要应用领域 | 代表论文 |\n"
        comparison_text += "|---------|---------|-------------|---------|\n"
        
        for method in context.method_comparison[:8]:
            name = method.get('method', '未知')
            count = method.get('paper_count', 0)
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
        
        comparison_text += "\n### 4.2 创新点分析\n\n"
        comparison_text += """
各方法的创新点主要体现在以下几个维度：

**架构创新：**
- 神经网络结构的设计与改进
- 注意力机制的创新应用
- 多模态融合架构

**训练方法创新：**
- 新的损失函数设计
- 数据增强策略
- 自监督/半监督学习方法

**应用创新：**
- 新的任务场景适配
- 跨领域迁移
- 效率优化
"""
        
        return comparison_text


class HotspotGenerator(BaseSectionGenerator):
    """研究热点生成器"""
    
    def generate(self, context: ResearchContext, rag_context: str = "", 
                 sources: List[Dict] = None) -> str:
        """生成研究热点"""
        try:
            hotspot_data = json.dumps({
                'hot_topics': context.hot_topics[:10],
                'papers_count': len(context.papers)
            }, ensure_ascii=False, indent=2)
            
            template = self._get_prompt_template('hotspots')
            prompt = template.format(hotspot_data=hotspot_data)
            
            result = self.llm_service.generate(prompt)
            content = result.text.strip()
            
            if not content or len(content) < 50:
                logger.warning("LLM 生成的研究热点内容过短，使用模板生成")
                content = self._generate_fallback(context)
            
            return content
            
        except Exception as e:
            logger.error(f"生成研究热点失败: {e}")
            return self._generate_fallback(context)
    
    def _generate_fallback(self, context: ResearchContext) -> str:
        """备用生成方法"""
        hotspot_text = "### 5.1 当前研究热点\n\n"
        
        hotspot_text += "根据文献分析，当前的主要研究热点包括：\n\n"
        
        for i, (topic_name, count) in enumerate(context.hot_topics[:10], 1):
            hotspot_text += f"{i}. **{topic_name}**（出现 {count} 次）\n"
        
        hotspot_text += "\n### 5.2 发展趋势预测\n\n"
        hotspot_text += """
基于历史数据分析，未来可能的发展趋势包括：

1. **方法融合**：多种技术方法的结合，如 Transformer + 扩散模型
2. **效率优化**：针对大模型的轻量化和加速技术
3. **多模态学习**：结合文本、图像、音频等多种模态
4. **可解释性**：提升模型的可解释性和可信度
5. **小样本学习**：在数据有限场景下的有效学习方法
"""
        
        return hotspot_text


class ConclusionGenerator(BaseSectionGenerator):
    """结论生成器"""
    
    def generate(self, context: ResearchContext, rag_context: str = "", 
                 sources: List[Dict] = None) -> str:
        """生成结论"""
        try:
            template = self._get_prompt_template('conclusion')
            prompt = template.format(topic=context.topic)
            
            result = self.llm_service.generate(prompt)
            content = result.text.strip()
            
            if not content or len(content) < 50:
                logger.warning("LLM 生成的结论内容过短，使用模板生成")
                content = self._generate_fallback(context)
            
            return content
            
        except Exception as e:
            logger.error(f"生成结论失败: {e}")
            return self._generate_fallback(context)
    
    def _generate_fallback(self, context: ResearchContext) -> str:
        """备用生成方法"""
        return f"""## 总结与展望

### 6.1 主要研究成果总结

通过对 {len(context.papers)} 篇文献的系统分析，{context.topic} 领域的研究取得了以下主要成果：

1. **理论体系逐步完善**：形成了较为完整的理论框架
2. **方法技术不断创新**：新方法和新技术持续涌现
3. **应用场景不断拓展**：从实验室走向实际应用
4. **评估体系逐渐成熟**：形成了标准化的评测基准

### 6.2 研究局限与挑战

尽管取得了显著进展，但该领域仍面临以下挑战：

- **理论基础有待加强**：部分方法缺乏坚实的理论支撑
- **可解释性不足**：黑盒模型的决策过程难以理解
- **数据依赖问题**：部分方法对高质量数据依赖严重
- **伦理与安全问题**：技术发展带来的伦理考量

### 6.3 未来研究展望

未来的研究可以关注以下方向：

1. **理论创新**：探索更坚实的理论基础
2. **方法融合**：结合多种方法的优势
3. **效率优化**：降低计算资源需求
4. **可解释性研究**：提升模型的可理解性
5. **伦理与安全**：负责任的 AI 发展

总体而言，{context.topic} 领域具有广阔的发展前景，期待未来有更多突破性的研究成果。"""


class InsightsExtractor(BaseSectionGenerator):
    """关键洞察提取器"""
    
    def extract(self, context: ResearchContext) -> List[str]:
        """提取关键洞察"""
        try:
            context_summary = f"研究主题: {context.topic}\n"
            context_summary += f"论文数量: {len(context.papers)}\n"
            context_summary += f"研究热点: {[t[0] for t in context.hot_topics[:5]]}\n"
            
            template = self._get_prompt_template('key_insights')
            prompt = template.format(context=context_summary)
            
            result = self.llm_service.generate(prompt)
            content = result.text.strip()
            
            insights = self._parse_json_array(content)
            
            if not insights:
                logger.warning("LLM 提取的关键洞察为空，使用默认值")
                insights = self._get_default_insights(context)
            
            return insights
            
        except Exception as e:
            logger.error(f"提取关键洞察失败: {e}")
            return self._get_default_insights(context)
    
    def _parse_json_array(self, content: str) -> List[str]:
        """解析 JSON 数组"""
        try:
            json_match = re.search(r'\[.*\]', content, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass
        
        lines = content.strip().split('\n')
        result = []
        for line in lines:
            line = re.sub(r'^\s*[\d\-\*]+\s*', '', line).strip()
            if line and len(line) > 5:
                result.append(line)
        
        return result
    
    def _get_default_insights(self, context: ResearchContext) -> List[str]:
        """获取默认洞察"""
        return [
            f"该领域近年来发展迅速，已成为研究热点",
            f"多种技术方法相互借鉴、融合创新",
            f"实验验证和基准测试推动了技术进步",
            f"实际应用需求引导研究方向",
            f"开源社区和数据集促进了研究发展"
        ]


class ResearchGapsExtractor(BaseSectionGenerator):
    """研究空白识别器"""
    
    def extract(self, context: ResearchContext) -> List[str]:
        """识别研究空白"""
        try:
            context_summary = f"研究主题: {context.topic}\n"
            context_summary += f"论文数量: {len(context.papers)}\n"
            context_summary += f"方法对比: {[m.get('method', '') for m in context.method_comparison[:5]]}\n"
            
            template = self._get_prompt_template('research_gaps')
            prompt = template.format(context=context_summary)
            
            result = self.llm_service.generate(prompt)
            content = result.text.strip()
            
            gaps = self._parse_json_array(content)
            
            if not gaps:
                logger.warning("LLM 识别的研究空白为空，使用默认值")
                gaps = self._get_default_gaps(context)
            
            return gaps
            
        except Exception as e:
            logger.error(f"识别研究空白失败: {e}")
            return self._get_default_gaps(context)
    
    def _parse_json_array(self, content: str) -> List[str]:
        """解析 JSON 数组"""
        try:
            json_match = re.search(r'\[.*\]', content, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass
        
        lines = content.strip().split('\n')
        result = []
        for line in lines:
            line = re.sub(r'^\s*[\d\-\*]+\s*', '', line).strip()
            if line and len(line) > 5:
                result.append(line)
        
        return result
    
    def _get_default_gaps(self, context: ResearchContext) -> List[str]:
        """获取默认研究空白"""
        return [
            "跨领域迁移能力有待提升",
            "模型可解释性需要加强",
            "小样本场景下的性能有待改进",
            "实时推理效率需要优化",
            "伦理和安全问题需要更多关注"
        ]


class FutureDirectionsExtractor(BaseSectionGenerator):
    """未来研究方向提取器"""
    
    def extract(self, context: ResearchContext) -> List[str]:
        """提取未来研究方向"""
        try:
            context_summary = f"研究主题: {context.topic}\n"
            context_summary += f"论文数量: {len(context.papers)}\n"
            context_summary += f"研究热点: {[t[0] for t in context.hot_topics[:5]]}\n"
            
            template = self._get_prompt_template('future_directions')
            prompt = template.format(context=context_summary)
            
            result = self.llm_service.generate(prompt)
            content = result.text.strip()
            
            directions = self._parse_json_array(content)
            
            if not directions:
                logger.warning("LLM 提取的未来方向为空，使用默认值")
                directions = self._get_default_directions(context)
            
            return directions
            
        except Exception as e:
            logger.error(f"提取未来方向失败: {e}")
            return self._get_default_directions(context)
    
    def _parse_json_array(self, content: str) -> List[str]:
        """解析 JSON 数组"""
        try:
            json_match = re.search(r'\[.*\]', content, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass
        
        lines = content.strip().split('\n')
        result = []
        for line in lines:
            line = re.sub(r'^\s*[\d\-\*]+\s*', '', line).strip()
            if line and len(line) > 5:
                result.append(line)
        
        return result
    
    def _get_default_directions(self, context: ResearchContext) -> List[str]:
        """获取默认未来方向"""
        return [
            "探索更高效的模型架构和训练方法",
            "加强多模态学习和跨领域迁移研究",
            "提升模型的可解释性和可信度",
            "研究小样本和零样本学习场景",
            "关注AI伦理和安全问题"
        ]


class ResearchContextAnalyzer:
    """研究上下文分析器"""
    
    def __init__(self, config: AnalyzerConfig = None,
                 domain_template: DomainTemplate = None):
        self.config = config or AnalyzerConfig()
        self.domain_template = domain_template
        
        if self.domain_template is None:
            manager = get_template_manager()
            self.domain_template = manager.get_template('default')
        
        logger.info("研究上下文分析器初始化完成")
    
    @log_exception(logger=logger)
    def build_research_timeline(self, papers: List[Dict]) -> List[Dict]:
        """构建研究时间线"""
        timeline = []
        
        for paper in papers:
            published = paper.get('published', '')
            if not published:
                continue
            
            year_match = re.search(r'(\d{4})', str(published))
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
        
        logger.info(f"构建研究时间线完成，包含 {len(aggregated_timeline)} 个年份")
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
    
    @log_exception(logger=logger)
    def analyze_method_evolution(self, papers: List[Dict], 
                                  knowledge_graph: KnowledgeGraphBuilder = None) -> List[Dict]:
        """分析方法演变"""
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
            year_match = re.search(r'(\d{4})', str(published))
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
        
        logger.info(f"分析方法演变完成，发现 {len(evolution)} 种方法")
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
    
    @log_exception(logger=logger)
    def identify_hot_topics(self, papers: List[Dict], 
                            knowledge_graph: KnowledgeGraphBuilder = None,
                            top_n: int = 10) -> List[Tuple[str, int]]:
        """识别研究热点"""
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
        
        logger.info(f"识别研究热点完成，发现 {len(sorted_topics)} 个热点")
        return sorted_topics[:top_n]
    
    @log_exception(logger=logger)
    def compare_methods(self, papers: List[Dict]) -> List[Dict]:
        """对比不同方法"""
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
                year_match = re.search(r'(\d{4})', str(published))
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
        
        logger.info(f"方法对比分析完成，对比 {len(comparison)} 种方法")
        return comparison


class ReviewGenerator:
    """文献综述生成器"""
    
    def __init__(self, config: Dict = None,
                 llm_service: LLMService = None,
                 rag_engine: RAGEngine = None,
                 knowledge_graph: KnowledgeGraphBuilder = None,
                 domain_template: DomainTemplate = None):
        
        self.config = config or {}
        
        self.llm_service = llm_service or LLMService(
            self.config.get('llm', {})
        )
        
        self.rag_engine = rag_engine or RAGEngine(
            self.config.get('rag', {})
        )
        
        self.knowledge_graph = knowledge_graph or KnowledgeGraphBuilder(
            self.config.get('knowledge_graph', {}),
            domain_template=domain_template
        )
        
        self.domain_template = domain_template
        if self.domain_template is None:
            manager = get_template_manager()
            self.domain_template = manager.get_template('default')
        
        self.context_analyzer = ResearchContextAnalyzer(
            self.config.get('analyzer', AnalyzerConfig()),
            self.domain_template
        )
        
        self._init_generators()
        
        self.papers = []
        
        logger.info("文献综述生成器初始化完成")
    
    def _init_generators(self):
        """初始化章节生成器"""
        self.intro_generator = IntroductionGenerator(
            self.llm_service, self.domain_template
        )
        self.timeline_generator = TimelineGenerator(
            self.llm_service, self.domain_template
        )
        self.method_generator = MethodReviewGenerator(
            self.llm_service, self.domain_template
        )
        self.comparison_generator = ComparisonGenerator(
            self.llm_service, self.domain_template
        )
        self.hotspot_generator = HotspotGenerator(
            self.llm_service, self.domain_template
        )
        self.conclusion_generator = ConclusionGenerator(
            self.llm_service, self.domain_template
        )
        self.insights_extractor = InsightsExtractor(
            self.llm_service, self.domain_template
        )
        self.gaps_extractor = ResearchGapsExtractor(
            self.llm_service, self.domain_template
        )
        self.directions_extractor = FutureDirectionsExtractor(
            self.llm_service, self.domain_template
        )
    
    @log_exception(logger=logger)
    def load_papers(self, papers: List[Dict]):
        """加载论文数据"""
        if not papers:
            logger.warning("没有提供论文数据")
            return
        
        self.papers = papers
        logger.info(f"已加载 {len(papers)} 篇论文")
        
        logger.info("正在构建 RAG 索引...")
        try:
            self.rag_engine.add_documents(papers)
            logger.info("RAG 索引构建完成")
        except Exception as e:
            logger.error(f"构建 RAG 索引失败: {e}")
        
        logger.info("正在构建知识图谱...")
        try:
            self.knowledge_graph.add_multiple_papers(papers)
            logger.info("知识图谱构建完成")
        except Exception as e:
            logger.error(f"构建知识图谱失败: {e}")
        
        logger.info("数据准备完成！")
    
    @log_exception(logger=logger)
    def generate_review(self, topic: str = None, 
                        output_format: str = 'markdown') -> ReviewReport:
        """生成文献综述"""
        if not self.papers:
            raise ValueError("没有加载论文数据，请先调用 load_papers()")
        
        if topic is None:
            hot_topics = self.context_analyzer.identify_hot_topics(
                self.papers, self.knowledge_graph, top_n=1
            )
            topic = hot_topics[0][0] if hot_topics else "文献综述"
        
        logger.info(f"正在生成关于 '{topic}' 的文献综述...")
        
        logger.info("1. 分析研究上下文...")
        research_context = self._analyze_research_context(topic)
        
        logger.info("2. 构建研究时间线...")
        timeline = self.context_analyzer.build_research_timeline(self.papers)
        research_context.research_timeline = timeline
        
        logger.info("3. 分析方法演变...")
        method_evolution = self.context_analyzer.analyze_method_evolution(
            self.papers, self.knowledge_graph
        )
        
        logger.info("4. 识别研究热点...")
        hot_topics = self.context_analyzer.identify_hot_topics(
            self.papers, self.knowledge_graph, top_n=10
        )
        research_context.hot_topics = hot_topics
        
        logger.info("5. 对比不同方法...")
        method_comparison = self.context_analyzer.compare_methods(self.papers)
        research_context.method_comparison = method_comparison
        
        logger.info("6. 生成综述内容...")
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
        
        logger.info("  - 生成研究背景与意义...")
        intro_query = f"研究背景和意义 {topic}"
        intro_context, intro_sources = self.rag_engine.retrieve_for_generation(intro_query, top_k=5)
        introduction_content = self.intro_generator.generate(context, intro_context, intro_sources)
        report.sections.append({
            'title': '1. 研究背景与意义',
            'content': introduction_content,
            'sources': intro_sources
        })
        
        logger.info("  - 生成研究发展脉络...")
        timeline_content = self.timeline_generator.generate(context)
        report.sections.append({
            'title': '2. 研究发展脉络',
            'content': timeline_content,
            'timeline_data': timeline
        })
        
        logger.info("  - 生成核心技术方法综述...")
        method_content = self.method_generator.generate(context)
        report.sections.append({
            'title': '3. 核心技术方法综述',
            'content': method_content,
            'method_evolution': method_evolution,
            'method_comparison': method_comparison
        })
        
        logger.info("  - 生成创新点对比分析...")
        comparison_content = self.comparison_generator.generate(context)
        report.sections.append({
            'title': '4. 创新点对比分析',
            'content': comparison_content,
            'comparison_data': method_comparison
        })
        
        logger.info("  - 生成研究热点与趋势分析...")
        hotspot_content = self.hotspot_generator.generate(context)
        report.sections.append({
            'title': '5. 研究热点与趋势分析',
            'content': hotspot_content,
            'hot_topics': hot_topics
        })
        
        logger.info("  - 生成总结与展望...")
        conclusion_content = self.conclusion_generator.generate(context)
        report.sections.append({
            'title': '6. 总结与展望',
            'content': conclusion_content
        })
        
        logger.info("  - 提取关键洞察...")
        report.key_insights = self.insights_extractor.extract(context)
        
        logger.info("  - 识别研究空白...")
        report.research_gaps = self.gaps_extractor.extract(context)
        
        logger.info("  - 建议未来研究方向...")
        report.future_directions = self.directions_extractor.extract(context)
        
        report.references = self.papers[:20]
        
        logger.info("综述生成完成！")
        return report
    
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
        
        try:
            self.rag_engine.save(os.path.join(path, 'rag'))
            logger.info("RAG 数据已保存")
        except Exception as e:
            logger.error(f"保存 RAG 数据失败: {e}")
        
        try:
            self.knowledge_graph.save(os.path.join(path, 'knowledge_graph.json'))
            logger.info("知识图谱数据已保存")
        except Exception as e:
            logger.error(f"保存知识图谱数据失败: {e}")
        
        try:
            with open(os.path.join(path, 'papers.json'), 'w', encoding='utf-8') as f:
                json.dump(self.papers, f, ensure_ascii=False, indent=2)
            logger.info("论文数据已保存")
        except Exception as e:
            logger.error(f"保存论文数据失败: {e}")
        
        logger.info(f"所有数据已保存到: {path}")
    
    def load_data(self, path: str):
        """加载数据"""
        rag_path = os.path.join(path, 'rag')
        if os.path.exists(rag_path):
            try:
                self.rag_engine.load(rag_path)
                logger.info("RAG 数据已加载")
            except Exception as e:
                logger.error(f"加载 RAG 数据失败: {e}")
        
        kg_path = os.path.join(path, 'knowledge_graph.json')
        if os.path.exists(kg_path):
            try:
                self.knowledge_graph.load(kg_path)
                logger.info("知识图谱数据已加载")
            except Exception as e:
                logger.error(f"加载知识图谱数据失败: {e}")
        
        papers_path = os.path.join(path, 'papers.json')
        if os.path.exists(papers_path):
            try:
                with open(papers_path, 'r', encoding='utf-8') as f:
                    self.papers = json.load(f)
                logger.info(f"已加载 {len(self.papers)} 篇论文")
            except Exception as e:
                logger.error(f"加载论文数据失败: {e}")
