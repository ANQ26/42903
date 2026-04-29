#!/usr/bin/env python3
"""
知识图谱与大模型轻量化推理的智能文献综述自动生成系统
"""

import os
import sys
import argparse
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import asdict
from datetime import datetime

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.config import (
    SystemConfig,
    load_config,
    save_config,
    get_default_config,
    CrawlerConfig,
    RAGConfig,
    LLMConfig,
    AnalyzerConfig,
    OutputConfig,
    LoggingConfig
)
from src.crawler import DocumentLoader, CrawlResult
from src.knowledge_graph import KnowledgeGraphBuilder
from src.rag import RAGEngine
from src.llm import LLMService
from src.review_generator import ReviewGenerator, ReviewReport
from src.utils import (
    setup_logger,
    get_logger,
    ConfigurationError
)


def print_banner():
    """打印欢迎横幅"""
    banner = """
╔═══════════════════════════════════════════════════════════════╗
║           智能文献综述自动生成系统                                  ║
║    Knowledge Graph & Lightweight LLM Literature Review System ║
╠═══════════════════════════════════════════════════════════════╣
║  功能: 文献爬取 | 知识图谱构建 | RAG检索 | 大模型推理       ║
║  输出: 结构化文献综述 | 知识图谱可视化 | 研究热点分析      ║
╚═══════════════════════════════════════════════════════════════╝
"""
    print(banner)


class LiteratureReviewSystem:
    """文献综述系统主类"""
    
    def __init__(self, config: SystemConfig = None):
        self.config = config or get_default_config()
        
        self.document_loader = DocumentLoader(self.config.crawler)
        self.review_generator = None
        
        self.papers: List[Dict] = []
        
        logger.info("文献综述系统初始化完成")
    
    def search_papers(self, query: str, max_results: int = None, 
                    sources: List[str] = None) -> List[Dict]:
        """
        搜索论文
        
        Args:
            query: 搜索关键词
            max_results: 最大结果数量
            sources: 数据源列表
        
        Returns:
            论文列表
        """
        if max_results is None:
            max_results = self.config.crawler.max_results
        
        if sources is None:
            sources = self.config.crawler.sources
        
        logger.info(f"正在搜索关于 '{query}' 的论文...")
        logger.info(f"数据源: {', '.join(sources)}")
        logger.info(f"最大结果数: {max_results}")
        
        papers, results = self.document_loader.search_all(
            query=query,
            sources=sources,
            max_results=max_results
        )
        
        logger.info(f"\n共找到 {len(papers)} 篇论文")
        
        self.papers = papers
        
        return papers
    
    def load_papers_from_file(self, filepath: str) -> List[Dict]:
        """从文件加载论文"""
        logger.info(f"正在从文件加载论文: {filepath}")
        
        papers = self.document_loader.load_results(filepath)
        logger.info(f"已加载 {len(papers)} 篇论文")
        
        self.papers = papers
        
        return papers
    
    def save_papers(self, filepath: str = None):
        """保存论文到文件"""
        if filepath is None:
            output_dir = self.config.output.output_dir
            os.makedirs(output_dir, exist_ok=True)
            filepath = os.path.join(output_dir, 'papers.json')
        
        self.document_loader.save_results(self.papers, filepath)
    
    def process_papers(self):
        """处理论文（构建 RAG 索引和知识图谱"""
        if not self.papers:
            raise ValueError("没有加载论文数据，请先搜索或加载论文")
        
        logger.info("\n开始处理论文数据...")
        
        self.review_generator = ReviewGenerator(
            config={
                'rag': asdict(self.config.rag),
                'knowledge_graph': asdict(self.config.knowledge_graph),
                'llm': asdict(self.config.llm),
                'analyzer': asdict(self.config.analyzer)
            },
            domain_template=self.config.get_domain_template()
        )
        
        self.review_generator.load_papers(self.papers)
        
        logger.info("\n处理完成！")
        
        stats = self.get_statistics()
        logger.info(f"- RAG 统计: {stats['rag']}")
        logger.info(f"- 知识图谱统计: {stats['knowledge_graph']}")
    
    def generate_review(self, topic: str = None) -> ReviewReport:
        """
        生成文献综述
        
        Args:
            topic: 研究主题
        
        Returns:
            综述报告对象
        """
        if not self.papers:
            raise ValueError("没有加载论文数据，请先搜索或加载论文")
        
        if self.review_generator is None:
            self.process_papers()
        
        logger.info(f"\n正在生成文献综述...")
        report = self.review_generator.generate_review(topic=topic)
        
        logger.info(f"综述生成完成！")
        logger.info(f"报告标题: {report.title}")
        logger.info(f"分析论文数: {report.total_papers}")
        
        return report
    
    def save_report(self, report: ReviewReport, filepath: str = None):
        """保存报告"""
        if filepath is None:
            output_dir = self.config.output.output_dir
            os.makedirs(output_dir, exist_ok=True)
            
            format_ext = '.md' if self.config.output.report_format == 'markdown' else '.json'
            filepath = os.path.join(output_dir, f"literature_review{format_ext}")
        
        report.save(filepath)
        logger.info(f"报告已保存到: {filepath}")
        
        if self.config.output.include_visualization:
            kg_path = os.path.join(output_dir, 'knowledge_graph.html')
            self.visualize_knowledge_graph(kg_path)
    
    def visualize_knowledge_graph(self, output_path: str = None):
        """可视化知识图谱"""
        if self.review_generator is None:
            raise ValueError("请先处理论文数据")
        
        if output_path is None:
            output_dir = self.config.output.output_dir
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, 'knowledge_graph.html')
        
        self.review_generator.visualize_knowledge_graph(output_path)
    
    def get_statistics(self) -> Dict:
        """获取系统统计信息"""
        stats = {
            'total_papers': len(self.papers),
            'rag': {},
            'knowledge_graph': {}
        }
        
        if self.review_generator:
            try:
                stats['rag'] = self.review_generator.get_rag_statistics()
            except Exception as e:
                logger.warning(f"获取 RAG 统计失败: {e}")
            
            try:
                stats['knowledge_graph'] = self.review_generator.get_knowledge_graph_statistics()
            except Exception as e:
                logger.warning(f"获取知识图谱统计失败: {e}")
        
        return stats
    
    def save_all_data(self, path: str = None):
        """保存所有数据"""
        if path is None:
            path = os.path.join(self.config.output.output_dir, 'data')
        
        if self.review_generator:
            self.review_generator.save_data(path)
    
    def load_all_data(self, path: str):
        """加载所有数据"""
        if self.review_generator is None:
            self.review_generator = ReviewGenerator(
                config={
                    'rag': asdict(self.config.rag),
                    'knowledge_graph': asdict(self.config.knowledge_graph),
                    'llm': asdict(self.config.llm),
                    'analyzer': asdict(self.config.analyzer)
                },
                domain_template=self.config.get_domain_template()
            )
        
        self.review_generator.load_data(path)
        self.papers = self.review_generator.papers


def run_interactive():
    """运行交互模式"""
    print_banner()
    
    config = get_default_config()
    system = LiteratureReviewSystem(config)
    
    while True:
        print("\n" + "="*60)
        print("请选择操作:")
        print("1. 搜索论文")
        print("2. 从文件加载论文")
        print("3. 处理论文数据")
        print("4. 生成文献综述")
        print("5. 可视化知识图谱")
        print("6. 查看统计信息")
        print("7. 保存所有数据")
        print("8. 加载数据")
        print("0. 退出")
        print("="*60)
        
        choice = input("\n请输入选项 (0-8): ").strip()
        
        if choice == '1':
            query = input("请输入搜索关键词: ").strip()
            if not query:
                print("关键词不能为空")
                continue
            
            max_results_str = input("请输入最大结果数量 (默认20): ").strip()
            max_results = int(max_results_str) if max_results_str else 20
            
            try:
                system.search_papers(query, max_results=max_results)
                
                print(f"\n找到 {len(system.papers)} 篇论文")
                for i, paper in enumerate(system.papers[:5], 1):
                    print(f"  {i}. {paper.get('title', 'Unknown')[:60]}...")
                
                save_choice = input("是否保存搜索结果? (y/n): ").strip().lower()
                if save_choice == 'y':
                    system.save_papers()
                    print(f"论文已保存到: {config.output.output_dir}")
                    
            except Exception as e:
                print(f"搜索失败: {e}")
                logger.error(f"搜索失败: {e}", exc_info=True)
        
        elif choice == '2':
            filepath = input("请输入论文文件路径: ").strip()
            if not filepath:
                print("路径不能为空")
                continue
            
            if not os.path.exists(filepath):
                print(f"文件不存在: {filepath}")
                continue
            
            try:
                system.load_papers_from_file(filepath)
            except Exception as e:
                print(f"加载失败: {e}")
        
        elif choice == '3':
            try:
                system.process_papers()
            except ValueError as e:
                print(f"错误: {e}")
            except Exception as e:
                print(f"处理失败: {e}")
                logger.error(f"处理失败: {e}", exc_info=True)
        
        elif choice == '4':
            try:
                topic = input("请输入研究主题 (可选): ").strip()
                topic = topic if topic else None
                
                report = system.generate_review(topic=topic)
                
                print("\n" + "="*60)
                print("报告预览:")
                print("="*60)
                for section in report.sections[:3]:
                    print(f"\n## {section['title']}")
                    content = section['content']
                    print(content[:500] + "..." if len(content) > 500 else content)
                
                print(f"\n关键洞察:")
                for i, insight in enumerate(report.key_insights, 1):
                    print(f"  {i}. {insight}")
                
                system.save_report(report)
                
            except ValueError as e:
                print(f"错误: {e}")
            except Exception as e:
                print(f"生成综述失败: {e}")
                logger.error(f"生成综述失败: {e}", exc_info=True)
        
        elif choice == '5':
            try:
                system.visualize_knowledge_graph()
                print(f"知识图谱已保存到: {config.output.output_dir}")
            except Exception as e:
                print(f"错误: {e}")
        
        elif choice == '6':
            try:
                stats = system.get_statistics()
                print("\n系统统计信息:")
                print(f"论文总数: {stats['total_papers']}")
                if stats['rag']:
                    print(f"RAG 统计: {stats['rag']}")
                if stats['knowledge_graph']:
                    print(f"知识图谱统计: {stats['knowledge_graph']}")
            except Exception as e:
                print(f"错误: {e}")
        
        elif choice == '7':
            try:
                path = input("请输入保存路径 (可选): ").strip()
                path = path if path else None
                system.save_all_data(path)
                print(f"数据已保存")
            except Exception as e:
                print(f"错误: {e}")
        
        elif choice == '8':
            path = input("请输入数据路径: ").strip()
            if not path:
                print("路径不能为空")
                continue
            
            if not os.path.exists(path):
                print(f"路径不存在: {path}")
                continue
            
            try:
                system.load_all_data(path)
                print(f"已加载 {len(system.papers)} 篇论文")
            except Exception as e:
                print(f"加载失败: {e}")
        
        elif choice == '0':
            print("感谢使用，再见！")
            break
        
        else:
            print("无效选项，请重新选择")


def run_cli(args):
    """运行命令行模式"""
    config = get_default_config()
    
    if args.config:
        config = load_config(args.config)
    
    system = LiteratureReviewSystem(config)
    
    if args.query:
        papers = system.search_papers(
            query=args.query,
            max_results=args.max_results,
            sources=args.sources.split(',') if args.sources else None
        )
        
        if args.save_papers:
            system.save_papers(args.save_papers)
    
    elif args.load_papers:
        papers = system.load_papers_from_file(args.load_papers)
    else:
        print("请提供 --query 或 --load_papers 参数")
        return
    
    if args.process or args.generate or args.visualize:
        system.process_papers()
    
    if args.generate:
        report = system.generate_review(topic=args.topic)
        
        output_path = args.output or None
        system.save_report(report, output_path)
    
    if args.visualize:
        system.visualize_knowledge_graph()
    
    if args.save_data:
        system.save_all_data(args.save_data)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='知识图谱与大模型轻量化推理的智能文献综述自动生成系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例:
  # 交互模式
  python main.py
  
  # 命令行模式 - 搜索论文并生成综述
  python main.py --query "machine learning" --max_results 20 --process --generate
  
  # 从文件加载论文并生成综述
  python main.py --load_papers papers.json --generate --output review.md
  
  # 可视化知识图谱
  python main.py --load_papers papers.json --process --visualize
        '''
    )
    
    parser.add_argument('--interactive', '-i', action='store_true',
                        help='运行交互模式 (默认)')
    parser.add_argument('--config', '-c', type=str,
                        help='配置文件路径')
    parser.add_argument('--domain', '-d', type=str, default='default',
                        help='领域模板 (default, computer_science, medicine 等)')
    
    parser.add_argument('--query', '-q', type=str,
                        help='搜索关键词')
    parser.add_argument('--max_results', '-n', type=int, default=20,
                        help='最大搜索结果数量 (默认: 20)')
    parser.add_argument('--sources', '-s', type=str,
                        help='数据源，逗号分隔 (如: arxiv,pubmed)')
    parser.add_argument('--load_papers', '-l', type=str,
                        help='从文件加载论文')
    parser.add_argument('--save_papers', type=str,
                        help='保存搜索结果到文件')
    
    parser.add_argument('--process', '-p', action='store_true',
                        help='处理论文数据 (构建RAG索引和知识图谱)')
    parser.add_argument('--generate', '-g', action='store_true',
                        help='生成文献综述')
    parser.add_argument('--topic', '-t', type=str,
                        help='研究主题')
    parser.add_argument('--output', '-o', type=str,
                        help='输出文件路径')
    
    parser.add_argument('--visualize', '-v', action='store_true',
                        help='可视化知识图谱')
    parser.add_argument('--save_data', type=str,
                        help='保存所有数据到目录')
    parser.add_argument('--load_data', type=str,
                        help='从目录加载数据')
    
    parser.add_argument('--llm_type', type=str,
                        help='LLM 类型 (simple, huggingface, openai_compatible)')
    parser.add_argument('--llm_model', type=str,
                        help='LLM 模型名称')
    parser.add_argument('--api_key', type=str,
                        help='API Key (用于 OpenAI 兼容 API)')
    parser.add_argument('--base_url', type=str,
                        help='API 基础 URL (用于 OpenAI 兼容 API)')
    
    args = parser.parse_args()
    
    if args.domain:
        from src.config import get_template_manager
        manager = get_template_manager()
        template = manager.get_template(args.domain)
        default_config = get_default_config()
        default_config.set_domain_template(template)
    
    if args.llm_type:
        default_config = get_default_config()
        default_config.llm.model_type = args.llm_type
    
    if args.llm_model:
        default_config = get_default_config()
        default_config.llm.model_name = args.llm_model
    
    if args.api_key:
        os.environ['OPENAI_API_KEY'] = args.api_key
    
    if args.base_url:
        os.environ['OPENAI_BASE_URL'] = args.base_url
    
    log_config = LoggingConfig()
    setup_logger(
        name='literature_review',
        log_level=log_config.log_level,
        log_file=os.path.join('logs', f'app_{datetime.now().strftime("%Y%m%d")}.log') if log_config.log_to_file else None,
        include_console=log_config.log_to_console,
        include_color=log_config.use_color
    )
    
    if len(sys.argv) == 1 or args.interactive:
        run_interactive()
    else:
        run_cli(args)


if __name__ == '__main__':
    main()
