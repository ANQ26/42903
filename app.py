#!/usr/bin/env python3
"""
Streamlit Web 界面 - 智能文献综述系统
"""

import os
import sys
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional

import streamlit as st
import pandas as pd

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

st.set_page_config(
    page_title="智能文献综述系统",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


def init_session_state():
    """初始化会话状态"""
    if 'papers' not in st.session_state:
        st.session_state.papers = []
    
    if 'review_generator' not in st.session_state:
        st.session_state.review_generator = None
    
    if 'report' not in st.session_state:
        st.session_state.report = None
    
    if 'dashboard_data' not in st.session_state:
        st.session_state.dashboard_data = None
    
    if 'system_config' not in st.session_state:
        from src.config import SystemConfig
        st.session_state.system_config = SystemConfig()


def render_sidebar():
    """渲染侧边栏"""
    st.sidebar.title("📚 智能文献综述系统")
    st.sidebar.markdown("---")
    
    page = st.sidebar.radio(
        "选择功能模块",
        ["🏠 主页", 
         "🔍 文献搜索", 
         "📊 知识图谱", 
         "📈 数据分析", 
         "✍️ 生成综述",
         "⚙️ 系统设置"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📋 系统状态")
    
    paper_count = len(st.session_state.papers)
    st.sidebar.metric("已加载论文", f"{paper_count} 篇")
    
    if st.session_state.report:
        st.sidebar.metric("已生成报告", "✅")
    else:
        st.sidebar.metric("已生成报告", "❌")
    
    return page


def render_home():
    """渲染主页"""
    st.title("📚 智能文献综述系统")
    st.markdown("### 知识图谱与大模型轻量化推理的智能文献综述自动生成系统")
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("#### 🔍 文献爬取")
        st.markdown("""
        - 支持 ArXiv 和 PubMed
        - 关键词搜索
        - 批量下载
        """)
        
        st.markdown("#### 🕸️ 知识图谱")
        st.markdown("""
        - 实体抽取
        - 关系挖掘
        - 图谱可视化
        """)
    
    with col2:
        st.markdown("#### 🤖 RAG 检索")
        st.markdown("""
        - 向量化存储
        - 混合检索
        - 语义匹配
        """)
        
        st.markdown("#### 💡 大模型推理")
        st.markdown("""
        - 轻量化模型支持
        - 量化推理
        - PEFT 微调
        """)
    
    with col3:
        st.markdown("#### ✍️ 综述生成")
        st.markdown("""
        - 结构化报告
        - 观点提取
        - 脉络梳理
        """)
        
        st.markdown("#### 📊 数据分析")
        st.markdown("""
        - 研究热点
        - 时间线分析
        - 方法对比
        """)
    
    st.markdown("---")
    
    st.markdown("### 🚀 快速开始")
    
    st.code("""
# 方式1: 交互模式
python main.py

# 方式2: 命令行模式
python main.py --query "machine learning" --max_results 20 --process --generate

# 方式3: 运行示例
python examples.py

# 方式4: Web 界面
streamlit run app.py
    """, language="bash")


def render_paper_search():
    """渲染文献搜索页面"""
    st.title("🔍 文献搜索")
    st.markdown("搜索并加载学术论文数据")
    
    st.markdown("---")
    
    tab1, tab2, tab3 = st.tabs(["🔍 在线搜索", "📂 加载文件", "📋 论文列表"])
    
    with tab1:
        col1, col2 = st.columns([3, 1])
        
        with col1:
            query = st.text_input("搜索关键词", 
                                  placeholder="例如: machine learning, deep learning, NLP")
        
        with col2:
            max_results = st.number_input("最大结果数", 
                                           min_value=5, max_value=100, value=20)
        
        sources = st.multiselect(
            "选择数据源",
            ["arxiv", "pubmed"],
            default=["arxiv", "pubmed"]
        )
        
        if st.button("🔍 开始搜索", type="primary", use_container_width=True):
            if not query:
                st.error("请输入搜索关键词")
            else:
                with st.spinner("正在搜索论文..."):
                    from src.crawler import DocumentLoader
                    
                    config = st.session_state.system_config
                    loader = DocumentLoader(config.crawler.__dict__)
                    
                    papers = loader.search_all(
                        query=query,
                        sources=sources,
                        max_results=max_results
                    )
                    
                    if papers:
                        st.session_state.papers = papers
                        st.success(f"成功搜索到 {len(papers)} 篇论文！")
                        
                        st.rerun()
                    else:
                        st.warning("未找到论文，请尝试其他关键词")
    
    with tab2:
        uploaded_file = st.file_uploader("上传论文数据文件 (JSON)", type=['json'])
        
        if uploaded_file is not None:
            try:
                papers = json.load(uploaded_file)
                st.session_state.papers = papers
                st.success(f"成功加载 {len(papers)} 篇论文！")
            except Exception as e:
                st.error(f"加载失败: {e}")
        
        sample_data = st.checkbox("使用示例数据")
        
        if sample_data and st.button("加载示例数据"):
            sample_papers = [
                {
                    'id': 'test1',
                    'title': 'Deep Learning for Natural Language Processing: A Survey',
                    'summary': 'This paper provides a comprehensive survey of deep learning methods for natural language processing. We cover neural networks, transformers, attention mechanisms, and their applications in various NLP tasks.',
                    'authors': ['John Smith', 'Jane Doe'],
                    'published': '2023-01-15',
                    'categories': ['cs.CL', 'cs.AI'],
                    'source': 'arxiv'
                },
                {
                    'id': 'test2',
                    'title': 'Attention Is All You Need',
                    'summary': 'We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely.',
                    'authors': ['Ashish Vaswani', 'Noam Shazeer'],
                    'published': '2017-06-12',
                    'categories': ['cs.CL'],
                    'source': 'arxiv'
                }
            ]
            st.session_state.papers = sample_papers
            st.success(f"成功加载 {len(sample_papers)} 篇示例论文！")
            st.rerun()
    
    with tab3:
        papers = st.session_state.papers
        
        if not papers:
            st.info("暂无论文数据，请先搜索或加载论文")
        else:
            st.write(f"共 {len(papers)} 篇论文")
            
            df_data = []
            for i, paper in enumerate(papers):
                df_data.append({
                    '序号': i + 1,
                    '标题': paper.get('title', 'Unknown')[:80],
                    '作者': ', '.join(paper.get('authors', []))[:50],
                    '年份': paper.get('published', '')[:4] if paper.get('published') else '',
                    '来源': paper.get('source', 'unknown'),
                    '分类': ', '.join(paper.get('categories', []))
                })
            
            df = pd.DataFrame(df_data)
            st.dataframe(df, use_container_width=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("📥 保存论文数据", use_container_width=True):
                    os.makedirs('output', exist_ok=True)
                    filepath = os.path.join('output', f'papers_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json')
                    
                    with open(filepath, 'w', encoding='utf-8') as f:
                        json.dump(papers, f, ensure_ascii=False, indent=2)
                    
                    st.success(f"已保存到: {filepath}")
            
            with col2:
                if st.button("⚙️ 处理论文数据", type="primary", use_container_width=True):
                    with st.spinner("正在处理论文数据..."):
                        from src.review_generator import ReviewGenerator
                        
                        config = st.session_state.system_config
                        generator = ReviewGenerator({
                            'rag': config.rag.__dict__,
                            'knowledge_graph': config.knowledge_graph.__dict__,
                            'llm': config.llm.__dict__,
                            'analyzer': config.analyzer.__dict__
                        })
                        
                        generator.load_papers(papers)
                        st.session_state.review_generator = generator
                        
                        st.success("论文处理完成！")


def render_knowledge_graph():
    """渲染知识图谱页面"""
    st.title("🕸️ 知识图谱")
    st.markdown("构建和可视化领域知识图谱")
    
    st.markdown("---")
    
    if st.session_state.review_generator is None:
        st.warning("请先在「文献搜索」页面处理论文数据")
        return
    
    generator = st.session_state.review_generator
    kg = generator.knowledge_graph
    
    stats = kg.get_statistics()
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("总节点数", stats['total_nodes'])
    
    with col2:
        st.metric("总边数", stats['total_edges'])
    
    with col3:
        st.metric("节点类型数", len(stats['node_types']))
    
    with col4:
        st.metric("关系类型数", len(stats['relation_types']))
    
    st.markdown("---")
    
    tab1, tab2, tab3 = st.tabs(["📊 统计信息", "🔍 实体查询", "📈 可视化"])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("节点类型分布")
            node_types = stats['node_types']
            if node_types:
                df = pd.DataFrame({
                    '类型': list(node_types.keys()),
                    '数量': list(node_types.values())
                })
                st.bar_chart(df.set_index('类型'))
            else:
                st.info("暂无节点数据")
        
        with col2:
            st.subheader("关系类型分布")
            relation_types = stats['relation_types']
            if relation_types:
                df = pd.DataFrame({
                    '关系': list(relation_types.keys()),
                    '数量': list(relation_types.values())
                })
                st.bar_chart(df.set_index('关系'))
            else:
                st.info("暂无关系数据")
    
    with tab2:
        node_types = ['all'] + list(stats['node_types'].keys())
        
        selected_type = st.selectbox("选择节点类型", node_types)
        
        if selected_type == 'all':
            result = kg.query()
        else:
            result = kg.query(node_type=selected_type)
        
        nodes = result.get('nodes', [])
        
        if nodes:
            st.write(f"找到 {len(nodes)} 个节点")
            
            display_nodes = []
            for node in nodes[:50]:
                attrs = node.get('attributes', {})
                display_nodes.append({
                    'ID': node.get('id'),
                    '文本': attrs.get('text', attrs.get('title', '')),
                    '类型': attrs.get('type', 'unknown'),
                    '置信度': attrs.get('confidence', '-')
                })
            
            st.dataframe(pd.DataFrame(display_nodes), use_container_width=True)
        else:
            st.info("未找到匹配的节点")
    
    with tab3:
        st.subheader("知识图谱可视化")
        
        output_dir = 'output'
        os.makedirs(output_dir, exist_ok=True)
        html_path = os.path.join(output_dir, 'knowledge_graph.html')
        
        if st.button("🎨 生成可视化", use_container_width=True):
            with st.spinner("正在生成可视化..."):
                kg.visualize(html_path)
                
                st.success(f"可视化已生成: {html_path}")
                
                if os.path.exists(html_path):
                    with open(html_path, 'r', encoding='utf-8') as f:
                        html_content = f.read()
                    
                    st.components.v1.html(html_content, height=600)


def render_data_analysis():
    """渲染数据分析页面"""
    st.title("📈 数据分析")
    st.markdown("分析研究热点、时间线和方法演变")
    
    st.markdown("---")
    
    if not st.session_state.papers:
        st.warning("请先在「文献搜索」页面加载论文数据")
        return
    
    papers = st.session_state.papers
    
    from src.visualization import ResearchVisualizer, DashboardGenerator
    
    visualizer = ResearchVisualizer()
    dashboard_gen = DashboardGenerator()
    
    tab1, tab2, tab3, tab4 = st.tabs(
        ["📅 研究时间线", "🔥 研究热点", "🔧 方法分析", "👥 作者分析"]
    )
    
    with tab1:
        st.subheader("研究时间线")
        
        timeline_data = visualizer.generate_timeline_data(papers)
        timeline = timeline_data['timeline']
        
        if timeline:
            chart_data = pd.DataFrame({
                '年份': timeline_data['years'],
                '论文数量': timeline_data['paper_counts']
            })
            
            st.bar_chart(chart_data.set_index('年份'))
            
            st.subheader("详细时间线")
            for item in timeline:
                with st.expander(f"{item['year']}年 ({item['paper_count']} 篇论文)"):
                    if item.get('key_topics'):
                        st.markdown(f"**关键主题**: {', '.join(item['key_topics'])}")
                    
                    for paper in item.get('papers', [])[:3]:
                        st.markdown(f"- {paper.get('title', 'Unknown')[:60]}...")
        else:
            st.info("无法生成时间线，检查论文的发表日期")
    
    with tab2:
        st.subheader("研究热点分析")
        
        kg = None
        if st.session_state.review_generator:
            kg = st.session_state.review_generator.knowledge_graph
        
        hotspot_data = visualizer.generate_hotspot_data(papers, kg, top_n=20)
        hot_topics = hotspot_data['hot_topics']
        
        if hot_topics:
            col1, col2 = st.columns([1, 1])
            
            with col1:
                chart_data = pd.DataFrame({
                    '主题': [t['topic'] for t in hot_topics[:15]],
                    '出现次数': [t['count'] for t in hot_topics[:15]]
                })
                st.bar_chart(chart_data.set_index('主题'))
            
            with col2:
                st.subheader("热点列表")
                for i, topic in enumerate(hot_topics[:15], 1):
                    st.markdown(f"{i}. **{topic['topic']}** ({topic['count']} 次)")
        
        wordcloud_data = visualizer.generate_word_cloud_data(papers)
        words = wordcloud_data.get('words', [])
        
        if words:
            st.subheader("高频词云")
            
            word_df = pd.DataFrame([
                {'word': w['word'], 'count': w['count']} 
                for w in words[:30]
            ])
            
            st.dataframe(word_df, use_container_width=True)
    
    with tab3:
        st.subheader("技术方法分析")
        
        method_data = visualizer.generate_method_evolution_data(papers)
        methods = method_data.get('methods', [])
        
        if methods:
            col1, col2 = st.columns([1, 1])
            
            with col1:
                method_counts = [
                    {'方法': m['method'], '提及次数': m['total_mentions']}
                    for m in methods[:10]
                ]
                df = pd.DataFrame(method_counts)
                st.bar_chart(df.set_index('方法'))
            
            with col2:
                st.subheader("方法演变趋势")
                for method in methods[:8]:
                    trend_icon = {
                        'rising': '📈',
                        'declining': '📉',
                        'stable': '📊'
                    }.get(method.get('trend'), '❓')
                    
                    st.markdown(
                        f"{trend_icon} **{method['method']}**: "
                        f"{method['total_mentions']} 次提及, "
                        f"首次: {method.get('first_mentioned', '未知')}, "
                        f"趋势: {method.get('trend', '未知')}"
                    )
        
        comparison_data = visualizer.generate_comparison_data(papers)
        table_data = comparison_data.get('table_data', [])
        
        if table_data:
            st.subheader("方法对比")
            df = pd.DataFrame(table_data)
            st.dataframe(df, use_container_width=True)
    
    with tab4:
        st.subheader("作者合作分析")
        
        author_data = visualizer.generate_author_collaboration_data(papers)
        top_authors = author_data.get('top_authors', [])
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.metric("总作者数", author_data.get('total_authors', 0))
        
        with col2:
            st.metric("合作关系数", author_data.get('total_collaborations', 0))
        
        if top_authors:
            st.subheader("高产作者")
            df = pd.DataFrame(top_authors)
            st.bar_chart(df.set_index('author'))


def render_generate_review():
    """渲染综述生成页面"""
    st.title("✍️ 生成综述")
    st.markdown("基于检索到的文献自动生成结构化综述报告")
    
    st.markdown("---")
    
    if st.session_state.review_generator is None:
        st.warning("请先在「文献搜索」页面处理论文数据")
        return
    
    generator = st.session_state.review_generator
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        topic = st.text_input(
            "研究主题 (可选)",
            placeholder="例如: Deep Learning for NLP, Transformer Architecture"
        )
    
    with col2:
        output_format = st.selectbox(
            "输出格式",
            ["markdown", "json"],
            index=0
        )
    
    if st.button("🚀 生成综述", type="primary", use_container_width=True):
        with st.spinner("正在生成文献综述..."):
            try:
                report = generator.generate_review(
                    topic=topic if topic else None
                )
                
                st.session_state.report = report
                
                st.success("综述生成完成！")
                
                st.rerun()
                
            except Exception as e:
                st.error(f"生成失败: {e}")
    
    if st.session_state.report:
        report = st.session_state.report
        
        st.markdown("---")
        st.subheader("📄 报告预览")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("报告标题", report.title)
        
        with col2:
            st.metric("分析论文数", f"{report.total_papers} 篇")
        
        with col3:
            st.metric("生成时间", report.generated_at.split()[0])
        
        tab1, tab2, tab3, tab4 = st.tabs(
            ["📋 报告摘要", "📝 完整内容", "💡 关键洞察", "📚 参考文献"]
        )
        
        with tab1:
            st.subheader("章节结构")
            for i, section in enumerate(report.sections, 1):
                st.markdown(f"{i}. **{section.get('title', '未命名')}**")
        
        with tab2:
            st.subheader("完整报告内容")
            
            md_content = report.to_markdown()
            st.markdown(md_content)
        
        with tab3:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.subheader("🎯 关键洞察")
                for i, insight in enumerate(report.key_insights, 1):
                    st.markdown(f"{i}. {insight}")
            
            with col2:
                st.subheader("❓ 研究空白")
                for i, gap in enumerate(report.research_gaps, 1):
                    st.markdown(f"{i}. {gap}")
            
            with col3:
                st.subheader("🚀 未来方向")
                for i, direction in enumerate(report.future_directions, 1):
                    st.markdown(f"{i}. {direction}")
        
        with tab4:
            st.subheader("参考文献")
            
            references = report.references
            if references:
                for i, ref in enumerate(references, 1):
                    with st.expander(f"[{i}] {ref.get('title', 'Unknown')[:60]}..."):
                        st.markdown(f"**作者**: {', '.join(ref.get('authors', ['未知']))}")
                        st.markdown(f"**发表年份**: {ref.get('published', '未知')[:4] if ref.get('published') else '未知'}")
                        st.markdown(f"**来源**: {ref.get('source', '未知')}")
                        
                        links = ref.get('links', [])
                        if links:
                            st.markdown(f"**链接**: {links[0]}")
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("📥 下载 Markdown", use_container_width=True):
                os.makedirs('output', exist_ok=True)
                filepath = os.path.join('output', 'literature_review.md')
                report.save(filepath)
                
                st.success(f"已保存到: {filepath}")
        
        with col2:
            if st.button("📥 下载 JSON", use_container_width=True):
                os.makedirs('output', exist_ok=True)
                filepath = os.path.join('output', 'literature_review.json')
                report.save(filepath)
                
                st.success(f"已保存到: {filepath}")


def render_settings():
    """渲染系统设置页面"""
    st.title("⚙️ 系统设置")
    st.markdown("配置系统参数")
    
    st.markdown("---")
    
    config = st.session_state.system_config
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["🔍 爬虫设置", "🧠 知识图谱", "📊 RAG 设置", "🤖 LLM 设置", "📤 输出设置"]
    )
    
    with tab1:
        st.subheader("爬虫设置")
        
        col1, col2 = st.columns(2)
        
        with col1:
            config.crawler.delay = st.slider(
                "请求延迟 (秒)",
                min_value=0.5, max_value=5.0, value=config.crawler.delay,
                help="每次请求之间的延迟，防止被封禁"
            )
            
            config.crawler.max_retries = st.number_input(
                "最大重试次数",
                min_value=1, max_value=10, value=config.crawler.max_retries
            )
        
        with col2:
            config.crawler.max_results = st.number_input(
                "默认最大结果数",
                min_value=5, max_value=100, value=config.crawler.max_results
            )
            
            config.crawler.pubmed_api_key = st.text_input(
                "PubMed API Key (可选)",
                type="password",
                help="可选的 PubMed API Key，用于更高的请求限额"
            )
    
    with tab2:
        st.subheader("知识图谱设置")
        
        st.write("实体类型配置:")
        entity_types = st.multiselect(
            "要抽取的实体类型",
            ['research_topic', 'method', 'dataset', 'author', 'institution', 'concept'],
            default=config.knowledge_graph.entity_types
        )
        config.knowledge_graph.entity_types = entity_types
    
    with tab3:
        st.subheader("RAG 设置")
        
        col1, col2 = st.columns(2)
        
        with col1:
            config.rag.chunk_size = st.slider(
                "文本块大小",
                min_value=100, max_value=2000, value=config.rag.chunk_size,
                step=50
            )
            
            config.rag.chunk_overlap = st.slider(
                "文本块重叠",
                min_value=0, max_value=500, value=config.rag.chunk_overlap,
                step=25
            )
        
        with col2:
            config.rag.embedding_model = st.selectbox(
                "嵌入模型",
                ['all-MiniLM-L6-v2', 'all-mpnet-base-v2', 'paraphrase-MiniLM-L6-v2'],
                index=0 if config.rag.embedding_model == 'all-MiniLM-L6-v2' else 1
            )
            
            config.rag.top_k = st.number_input(
                "检索结果数量",
                min_value=1, max_value=20, value=config.rag.top_k
            )
    
    with tab4:
        st.subheader("LLM 设置")
        
        config.llm.model_type = st.selectbox(
            "模型类型",
            ['simple', 'huggingface'],
            index=0 if config.llm.model_type == 'simple' else 1,
            help="'simple' 使用模板模式，'huggingface' 使用真实模型"
        )
        
        if config.llm.model_type == 'huggingface':
            config.llm.model_name = st.text_input(
                "模型名称/路径",
                value=config.llm.model_name
            )
            
            config.llm.device = st.selectbox(
                "设备",
                ['cpu', 'cuda', 'auto'],
                index=0 if config.llm.device == 'cpu' else 1
            )
            
            col1, col2 = st.columns(2)
            
            with col1:
                config.llm.load_in_8bit = st.checkbox(
                    "8位量化", value=config.llm.load_in_8bit
                )
            
            with col2:
                config.llm.load_in_4bit = st.checkbox(
                    "4位量化", value=config.llm.load_in_4bit
                )
        
        config.llm.max_new_tokens = st.slider(
            "最大生成 tokens",
            min_value=128, max_value=4096, value=config.llm.max_new_tokens,
            step=128
        )
        
        config.llm.temperature = st.slider(
            "温度 (Temperature)",
            min_value=0.0, max_value=2.0, value=config.llm.temperature,
            step=0.1,
            help="较低的值使输出更确定，较高的值使输出更随机"
        )
        
        config.llm.top_p = st.slider(
            "Top P",
            min_value=0.0, max_value=1.0, value=config.llm.top_p,
            step=0.05,
            help="核采样参数，控制词汇选择的多样性"
        )
    
    with tab5:
        st.subheader("输出设置")
        
        config.output.output_dir = st.text_input(
            "输出目录",
            value=config.output.output_dir
        )
        
        config.output.report_format = st.selectbox(
            "默认报告格式",
            ['markdown', 'json'],
            index=0 if config.output.report_format == 'markdown' else 1
        )
        
        config.output.include_visualization = st.checkbox(
            "包含可视化",
            value=config.output.include_visualization
        )
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("💾 保存配置", use_container_width=True):
            from src.config import save_config
            os.makedirs('output', exist_ok=True)
            save_config(config, 'output/config.json')
            st.success("配置已保存到 output/config.json")
    
    with col2:
        if st.button("📂 加载配置", use_container_width=True):
            if os.path.exists('output/config.json'):
                from src.config import load_config
                st.session_state.system_config = load_config('output/config.json')
                st.success("配置已从 output/config.json 加载")
                st.rerun()
            else:
                st.warning("未找到保存的配置文件")
    
    with col3:
        if st.button("🔄 恢复默认", use_container_width=True):
            from src.config import SystemConfig
            st.session_state.system_config = SystemConfig()
            st.success("已恢复默认配置")
            st.rerun()


def main():
    """主函数"""
    init_session_state()
    
    page = render_sidebar()
    
    if page == "🏠 主页":
        render_home()
    elif page == "🔍 文献搜索":
        render_paper_search()
    elif page == "📊 知识图谱":
        render_knowledge_graph()
    elif page == "📈 数据分析":
        render_data_analysis()
    elif page == "✍️ 生成综述":
        render_generate_review()
    elif page == "⚙️ 系统设置":
        render_settings()


if __name__ == '__main__':
    main()
