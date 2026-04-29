#!/usr/bin/env python3
"""
示例脚本 - 展示智能文献综述系统的使用方法
"""

import os
import sys
from pathlib import Path
from dataclasses import asdict

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.config import (
    SystemConfig,
    get_default_config,
    get_template_manager,
    load_config
)
from src.crawler import DocumentLoader
from src.knowledge_graph import KnowledgeGraphBuilder
from src.rag import RAGEngine
from src.llm import LLMService
from src.review_generator import ReviewGenerator
from src.utils import setup_logger, get_logger


def print_header(title):
    """打印标题"""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def example_basic_usage():
    """示例1: 基本使用流程"""
    print_header("示例1: 基本使用流程")
    
    config = get_default_config()
    config.crawler.max_results = 5
    config.output.output_dir = 'output/example1'
    
    print("\n1. 创建 ReviewGenerator 实例...")
    review_generator = ReviewGenerator(
        config={
            'rag': asdict(config.rag),
            'knowledge_graph': asdict(config.knowledge_graph),
            'llm': asdict(config.llm),
            'analyzer': asdict(config.analyzer)
        },
        domain_template=config.get_domain_template()
    )
    
    print("\n2. 准备模拟论文数据...")
    papers = [
        {
            'id': 'test1',
            'title': 'Deep Learning for Natural Language Processing: A Survey',
            'summary': 'This paper provides a comprehensive survey of deep learning methods for natural language processing. We cover neural networks, transformers, attention mechanisms, and their applications in various NLP tasks such as text classification, machine translation, question answering, and text generation. The survey also discusses challenges and future directions in the field.',
            'authors': ['John Smith', 'Jane Doe'],
            'published': '2023-01-15',
            'categories': ['cs.CL', 'cs.AI'],
            'source': 'arxiv'
        },
        {
            'id': 'test2',
            'title': 'Attention Is All You Need',
            'summary': 'We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. Experiments on two machine translation tasks show these models to be superior in quality while being more parallelizable and requiring significantly less time to train. The Transformer generalizes well to other tasks by applying it successfully to English constituency parsing both with large and limited training data.',
            'authors': ['Ashish Vaswani', 'Noam Shazeer', 'Niki Parmar'],
            'published': '2017-06-12',
            'categories': ['cs.CL'],
            'source': 'arxiv'
        },
        {
            'id': 'test3',
            'title': 'BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding',
            'summary': 'We introduce a new language representation model called BERT, which stands for Bidirectional Encoder Representations from Transformers. Unlike recent language representation models, BERT is designed to pre-train deep bidirectional representations from unlabeled text by jointly conditioning on both left and right context in all layers. As a result, the pre-trained BERT model can be fine-tuned with just one additional output layer to create state-of-the-art models for a wide range of tasks without substantial task-specific architecture modifications.',
            'authors': ['Jacob Devlin', 'Ming-Wei Chang', 'Kenton Lee', 'Kristina Toutanova'],
            'published': '2018-10-11',
            'categories': ['cs.CL'],
            'source': 'arxiv'
        },
        {
            'id': 'test4',
            'title': 'Language Models are Few-Shot Learners',
            'summary': 'We demonstrate that scaling up language models greatly improves task-agnostic, few-shot performance, sometimes even reaching competitiveness with prior state-of-the-art fine-tuning approaches. Specifically, we train GPT-3, an autoregressive language model with 175 billion parameters, 10x more than any previous non-sparse language model, and test its performance in the few-shot setting. For all tasks, GPT-3 is applied without any gradient updates or fine-tuning, with tasks and few-shot demonstrations specified purely via text interaction with the model.',
            'authors': ['Tom B. Brown', 'Benjamin Mann', 'Nick Ryder'],
            'published': '2020-05-28',
            'categories': ['cs.CL', 'cs.LG'],
            'source': 'arxiv'
        },
        {
            'id': 'test5',
            'title': 'Improving Language Understanding by Generative Pre-Training',
            'summary': 'We demonstrate that large gains on these tasks can be realized by generative pre-training of a language model on a diverse corpus of unlabeled text, followed by discriminative fine-tuning on each specific task. In contrast to previous approaches, we make use of task-aware input transformations during fine-tuning to achieve effective transfer while requiring minimal changes to the model architecture.',
            'authors': ['Alec Radford', 'Karthik Narasimhan', 'Tim Salimans', 'Ilya Sutskever'],
            'published': '2018-06-11',
            'categories': ['cs.CL', 'cs.LG'],
            'source': 'arxiv'
        }
    ]
    
    print(f"   准备了 {len(papers)} 篇模拟论文")
    
    print("\n3. 加载论文数据（构建 RAG 索引和知识图谱）...")
    review_generator.load_papers(papers)
    
    print("\n4. 获取知识图谱统计信息...")
    kg_stats = review_generator.get_knowledge_graph_statistics()
    print(f"   总节点数: {kg_stats['total_nodes']}")
    print(f"   总边数: {kg_stats['total_edges']}")
    print(f"   节点类型: {kg_stats['node_types']}")
    
    print("\n5. 获取 RAG 统计信息...")
    rag_stats = review_generator.get_rag_statistics()
    print(f"   总文档数: {rag_stats['total_documents']}")
    print(f"   文本块数: {rag_stats['total_chunks']}")
    print(f"   嵌入维度: {rag_stats['embedding_dimension']}")
    
    print("\n6. 生成文献综述...")
    report = review_generator.generate_review(topic="Transformer Architecture for Natural Language Processing")
    
    print("\n7. 报告摘要:")
    print(f"   报告标题: {report.title}")
    print(f"   生成时间: {report.generated_at}")
    print(f"   分析论文数: {report.total_papers}")
    print(f"   章节数: {len(report.sections)}")
    
    print("\n   报告章节:")
    for i, section in enumerate(report.sections, 1):
        print(f"   {i}. {section['title']}")
    
    print("\n   关键洞察:")
    for i, insight in enumerate(report.key_insights[:5], 1):
        print(f"   {i}. {insight}")
    
    print("\n   研究空白:")
    for i, gap in enumerate(report.research_gaps[:5], 1):
        print(f"   {i}. {gap}")
    
    print("\n   未来方向:")
    for i, direction in enumerate(report.future_directions[:5], 1):
        print(f"   {i}. {direction}")
    
    print("\n8. 保存结果...")
    output_dir = config.output.output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    report.save(os.path.join(output_dir, 'literature_review.md'))
    report.save(os.path.join(output_dir, 'literature_review.json'))
    
    review_generator.visualize_knowledge_graph(os.path.join(output_dir, 'knowledge_graph.html'))
    review_generator.save_data(os.path.join(output_dir, 'data'))
    
    print(f"\n   报告已保存到: {output_dir}")
    print("   - literature_review.md: Markdown 格式报告")
    print("   - literature_review.json: JSON 格式报告")
    print("   - knowledge_graph.html: 知识图谱可视化")
    print("   - data/: 完整数据")
    
    print("\n示例1完成！")


def example_knowledge_graph():
    """示例2: 知识图谱构建与查询"""
    print_header("示例2: 知识图谱构建与查询")
    
    print("\n1. 创建知识图谱构建器...")
    config = get_default_config()
    kg_builder = KnowledgeGraphBuilder(config.knowledge_graph)
    
    print("\n2. 添加论文到知识图谱...")
    papers = [
        {
            'id': 'paper1',
            'title': 'Deep Learning for Natural Language Processing',
            'summary': 'This paper uses neural networks and transformers for NLP tasks. The transformer architecture uses attention mechanisms effectively. We compare CNN, RNN, and LSTM approaches for text classification.',
            'authors': ['Alice Chen', 'Bob Wang'],
            'published': '2023-01-01',
            'categories': ['cs.CL', 'cs.AI'],
            'source': 'arxiv'
        },
        {
            'id': 'paper2',
            'title': 'Attention Mechanisms in Machine Learning',
            'summary': 'Attention mechanisms have revolutionized deep learning. This paper proposes a novel attention approach that improves upon transformer models. We evaluate our method on ImageNet and COCO datasets.',
            'authors': ['Carol Liu', 'David Zhang'],
            'published': '2022-06-01',
            'categories': ['cs.LG', 'cs.CL'],
            'source': 'arxiv'
        },
        {
            'id': 'paper3',
            'title': 'BERT for Sentiment Analysis',
            'summary': 'We apply BERT to sentiment analysis tasks, achieving state-of-the-art results on the GLUE benchmark. Our approach combines BERT with attention mechanisms for better performance.',
            'authors': ['Eve Zhao', 'Frank Li'],
            'published': '2021-03-01',
            'categories': ['cs.CL'],
            'source': 'arxiv'
        }
    ]
    
    kg_builder.add_multiple_papers(papers)
    
    print("\n3. 知识图谱统计...")
    stats = kg_builder.get_statistics()
    print(f"   总节点数: {stats['total_nodes']}")
    print(f"   总边数: {stats['total_edges']}")
    print(f"   节点类型: {stats['node_types']}")
    print(f"   关系类型: {stats['relation_types']}")
    
    print("\n4. 查询知识图谱 - 方法实体...")
    result = kg_builder.query(node_type='method')
    print(f"\n   找到 {len(result['nodes'])} 个方法实体:")
    for node in result['nodes']:
        print(f"   - {node['attributes'].get('text', node['id'])} (置信度: {node['attributes'].get('confidence', 'N/A')})")
    
    print("\n5. 查询知识图谱 - 论文实体...")
    result = kg_builder.query(node_type='paper')
    print(f"\n   找到 {len(result['nodes'])} 个论文节点:")
    for node in result['nodes']:
        title = node['attributes'].get('title', 'Unknown')
        authors = node['attributes'].get('authors', [])
        print(f"   - {title[:50]}... (作者: {', '.join(authors[:2])})")
    
    print("\n6. 可视化知识图谱...")
    output_dir = 'output/example2'
    os.makedirs(output_dir, exist_ok=True)
    kg_builder.visualize(os.path.join(output_dir, 'knowledge_graph.html'))
    print(f"   知识图谱已保存到: {output_dir}/knowledge_graph.html")
    
    print("\n示例2完成！")


def example_rag_engine():
    """示例3: RAG 检索增强生成"""
    print_header("示例3: RAG 检索增强生成")
    
    print("\n1. 创建 RAG 引擎...")
    config = get_default_config()
    rag_engine = RAGEngine(config.rag)
    
    print("\n2. 添加文档...")
    documents = [
        {
            'id': 'doc1',
            'title': 'Deep Learning Fundamentals',
            'text': 'Deep learning is a subset of machine learning based on artificial neural networks with representation learning. Learning can be supervised, semi-supervised or unsupervised. Deep learning architectures such as deep neural networks, deep belief networks, recurrent neural networks and convolutional neural networks have been applied to fields including computer vision, speech recognition, natural language processing, audio recognition, social network filtering, machine translation, bioinformatics, drug design, medical image analysis, material inspection and board game programs.',
            'authors': ['Author A'],
            'categories': ['cs.LG']
        },
        {
            'id': 'doc2',
            'title': 'Transformer Architecture',
            'text': 'The Transformer is a deep learning model introduced in 2017, used primarily in the field of natural language processing. Like recurrent neural networks, Transformers are designed to handle sequential data, such as natural language, for tasks such as translation and text summarization. However, unlike RNNs, Transformers do not require that the sequential data be processed in order. The attention mechanism provides context for any position in the input sequence.',
            'authors': ['Author B'],
            'categories': ['cs.CL']
        },
        {
            'id': 'doc3',
            'title': 'Attention Mechanism',
            'text': 'In the context of neural networks, attention is a technique that mimics cognitive attention. The effect enhances some parts of the input data while diminishing other parts — the motivation being that the network should focus on the important parts of the data. The allocation of weights is usually dynamic, i.e., the weights change according to the context, unlike in the case of static weights such as those in convolutions. Attention mechanisms are used in various domains including computer vision, natural language processing, and speech.',
            'authors': ['Author C'],
            'categories': ['cs.LG', 'cs.CL']
        },
        {
            'id': 'doc4',
            'title': 'BERT and Pre-training',
            'text': 'BERT (Bidirectional Encoder Representations from Transformers) is a transformer-based machine learning technique for natural language processing pre-training. BERT was developed and published in 2018 by researchers at Google. BERT was created as a way to pre-train deep bidirectional representations from unlabeled text by jointly conditioning on both left and right context in all layers. This allows the pre-trained BERT model to be fine-tuned with just one additional output layer to create state-of-the-art models for a wide range of tasks.',
            'authors': ['Author D'],
            'categories': ['cs.CL', 'cs.LG']
        }
    ]
    
    rag_engine.add_documents(documents)
    
    print("\n3. RAG 统计...")
    stats = rag_engine.get_statistics()
    print(f"   文档总数: {stats['total_documents']}")
    print(f"   文本块数: {stats['total_chunks']}")
    print(f"   嵌入维度: {stats['embedding_dimension']}")
    print(f"   语义权重: {stats['semantic_weight']}")
    print(f"   关键词权重: {stats['keyword_weight']}")
    
    print("\n4. 执行检索查询...")
    queries = [
        "What is deep learning?",
        "How does the transformer architecture work?",
        "Explain attention mechanism",
        "What is BERT used for?"
    ]
    
    for query in queries:
        print(f"\n   查询: {query}")
        results = rag_engine.retrieve(query, top_k=3)
        
        if results:
            for i, result in enumerate(results, 1):
                doc = result.document
                title = doc.get('title', 'Unknown')
                text_preview = doc.get('text', '')[:100]
                print(f"     {i}. {title} (分数: {result.score:.4f}, 方法: {result.retrieval_method})")
                print(f"        预览: {text_preview}...")
        else:
            print("     未找到相关结果")
    
    print("\n5. 检索并格式化上下文用于生成...")
    context, sources = rag_engine.retrieve_for_generation(
        "What are the key concepts in deep learning?",
        top_k=2
    )
    print(f"\n   生成的上下文长度: {len(context)} 字符")
    print(f"   来源文档数: {len(sources)}")
    print(f"\n   上下文预览:\n{context[:500]}...")
    
    print("\n6. 保存 RAG 数据...")
    output_dir = 'output/example3'
    os.makedirs(output_dir, exist_ok=True)
    rag_engine.save(os.path.join(output_dir, 'rag_data'))
    print(f"   RAG 数据已保存到: {output_dir}/rag_data")
    
    print("\n示例3完成！")


def example_llm_service():
    """示例4: 大模型服务使用"""
    print_header("示例4: 大模型服务使用")
    
    print("\n1. 创建 LLM 服务...")
    config = get_default_config()
    llm_service = LLMService(config.llm)
    
    print(f"   使用的提供者: {type(llm_service.get_provider()).__name__}")
    
    sample_text = """
    Deep learning has revolutionized the field of artificial intelligence, enabling breakthroughs in computer vision, natural language processing, and speech recognition. Unlike traditional machine learning algorithms that require manual feature engineering, deep learning models automatically learn hierarchical representations of data through multiple layers of neural networks. The transformer architecture, introduced in 2017, has become the foundation of modern NLP systems, enabling models like BERT, GPT, and their variants to achieve state-of-the-art performance on a wide range of tasks. These models are pre-trained on large amounts of unlabeled data and then fine-tuned for specific downstream tasks, a paradigm that has proven highly effective.
    """
    
    print("\n2. 测试文本摘要...")
    result = llm_service.generate(
        f"请对以下文本进行摘要，限制在 100 字以内:\n\n{sample_text}\n\n摘要:"
    )
    
    if result.success:
        print(f"\n   摘要结果:\n   {result.text}")
        print(f"   模型: {result.model}")
    else:
        print(f"   生成失败: {result.error}")
    
    print("\n3. 测试关键要点提取...")
    result = llm_service.generate(
        f"请从以下文本中提取 3-5 个关键要点，每个要点用一句话概括:\n\n{sample_text}\n\n关键要点:\n1."
    )
    
    if result.success:
        print(f"\n   关键要点:")
        lines = result.text.strip().split('\n')
        for i, line in enumerate(lines[:5], 1):
            if line.strip():
                print(f"   {i}. {line.strip()}")
    
    print("\n4. 测试问答...")
    question = "What is the transformer architecture?"
    result = llm_service.generate(
        f"请基于以下上下文回答问题。如果上下文不相关或没有答案，请说明。\n\n上下文:\n{sample_text}\n\n问题: {question}\n\n回答:"
    )
    
    if result.success:
        print(f"\n   问题: {question}")
        print(f"   回答: {result.text}")
    
    print("\n示例4完成！")


def main():
    """运行示例"""
    print_banner = """
╔═══════════════════════════════════════════════════════════════╗
║                    智能文献综述系统示例演示                       ║
║    Intelligent Literature Review System Examples              ║
╚═══════════════════════════════════════════════════════════════╝
"""
    print(print_banner)
    
    print("可用示例:")
    print("  1. 基本使用流程 (模拟数据 -> 生成综述)")
    print("  2. 知识图谱构建与查询")
    print("  3. RAG 检索增强生成")
    print("  4. 大模型服务使用")
    print("  0. 运行所有示例")
    
    choice = input("\n请选择要运行的示例 (0-4): ").strip()
    
    if choice == '1':
        example_basic_usage()
    elif choice == '2':
        example_knowledge_graph()
    elif choice == '3':
        example_rag_engine()
    elif choice == '4':
        example_llm_service()
    elif choice == '0':
        example_basic_usage()
        example_knowledge_graph()
        example_rag_engine()
        example_llm_service()
    else:
        print("无效选择，运行基本使用流程示例...")
        example_basic_usage()
    
    print("\n" + "=" * 70)
    print("所有示例完成！")
    print("=" * 70)


if __name__ == '__main__':
    main()
