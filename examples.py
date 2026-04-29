#!/usr/bin/env python3
"""
示例脚本 - 展示智能文献综述系统的使用方法
"""

import os
import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src import (
    SystemConfig,
    DocumentLoader,
    KnowledgeGraphBuilder,
    RAGEngine,
    LLMService,
    ReviewGenerator,
    load_config
)


def example_basic_usage():
    """示例1: 基本使用流程"""
    print("=" * 70)
    print("示例1: 基本使用流程")
    print("=" * 70)
    
    config = SystemConfig()
    config.crawler.max_results = 10
    config.output.output_dir = 'output/example1'
    
    print("\n1. 创建系统实例...")
    from main import LiteratureReviewSystem
    system = LiteratureReviewSystem(config)
    
    print("\n2. 搜索论文...")
    papers = system.search_papers(
        query="machine learning deep learning",
        max_results=5
    )
    
    if not papers:
        print("没有找到论文，使用模拟数据...")
        papers = [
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
                'authors': ['Ashish Vaswani', 'Noam Shazeer', 'Niki Parmar'],
                'published': '2017-06-12',
                'categories': ['cs.CL'],
                'source': 'arxiv'
            },
            {
                'id': 'test3',
                'title': 'BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding',
                'summary': 'We introduce a new language representation model called BERT, which stands for Bidirectional Encoder Representations from Transformers. BERT is designed to pre-train deep bidirectional representations from unlabeled text.',
                'authors': ['Jacob Devlin', 'Ming-Wei Chang', 'Kenton Lee', 'Kristina Toutanova'],
                'published': '2018-10-11',
                'categories': ['cs.CL'],
                'source': 'arxiv'
            }
        ]
        system.papers = papers
    
    print(f"\n找到 {len(papers)} 篇论文")
    for i, paper in enumerate(papers, 1):
        print(f"  {i}. {paper.get('title', 'Unknown')[:60]}...")
    
    print("\n3. 处理论文数据...")
    system.process_papers()
    
    print("\n4. 生成文献综述...")
    report = system.generate_review(topic="Deep Learning for NLP")
    
    print("\n5. 保存结果...")
    os.makedirs(config.output.output_dir, exist_ok=True)
    system.save_report(report)
    system.save_all_data(os.path.join(config.output.output_dir, 'data'))
    
    print(f"\n结果已保存到: {config.output.output_dir}")
    print("\n示例1完成！")


def example_knowledge_graph():
    """示例2: 知识图谱构建与查询"""
    print("\n" + "=" * 70)
    print("示例2: 知识图谱构建与查询")
    print("=" * 70)
    
    print("\n1. 创建知识图谱构建器...")
    kg_builder = KnowledgeGraphBuilder()
    
    print("\n2. 添加论文到知识图谱...")
    papers = [
        {
            'id': 'paper1',
            'title': 'Deep Learning for Natural Language Processing',
            'summary': 'This paper uses neural networks and transformers for NLP tasks. The transformer architecture uses attention mechanisms effectively.',
            'authors': ['Alice Chen', 'Bob Wang'],
            'published': '2023-01-01',
            'categories': ['cs.CL', 'cs.AI'],
            'source': 'arxiv'
        },
        {
            'id': 'paper2',
            'title': 'Attention Mechanisms in Machine Learning',
            'summary': 'Attention mechanisms have revolutionized deep learning. This paper proposes a novel attention approach that improves upon transformer models.',
            'authors': ['Carol Liu', 'David Zhang'],
            'published': '2022-06-01',
            'categories': ['cs.LG', 'cs.CL'],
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
    
    print("\n4. 查询知识图谱...")
    result = kg_builder.query(node_type='method')
    print(f"\n   找到 {len(result['nodes'])} 个方法实体:")
    for node in result['nodes']:
        print(f"   - {node['attributes'].get('text', node['id'])}")
    
    print("\n5. 可视化知识图谱...")
    output_dir = 'output/example2'
    os.makedirs(output_dir, exist_ok=True)
    kg_builder.visualize(os.path.join(output_dir, 'knowledge_graph.html'))
    
    print("\n示例2完成！")


def example_rag_engine():
    """示例3: RAG 检索增强生成"""
    print("\n" + "=" * 70)
    print("示例3: RAG 检索增强生成")
    print("=" * 70)
    
    print("\n1. 创建 RAG 引擎...")
    rag_engine = RAGEngine()
    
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
        }
    ]
    
    rag_engine.add_documents(documents)
    
    print("\n3. RAG 统计...")
    stats = rag_engine.get_statistics()
    print(f"   文档总数: {stats['total_documents']}")
    print(f"   文本块数: {stats['total_chunks']}")
    print(f"   嵌入维度: {stats['embedding_dimension']}")
    
    print("\n4. 执行检索查询...")
    queries = [
        "What is deep learning?",
        "How does the transformer architecture work?",
        "Explain attention mechanism"
    ]
    
    for query in queries:
        print(f"\n   查询: {query}")
        results = rag_engine.retrieve(query, top_k=3)
        
        if results:
            for i, (doc, score) in enumerate(results, 1):
                title = doc.get('title', 'Unknown')
                text_preview = doc.get('text', '')[:100]
                print(f"     {i}. {title} (分数: {score:.4f})")
                print(f"        预览: {text_preview}...")
        else:
            print("     未找到相关结果")
    
    print("\n5. 检索并格式化上下文...")
    context, sources = rag_engine.retrieve_for_generation(
        "What are the key concepts in deep learning?",
        top_k=2
    )
    print(f"\n   生成的上下文长度: {len(context)} 字符")
    print(f"   来源文档数: {len(sources)}")
    
    print("\n6. 保存 RAG 数据...")
    output_dir = 'output/example3'
    os.makedirs(output_dir, exist_ok=True)
    rag_engine.save(os.path.join(output_dir, 'rag_data'))
    
    print("\n示例3完成！")


def example_llm_service():
    """示例4: 大模型服务使用"""
    print("\n" + "=" * 70)
    print("示例4: 大模型服务使用")
    print("=" * 70)
    
    print("\n1. 创建 LLM 服务 (使用简单模板模式)...")
    llm_service = LLMService({'model_type': 'simple'})
    
    print("\n2. 测试文本摘要...")
    sample_text = """
    Deep learning has revolutionized the field of artificial intelligence, enabling breakthroughs in computer vision, natural language processing, and speech recognition. Unlike traditional machine learning algorithms that require manual feature engineering, deep learning models automatically learn hierarchical representations of data through multiple layers of neural networks. The transformer architecture, introduced in 2017, has become the foundation of modern NLP systems, enabling models like BERT, GPT, and their variants to achieve state-of-the-art performance on a wide range of tasks. These models are pre-trained on large amounts of unlabeled data and then fine-tuned for specific downstream tasks, a paradigm that has proven highly effective.
    """
    
    summary = llm_service.summarize(sample_text, max_length=150)
    print(f"\n   摘要:\n   {summary}")
    
    print("\n3. 测试关键要点提取...")
    key_points = llm_service.extract_key_points(sample_text)
    print(f"\n   关键要点:")
    for i, point in enumerate(key_points, 1):
        print(f"   {i}. {point}")
    
    print("\n4. 测试问答...")
    answer = llm_service.answer_question(
        "What is the transformer architecture?",
        context=sample_text
    )
    print(f"\n   回答: {answer}")
    
    print("\n示例4完成！")


def example_complete_workflow():
    """示例5: 完整工作流演示"""
    print("\n" + "=" * 70)
    print("示例5: 完整工作流演示")
    print("=" * 70)
    
    print("\n1. 准备模拟数据...")
    papers = [
        {
            'id': 'survey_2023',
            'title': 'A Comprehensive Survey on Deep Learning for Natural Language Processing',
            'summary': 'This survey provides a comprehensive overview of deep learning techniques applied to natural language processing. We cover the evolution from word embeddings (Word2Vec, GloVe) to contextual embeddings (ELMo, BERT, GPT), and discuss various architectures including CNNs, RNNs, LSTMs, GRUs, and Transformers. The survey also examines applications in text classification, machine translation, question answering, and text generation. We analyze current challenges and future directions in the field.',
            'authors': ['Researcher A', 'Researcher B'],
            'published': '2023-03-15',
            'categories': ['cs.CL', 'cs.LG'],
            'source': 'arxiv'
        },
        {
            'id': 'transformer_2017',
            'title': 'Attention Is All You Need',
            'summary': 'We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. Experiments on two machine translation tasks show these models to be superior in quality while being more parallelizable and requiring significantly less time to train. The Transformer generalizes well to other tasks by applying it successfully to English constituency parsing both with large and limited training data.',
            'authors': ['Ashish Vaswani', 'Noam Shazeer', 'Niki Parmar', 'Jakob Uszkoreit', 'Llion Jones', 'Aidan N. Gomez', 'Lukasz Kaiser', 'Illia Polosukhin'],
            'published': '2017-06-12',
            'categories': ['cs.CL'],
            'source': 'arxiv'
        },
        {
            'id': 'bert_2018',
            'title': 'BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding',
            'summary': 'We introduce a new language representation model called BERT, which stands for Bidirectional Encoder Representations from Transformers. Unlike recent language representation models, BERT is designed to pre-train deep bidirectional representations from unlabeled text by jointly conditioning on both left and right context in all layers. As a result, the pre-trained BERT model can be fine-tuned with just one additional output layer to create state-of-the-art models for a wide range of tasks without substantial task-specific architecture modifications.',
            'authors': ['Jacob Devlin', 'Ming-Wei Chang', 'Kenton Lee', 'Kristina Toutanova'],
            'published': '2018-10-11',
            'categories': ['cs.CL'],
            'source': 'arxiv'
        },
        {
            'id': 'gpt_2018',
            'title': 'Improving Language Understanding by Generative Pre-Training',
            'summary': 'We demonstrate that large gains on these tasks can be realized by generative pre-training of a language model on a diverse corpus of unlabeled text, followed by discriminative fine-tuning on each specific task. In contrast to previous approaches, we make use of task-aware input transformations during fine-tuning to achieve effective transfer while requiring minimal changes to the model architecture. We present a universal sequence representation that works well across tasks with different input structures.',
            'authors': ['Alec Radford', 'Karthik Narasimhan', 'Tim Salimans', 'Ilya Sutskever'],
            'published': '2018-06-11',
            'categories': ['cs.CL', 'cs.LG'],
            'source': 'arxiv'
        },
        {
            'id': 'gpt3_2020',
            'title': 'Language Models are Few-Shot Learners',
            'summary': 'We demonstrate that scaling up language models greatly improves task-agnostic, few-shot performance, sometimes even reaching competitiveness with prior state-of-the-art fine-tuning approaches. Specifically, we train GPT-3, an autoregressive language model with 175 billion parameters, 10x more than any previous non-sparse language model, and test its performance in the few-shot setting. For all tasks, GPT-3 is applied without any gradient updates or fine-tuning, with tasks and few-shot demonstrations specified purely via text interaction with the model.',
            'authors': ['Tom B. Brown', 'Benjamin Mann', 'Nick Ryder', 'Melanie Subbiah', 'Jared Kaplan', 'Prafulla Dhariwal', 'Arvind Neelakantan', 'Pranav Shyam', 'Girish Sastry', 'Amanda Askell', 'Sandhini Agarwal', 'Ariel Herbert-Voss', 'Gretchen Krueger', 'Tom Henighan', 'Rewon Child', 'Aditya Ramesh', 'Daniel M. Ziegler', 'Jeffrey Wu', 'Clemens Winter', 'Christopher Hesse', 'Mark Chen', 'Eric Sigler', 'Mateusz Litwin', 'Scott Gray', 'Benjamin Chess', 'Jack Clark', 'Christopher Berner', 'Sam McCandlish', 'Alec Radford', 'Ilya Sutskever', 'Dario Amodei'],
            'published': '2020-05-28',
            'categories': ['cs.CL', 'cs.LG'],
            'source': 'arxiv'
        }
    ]
    
    print(f"   准备了 {len(papers)} 篇模拟论文")
    
    print("\n2. 创建综述生成器...")
    review_generator = ReviewGenerator()
    
    print("\n3. 加载论文数据...")
    review_generator.load_papers(papers)
    
    print("\n4. 生成文献综述...")
    report = review_generator.generate_review(
        topic="Deep Learning and Transformer Architecture for NLP"
    )
    
    print("\n5. 输出报告摘要...")
    print(f"\n   报告标题: {report.title}")
    print(f"   生成时间: {report.generated_at}")
    print(f"   分析论文数: {report.total_papers}")
    print(f"   章节数: {len(report.sections)}")
    
    print("\n   报告章节:")
    for i, section in enumerate(report.sections, 1):
        print(f"   {i}. {section['title']}")
    
    print("\n   关键洞察:")
    for i, insight in enumerate(report.key_insights, 1):
        print(f"   {i}. {insight}")
    
    print("\n   研究空白:")
    for i, gap in enumerate(report.research_gaps, 1):
        print(f"   {i}. {gap}")
    
    print("\n   未来方向:")
    for i, direction in enumerate(report.future_directions, 1):
        print(f"   {i}. {direction}")
    
    print("\n6. 保存报告...")
    output_dir = 'output/example5'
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
    
    print("\n示例5完成！")


def main():
    """运行所有示例"""
    print_banner = """
╔═══════════════════════════════════════════════════════════════╗
║                    智能文献综述系统示例演示                       ║
║    Intelligent Literature Review System Examples              ║
╚═══════════════════════════════════════════════════════════════╝
"""
    print(print_banner)
    
    print("可用示例:")
    print("  1. 基本使用流程 (搜索-处理-生成)")
    print("  2. 知识图谱构建与查询")
    print("  3. RAG 检索增强生成")
    print("  4. 大模型服务使用")
    print("  5. 完整工作流演示")
    print("  0. 运行所有示例")
    
    choice = input("\n请选择要运行的示例 (0-5): ").strip()
    
    if choice == '1':
        example_basic_usage()
    elif choice == '2':
        example_knowledge_graph()
    elif choice == '3':
        example_rag_engine()
    elif choice == '4':
        example_llm_service()
    elif choice == '5':
        example_complete_workflow()
    elif choice == '0':
        example_basic_usage()
        example_knowledge_graph()
        example_rag_engine()
        example_llm_service()
        example_complete_workflow()
    else:
        print("无效选择，运行完整工作流演示...")
        example_complete_workflow()
    
    print("\n" + "=" * 70)
    print("所有示例完成！")
    print("=" * 70)


if __name__ == '__main__':
    main()
