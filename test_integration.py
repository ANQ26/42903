#!/usr/bin/env python3
"""
智能文献综述系统端到端集成测试
测试完整流程：模块导入 -> 配置加载 -> 数据处理 -> 综述生成
"""

import os
import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.utils import setup_logger, get_logger

setup_logger(
    name='test_literature_review',
    log_level='INFO',
    include_console=True,
    include_color=True
)

logger = get_logger()


def print_header(title):
    """打印标题"""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def test_module_imports():
    """测试 1: 模块导入检查"""
    print_header("测试 1: 模块导入检查")
    
    errors = []
    
    try:
        from src.config import (
            SystemConfig,
            get_default_config,
            load_config,
            save_config,
            DomainTemplate,
            EntityPattern,
            RelationPattern,
            PromptTemplate,
            CrawlerConfig,
            RAGConfig,
            LLMConfig,
            AnalyzerConfig,
            OutputConfig,
            LoggingConfig,
            get_template_manager,
            DomainTemplateManager
        )
        print("✓ src.config 导入成功")
    except Exception as e:
        print(f"✗ src.config 导入失败: {e}")
        import traceback
        traceback.print_exc()
        errors.append(f"src.config: {e}")
    
    try:
        from src.utils import (
            setup_logger,
            get_logger,
            log_exception,
            safe_execute,
            retry_on_exception,
            ErrorHandler,
            BaseException,
            ConfigurationError,
            CrawlerError,
            NetworkError,
            DataProcessingError,
            ModelError,
            RAGError,
            KnowledgeGraphError
        )
        print("✓ src.utils 导入成功")
    except Exception as e:
        print(f"✗ src.utils 导入失败: {e}")
        errors.append(f"src.utils: {e}")
    
    try:
        from src.crawler import (
            DocumentLoader,
            ArXivCrawler,
            PubMedCrawler,
            BaseCrawler,
            CrawlResult
        )
        print("✓ src.crawler 导入成功")
    except Exception as e:
        print(f"✗ src.crawler 导入失败: {e}")
        errors.append(f"src.crawler: {e}")
    
    try:
        from src.llm import (
            LLMService,
            GenerationResult,
            BaseLLMProvider,
            HuggingFaceProvider,
            OpenAICompatibleProvider,
            RuleBasedProvider
        )
        print("✓ src.llm 导入成功")
    except Exception as e:
        print(f"✗ src.llm 导入失败: {e}")
        errors.append(f"src.llm: {e}")
    
    try:
        from src.rag import (
            RAGEngine,
            DocumentChunk,
            RetrievalResult,
            DocumentChunker,
            FAISSVectorStore,
            HybridRetriever,
            BaseEmbeddingModel
        )
        print("✓ src.rag 导入成功")
    except Exception as e:
        print(f"✗ src.rag 导入失败: {e}")
        errors.append(f"src.rag: {e}")
    
    try:
        from src.knowledge_graph import (
            KnowledgeGraphBuilder,
            ExtractedEntity,
            ExtractedRelation,
            ExtractionMethod,
            BaseEntityExtractor,
            RuleBasedEntityExtractor,
            LLMEntityExtractor,
            HybridEntityExtractor,
            BaseRelationExtractor,
            RuleBasedRelationExtractor,
            LLMRelationExtractor,
            HybridRelationExtractor
        )
        print("✓ src.knowledge_graph 导入成功")
    except Exception as e:
        print(f"✗ src.knowledge_graph 导入失败: {e}")
        errors.append(f"src.knowledge_graph: {e}")
    
    try:
        from src.review_generator import (
            ReviewGenerator,
            ReviewReport,
            ResearchContext,
            BaseSectionGenerator,
            IntroductionGenerator,
            TimelineGenerator,
            MethodReviewGenerator,
            ComparisonGenerator,
            HotspotGenerator,
            ConclusionGenerator,
            ResearchContextAnalyzer
        )
        print("✓ src.review_generator 导入成功")
    except Exception as e:
        print(f"✗ src.review_generator 导入失败: {e}")
        errors.append(f"src.review_generator: {e}")
    
    try:
        from src import (
            SystemConfig,
            get_default_config,
            LLMService,
            RAGEngine,
            KnowledgeGraphBuilder,
            DocumentLoader,
            ReviewGenerator
        )
        print("✓ src 主模块导入成功")
    except Exception as e:
        print(f"✗ src 主模块导入失败: {e}")
        errors.append(f"src: {e}")
    
    if errors:
        print(f"\n发现 {len(errors)} 个导入错误:")
        for i, e in enumerate(errors, 1):
            print(f"  {i}. {e}")
        return False
    
    print("\n✓ 所有模块导入成功！")
    return True


def test_configuration_system():
    """测试 2: 配置系统检查"""
    print_header("测试 2: 配置系统检查")
    
    from src.config import (
        get_default_config,
        get_template_manager,
        load_config,
        save_config,
        SystemConfig
    )
    from dataclasses import asdict
    
    try:
        config = get_default_config()
        print("✓ 加载默认配置成功")
        
        print(f"\n配置详情:")
        print(f"  - 领域模板: {config.domain_template_id}")
        print(f"  - 爬取延迟: {config.crawler.delay}s")
        print(f"  - 爬取最大结果: {config.crawler.max_results}")
        print(f"  - 爬取数据源: {config.crawler.sources}")
        print(f"  - LLM 类型: {config.llm.model_type}")
        print(f"  - LLM 模型: {config.llm.model_name}")
        print(f"  - RAG 分块大小: {config.rag.chunk_size}")
        print(f"  - RAG 分块重叠: {config.rag.chunk_overlap}")
        print(f"  - 输出目录: {config.output.output_dir}")
        print(f"  - 日志级别: {config.logging.log_level}")
        
        print(f"\n测试配置类 to_dict() 方法:")
        print(f"  - crawler.to_dict(): {config.crawler.to_dict() is not None}")
        print(f"  - rag.to_dict(): {config.rag.to_dict() is not None}")
        print(f"  - llm.to_dict(): {config.llm.to_dict() is not None}")
        print(f"  - knowledge_graph.to_dict(): {config.knowledge_graph.to_dict() is not None}")
        print(f"  - analyzer.to_dict(): {config.analyzer.to_dict() is not None}")
        print(f"  - output.to_dict(): {config.output.to_dict() is not None}")
        print(f"  - logging.to_dict(): {config.logging.to_dict() is not None}")
        print(f"  - system.to_dict(): {config.to_dict() is not None}")
        
        print(f"\n测试领域模板管理器:")
        manager = get_template_manager()
        available_templates = manager.list_available_templates()
        print(f"  - 可用模板: {available_templates}")
        
        template = manager.get_template('default')
        print(f"  - 默认模板 ID: {template.domain_id}")
        print(f"  - 默认模板名称: {template.domain_name}")
        print(f"  - 实体模式数: {len(template.entity_patterns)}")
        print(f"  - 关系模式数: {len(template.relation_patterns)}")
        print(f"  - 提示词模板数: {len(template.prompt_templates)}")
        
        cs_template = manager.get_template('computer_science')
        print(f"  - 计算机科学模板: {cs_template.domain_name}")
        
        med_template = manager.get_template('medicine')
        print(f"  - 医学模板: {med_template.domain_name}")
        
        print(f"\n测试配置验证:")
        valid, errors = config.validate()
        print(f"  - 配置有效: {valid}")
        if errors:
            print(f"  - 验证警告: {errors}")
        
        print(f"\n✓ 配置系统工作正常！")
        return True
        
    except Exception as e:
        print(f"✗ 配置系统测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_llm_service():
    """测试 3: LLM 服务检查"""
    print_header("测试 3: LLM 服务检查")
    
    from src.config import get_default_config
    from src.llm import LLMService, RuleBasedProvider, GenerationResult
    
    try:
        config = get_default_config()
        print(f"LLM 配置:")
        print(f"  - 模型类型: {config.llm.model_type}")
        print(f"  - 模型名称: {config.llm.model_name}")
        print(f"  - 最大 Token: {config.llm.max_new_tokens}")
        print(f"  - Temperature: {config.llm.temperature}")
        
        print(f"\n创建 LLM 服务...")
        llm = LLMService(config.llm)
        
        provider = llm.get_provider()
        print(f"✓ LLM 服务创建成功")
        print(f"  - 使用提供者: {type(provider).__name__}")
        print(f"  - 提供者可用: {provider.is_available()}")
        
        print(f"\n测试简单生成...")
        test_prompt = """请用简单的语言解释什么是深度学习。限制在 50 字以内。"""
        
        result = llm.generate(test_prompt, max_tokens=100, temperature=0.3)
        
        print(f"  - 生成成功: {result.success}")
        print(f"  - 模型: {result.model}")
        print(f"  - Token 数: {result.tokens_used}")
        
        if result.success:
            preview = result.text[:150] + "..." if len(result.text) > 150 else result.text
            print(f"  - 生成结果预览: {preview}")
        else:
            print(f"  - 错误: {result.error}")
        
        print(f"\n测试领域模板集成...")
        template = config.get_domain_template()
        llm.set_domain_template(template)
        print(f"  - 已设置领域模板: {template.domain_name}")
        
        print(f"\n✓ LLM 服务工作正常！")
        return True
        
    except Exception as e:
        print(f"✗ LLM 服务测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_document_chunker():
    """测试 4: 文档分块检查"""
    print_header("测试 4: 文档分块检查")
    
    from src.rag import DocumentChunker, DocumentChunk
    
    try:
        chunker = DocumentChunker(chunk_size=200, chunk_overlap=50)
        print("✓ 文档分块器创建成功")
        print(f"  - 分块大小: {chunker.chunk_size}")
        print(f"  - 重叠大小: {chunker.chunk_overlap}")
        
        test_text = """
Deep learning is a subset of machine learning based on artificial neural networks with representation learning. 
Learning can be supervised, semi-supervised or unsupervised. Deep learning architectures such as deep neural networks, 
deep belief networks, recurrent neural networks and convolutional neural networks have been applied to fields including 
computer vision, speech recognition, natural language processing, audio recognition, social network filtering, 
machine translation, bioinformatics, drug design, medical image analysis, material inspection and board game programs.

The Transformer is a deep learning model introduced in 2017, used primarily in the field of natural language processing. 
Like recurrent neural networks, Transformers are designed to handle sequential data, such as natural language, 
for tasks such as translation and text summarization. However, unlike RNNs, Transformers do not require that the 
sequential data be processed in order. The attention mechanism provides context for any position in the input sequence.

BERT (Bidirectional Encoder Representations from Transformers) is a transformer-based machine learning technique for 
natural language processing pre-training. BERT was developed and published in 2018 by researchers at Google. 
BERT was created as a way to pre-train deep bidirectional representations from unlabeled text by jointly conditioning 
on both left and right context in all layers.
"""
        
        chunks = chunker.chunk_text(test_text)
        print(f"\n✓ 文本分块成功")
        print(f"  - 原始文本长度: {len(test_text)} 字符")
        print(f"  - 分块数量: {len(chunks)}")
        
        for i, chunk in enumerate(chunks, 1):
            print(f"  - 块 {i}: {len(chunk)} 字符")
        
        if chunks:
            print(f"\n  第一个块预览: {chunks[0][:100]}...")
        
        test_document = {
            'id': 'test_doc_001',
            'title': 'Deep Learning and NLP: A Comprehensive Review',
            'text': test_text,
            'authors': ['Test Author A', 'Test Author B'],
            'categories': ['cs.CL', 'cs.LG'],
            'source': 'test'
        }
        
        doc_chunks = chunker.chunk_document(test_document)
        print(f"\n✓ 文档分块成功")
        print(f"  - 文档块数量: {len(doc_chunks)}")
        
        if doc_chunks:
            first_chunk = doc_chunks[0]
            print(f"  - 块类型: {type(first_chunk).__name__}")
            print(f"  - 块索引: {first_chunk.chunk_index}")
            print(f"  - 总分块: {first_chunk.total_chunks}")
            print(f"  - 元数据: {first_chunk.metadata.keys()}")
            print(f"  - 块文本预览: {first_chunk.text[:80]}...")
            
            chunk_dict = first_chunk.to_dict()
            print(f"  - to_dict() 可用: {chunk_dict is not None}")
        
        print(f"\n✓ 文档分块器工作正常！")
        return True
        
    except Exception as e:
        print(f"✗ 文档分块测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_rag_engine():
    """测试 5: RAG 引擎检查"""
    print_header("测试 5: RAG 引擎检查")
    
    from src.config import get_default_config
    from src.rag import RAGEngine
    
    try:
        config = get_default_config()
        rag = RAGEngine(config.rag)
        print("✓ RAG 引擎创建成功")
        
        test_documents = [
            {
                'id': 'doc1',
                'title': 'Deep Learning Fundamentals',
                'text': 'Deep learning is a subset of machine learning based on artificial neural networks. It uses multiple layers to learn representations of data. Deep learning has achieved great success in computer vision, natural language processing, and speech recognition. Key architectures include CNN, RNN, and Transformer.',
                'authors': ['Author A'],
                'categories': ['cs.LG']
            },
            {
                'id': 'doc2',
                'title': 'Transformer Architecture',
                'text': 'The Transformer is a deep learning model introduced in 2017. It uses self-attention mechanisms and does not require sequential processing. Transformers have become the foundation of modern NLP systems like BERT and GPT. The attention mechanism allows the model to focus on relevant parts of the input.',
                'authors': ['Author B'],
                'categories': ['cs.CL']
            },
            {
                'id': 'doc3',
                'title': 'BERT Model',
                'text': 'BERT stands for Bidirectional Encoder Representations from Transformers. It was developed by Google in 2018. BERT uses bidirectional attention and achieves state-of-the-art results on many NLP tasks through pre-training and fine-tuning. It has revolutionized natural language understanding.',
                'authors': ['Author C'],
                'categories': ['cs.CL', 'cs.LG']
            }
        ]
        
        print(f"\n添加 {len(test_documents)} 个测试文档...")
        added_count = rag.add_documents(test_documents)
        print(f"✓ 文档添加成功，共 {added_count} 个文本块")
        
        stats = rag.get_statistics()
        print(f"\nRAG 统计信息:")
        print(f"  - 文档总数: {stats['total_documents']}")
        print(f"  - 文本块数: {stats['total_chunks']}")
        print(f"  - 嵌入维度: {stats['embedding_dimension']}")
        print(f"  - 语义权重: {stats['semantic_weight']}")
        print(f"  - 关键词权重: {stats['keyword_weight']}")
        
        print(f"\n测试检索功能...")
        test_queries = [
            "What is deep learning?",
            "How does the Transformer work?",
            "What is BERT used for?"
        ]
        
        for query in test_queries:
            print(f"\n  查询: {query}")
            results = rag.retrieve(query, top_k=2)
            
            if results:
                for i, result in enumerate(results, 1):
                    doc = result.document
                    title = doc.get('title', 'Unknown')
                    print(f"    {i}. {title} (分数: {result.score:.4f}, 方法: {result.retrieval_method})")
            else:
                print("    未找到结果")
        
        print(f"\n测试检索并生成上下文...")
        context, sources = rag.retrieve_for_generation(
            "What are the key concepts in deep learning?",
            top_k=2
        )
        
        print(f"  - 上下文长度: {len(context)} 字符")
        print(f"  - 来源文档数: {len(sources)}")
        
        if context:
            print(f"  - 上下文预览: {context[:200]}...")
        
        print(f"\n✓ RAG 引擎工作正常！")
        return True
        
    except Exception as e:
        print(f"✗ RAG 引擎测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_knowledge_graph():
    """测试 6: 知识图谱检查"""
    print_header("测试 6: 知识图谱检查")
    
    from src.config import get_default_config
    from src.knowledge_graph import KnowledgeGraphBuilder, ExtractionMethod
    
    try:
        config = get_default_config()
        kg = KnowledgeGraphBuilder(config.knowledge_graph)
        print("✓ 知识图谱构建器创建成功")
        
        test_papers = [
            {
                'id': 'paper1',
                'title': 'Deep Learning for Natural Language Processing',
                'summary': 'This paper uses deep learning neural networks and transformers for NLP tasks. We compare CNN and RNN approaches. The transformer architecture uses attention mechanisms effectively. Our experiments show that deep learning achieves excellent results on text classification.',
                'authors': ['Alice Chen', 'Bob Wang'],
                'published': '2023-01-01',
                'categories': ['cs.CL', 'cs.AI'],
                'source': 'test'
            },
            {
                'id': 'paper2',
                'title': 'Attention Mechanisms in Machine Learning',
                'summary': 'Attention mechanisms have revolutionized deep learning. This paper proposes a novel attention approach that improves upon transformer models. We evaluate our method on standard benchmarks. Attention allows models to focus on relevant parts of the input sequence.',
                'authors': ['Carol Liu', 'David Zhang'],
                'published': '2022-06-01',
                'categories': ['cs.LG', 'cs.CL'],
                'source': 'test'
            }
        ]
        
        print(f"\n添加 {len(test_papers)} 篇测试论文...")
        kg.add_multiple_papers(test_papers)
        print("✓ 论文添加成功")
        
        stats = kg.get_statistics()
        print(f"\n知识图谱统计信息:")
        print(f"  - 总节点数: {stats['total_nodes']}")
        print(f"  - 总边数: {stats['total_edges']}")
        print(f"  - 节点类型: {stats['node_types']}")
        print(f"  - 关系类型: {stats['relation_types']}")
        
        print(f"\n查询知识图谱...")
        
        result = kg.query(node_type='method')
        print(f"\n  方法实体节点 ({len(result['nodes'])} 个):")
        for node in result['nodes'][:5]:
            text = node['attributes'].get('text', node['id'])
            conf = node['attributes'].get('confidence', 'N/A')
            print(f"    - {text} (置信度: {conf})")
        
        result = kg.query(node_type='paper')
        print(f"\n  论文节点 ({len(result['nodes'])} 个):")
        for node in result['nodes']:
            title = node['attributes'].get('title', 'Unknown')
            authors = node['attributes'].get('authors', [])
            print(f"    - {title[:40]}... (作者: {', '.join(authors[:2])})")
        
        print(f"\n✓ 知识图谱构建器工作正常！")
        return True
        
    except Exception as e:
        print(f"✗ 知识图谱测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_crawler_config():
    """测试 7: 爬取器配置检查"""
    print_header("测试 7: 爬取器配置检查")
    
    from src.config import get_default_config
    from src.crawler import DocumentLoader, ArXivCrawler, PubMedCrawler
    
    try:
        config = get_default_config()
        
        print("爬取器配置:")
        print(f"  - 延迟: {config.crawler.delay} 秒")
        print(f"  - 最大重试: {config.crawler.max_retries} 次")
        print(f"  - 最大结果: {config.crawler.max_results}")
        print(f"  - 数据源: {config.crawler.sources}")
        print(f"  - 超时: {config.crawler.timeout} 秒")
        
        print(f"\n创建 DocumentLoader...")
        loader = DocumentLoader(config.crawler)
        
        print(f"✓ DocumentLoader 创建成功")
        print(f"  - 可用数据源: {loader.get_available_sources()}")
        
        print(f"\n检查各爬取器...")
        
        arxiv_crawler = loader.get_crawler('arxiv')
        if arxiv_crawler:
            print(f"  ✓ ArXivCrawler 可用")
            print(f"    - BASE_URL: {arxiv_crawler.BASE_URL}")
            print(f"    - 支持分类: {arxiv_crawler.CATEGORIES[:5]}...")
        else:
            print(f"  - ArXivCrawler 未启用")
        
        pubmed_crawler = loader.get_crawler('pubmed')
        if pubmed_crawler:
            print(f"  ✓ PubMedCrawler 可用")
            print(f"    - ESEARCH_URL: {pubmed_crawler.ESEARCH_URL}")
        else:
            print(f"  - PubMedCrawler 未启用")
        
        print(f"\n注意: 实际网络请求测试需要互联网连接")
        print("      你可以使用以下命令测试实际爬取:")
        print("      python main.py --query \"machine learning\" --max_results 5")
        
        print(f"\n✓ 爬取器配置工作正常！")
        return True
        
    except Exception as e:
        print(f"✗ 爬取器配置测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_full_workflow():
    """测试 8: 完整流程测试 (模拟数据)"""
    print_header("测试 8: 完整流程测试 (模拟数据)")
    
    from src.config import get_default_config
    from src.review_generator import ReviewGenerator
    from dataclasses import asdict
    
    try:
        config = get_default_config()
        
        print("1. 创建 ReviewGenerator...")
        review_generator = ReviewGenerator(
            config={
                'rag': config.rag.to_dict(),
                'knowledge_graph': config.knowledge_graph.to_dict(),
                'llm': config.llm.to_dict(),
                'analyzer': config.analyzer.to_dict()
            },
            domain_template=config.get_domain_template()
        )
        print("✓ ReviewGenerator 创建成功")
        
        test_papers = [
            {
                'id': 'test1',
                'title': 'Deep Learning for Natural Language Processing: A Comprehensive Survey',
                'summary': 'This paper provides a comprehensive survey of deep learning methods for natural language processing. We cover neural networks, transformers, attention mechanisms, and their applications in various NLP tasks such as text classification, machine translation, question answering, and text generation. The survey also discusses challenges and future directions in the field. We analyze the evolution from RNN to Transformer architectures.',
                'authors': ['John Smith', 'Jane Doe'],
                'published': '2023-01-15',
                'categories': ['cs.CL', 'cs.AI'],
                'source': 'arxiv'
            },
            {
                'id': 'test2',
                'title': 'Attention Is All You Need: The Transformer Revolution',
                'summary': 'We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. Experiments on two machine translation tasks show these models to be superior in quality while being more parallelizable and requiring significantly less time to train. The Transformer generalizes well to other tasks by applying it successfully to English constituency parsing both with large and limited training data. This work has revolutionized the field of NLP.',
                'authors': ['Ashish Vaswani', 'Noam Shazeer', 'Niki Parmar'],
                'published': '2017-06-12',
                'categories': ['cs.CL'],
                'source': 'arxiv'
            },
            {
                'id': 'test3',
                'title': 'BERT: Pre-training of Deep Bidirectional Transformers',
                'summary': 'We introduce a new language representation model called BERT, which stands for Bidirectional Encoder Representations from Transformers. Unlike recent language representation models, BERT is designed to pre-train deep bidirectional representations from unlabeled text by jointly conditioning on both left and right context in all layers. As a result, the pre-trained BERT model can be fine-tuned with just one additional output layer to create state-of-the-art models for a wide range of tasks without substantial task-specific architecture modifications.',
                'authors': ['Jacob Devlin', 'Ming-Wei Chang', 'Kenton Lee', 'Kristina Toutanova'],
                'published': '2018-10-11',
                'categories': ['cs.CL'],
                'source': 'arxiv'
            }
        ]
        
        print(f"\n2. 加载 {len(test_papers)} 篇测试论文...")
        review_generator.load_papers(test_papers)
        print("✓ 论文加载成功")
        
        print("\n3. 获取统计信息...")
        kg_stats = review_generator.get_knowledge_graph_statistics()
        rag_stats = review_generator.get_rag_statistics()
        
        print(f"   知识图谱:")
        print(f"     - 总节点数: {kg_stats['total_nodes']}")
        print(f"     - 总边数: {kg_stats['total_edges']}")
        print(f"   RAG:")
        print(f"     - 文档总数: {rag_stats['total_documents']}")
        print(f"     - 文本块数: {rag_stats['total_chunks']}")
        
        print("\n4. 生成文献综述...")
        report = review_generator.generate_review(topic="Transformer Architecture for NLP")
        
        print(f"\n5. 报告摘要:")
        print(f"   - 报告标题: {report.title}")
        print(f"   - 生成时间: {report.generated_at}")
        print(f"   - 分析论文数: {report.total_papers}")
        print(f"   - 章节数: {len(report.sections)}")
        
        print(f"\n   报告章节:")
        for i, section in enumerate(report.sections, 1):
            print(f"     {i}. {section['title']}")
            content_length = len(section.get('content', ''))
            print(f"        内容长度: {content_length} 字符")
        
        print(f"\n   关键洞察 ({len(report.key_insights)} 条):")
        for i, insight in enumerate(report.key_insights[:3], 1):
            preview = insight[:80] + "..." if len(insight) > 80 else insight
            print(f"     {i}. {preview}")
        
        print(f"\n   研究空白 ({len(report.research_gaps)} 条):")
        for i, gap in enumerate(report.research_gaps[:2], 1):
            preview = gap[:80] + "..." if len(gap) > 80 else gap
            print(f"     {i}. {preview}")
        
        print(f"\n   未来方向 ({len(report.future_directions)} 条):")
        for i, direction in enumerate(report.future_directions[:2], 1):
            preview = direction[:80] + "..." if len(direction) > 80 else direction
            print(f"     {i}. {preview}")
        
        output_dir = 'output/integration_test'
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\n6. 保存结果到 {output_dir}...")
        
        report.save(os.path.join(output_dir, 'literature_review.md'))
        report.save(os.path.join(output_dir, 'literature_review.json'))
        
        review_generator.visualize_knowledge_graph(os.path.join(output_dir, 'knowledge_graph.html'))
        review_generator.save_data(os.path.join(output_dir, 'data'))
        
        print(f"   ✓ 报告已保存: literature_review.md")
        print(f"   ✓ 报告已保存: literature_review.json")
        print(f"   ✓ 知识图谱已保存: knowledge_graph.html")
        print(f"   ✓ 数据已保存: data/")
        
        print(f"\n✓ 完整流程测试通过！")
        return True
        
    except Exception as e:
        print(f"✗ 完整流程测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """运行所有测试"""
    print_banner = """
╔═══════════════════════════════════════════════════════════════╗
║           智能文献综述系统端到端集成测试                          ║
║    End-to-End Integration Test for Literature Review System   ║
╚═══════════════════════════════════════════════════════════════╝
"""
    print(print_banner)
    
    tests = [
        ("模块导入", test_module_imports),
        ("配置系统", test_configuration_system),
        ("LLM 服务", test_llm_service),
        ("文档分块", test_document_chunker),
        ("RAG 引擎", test_rag_engine),
        ("知识图谱", test_knowledge_graph),
        ("爬取器配置", test_crawler_config),
        ("完整流程", test_full_workflow),
    ]
    
    results = []
    
    for name, test_func in tests:
        try:
            success = test_func()
            results.append((name, success))
        except Exception as e:
            logger.error(f"测试 {name} 异常: {e}")
            results.append((name, False))
        
        print("\n" + "-" * 70)
    
    print("\n" + "=" * 70)
    print("测试结果汇总:")
    print("=" * 70)
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    for name, success in results:
        status = "✓ 通过" if success else "✗ 失败"
        print(f"  {status}: {name}")
    
    print(f"\n总计: {passed}/{total} 个测试通过")
    
    if passed == total:
        print("\n" + "=" * 70)
        print("🎉 所有测试通过！系统已准备就绪！")
        print("=" * 70)
        print("\n快速开始:")
        print("  1. 交互模式: python main.py")
        print("  2. 命令行模式: python main.py --query \"machine learning\" --max_results 10 --process --generate")
        print("  3. 示例脚本: python examples.py")
        print("\n完整命令示例:")
        print("  python main.py --query \"transformer attention NLP\" --max_results 20 --sources arxiv --process --generate --visualize")
        print("\n配置说明:")
        print("  - 配置文件: config/config.json")
        print("  - 领域模板: 可通过 --domain 参数选择 (default, computer_science, medicine)")
        print("  - LLM 类型: 可通过 --llm_type 参数选择 (simple, huggingface, openai_compatible)")
        return True
    else:
        print(f"\n⚠️  {total - passed} 个测试失败，请检查错误信息。")
        return False


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
