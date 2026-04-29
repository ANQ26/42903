#!/usr/bin/env python3
"""
导入测试脚本 - 测试所有模块是否能正确导入
"""

import sys
import os
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

errors = []

def test_import(name, import_func):
    """测试单个导入"""
    print(f"测试 {name}...", end=" ", flush=True)
    try:
        import_func()
        print("✓")
        return True
    except Exception as e:
        print("✗")
        errors.append(f"{name}: {str(e)}")
        return False

print("=" * 70)
print("模块导入测试")
print("=" * 70)

# 1. 测试配置模块
def test_config():
    from src.config import (
        get_default_config, 
        load_config, 
        DomainType,
        DomainTemplate,
        SystemConfig,
        get_template_manager
    )
    
test_import("src.config", test_config)

# 2. 测试日志模块
def test_utils():
    from src.utils import (
        setup_logger, 
        get_logger, 
        log_exception,
        safe_execute,
        retry_on_exception,
        BaseException,
        ConfigurationError
    )

test_import("src.utils", test_utils)

# 3. 测试 LLM 模块
def test_llm():
    from src.llm import (
        LLMService,
        GenerationResult,
        BaseLLMProvider,
        HuggingFaceProvider,
        OpenAICompatibleProvider,
        RuleBasedProvider
    )

test_import("src.llm", test_llm)

# 4. 测试知识图谱模块
def test_kg():
    from src.knowledge_graph import (
        KnowledgeGraphBuilder,
        ExtractedEntity,
        ExtractedRelation
    )

test_import("src.knowledge_graph", test_kg)

# 5. 测试 RAG 模块
def test_rag():
    from src.rag import (
        RAGEngine,
        DocumentChunk,
        RetrievalResult
    )

test_import("src.rag", test_rag)

# 6. 测试爬取模块
def test_crawler():
    from src.crawler import (
        DocumentLoader,
        ArXivCrawler,
        PubMedCrawler
    )

test_import("src.crawler", test_crawler)

# 7. 测试综述生成器
def test_review():
    from src.review_generator import (
        ReviewGenerator,
        LiteratureReviewReport
    )

test_import("src.review_generator", test_review)

# 8. 测试主模块
def test_main():
    from src import (
        SystemConfig,
        get_default_config,
        LLMService,
        RAGEngine,
        KnowledgeGraphBuilder,
        DocumentLoader,
        ReviewGenerator
    )

test_import("src (主模块)", test_main)

print()
print("=" * 70)
if errors:
    print(f"发现 {len(errors)} 个导入错误:")
    for i, error in enumerate(errors, 1):
        print(f"  {i}. {error}")
    print("=" * 70)
    sys.exit(1)
else:
    print("所有模块导入测试通过！ ✓")
    print("=" * 70)
    
    # 简单功能测试
    print()
    print("简单功能测试:")
    print("-" * 70)
    
    from src.config import get_default_config
    
    print("1. 测试配置加载...")
    config = get_default_config()
    print(f"   默认领域: {config.domain_template_id}")
    print(f"   爬取最大结果: {config.crawler.max_results}")
    print(f"   LLM 类型: {config.llm.model_type}")
    print("   ✓ 配置加载成功")
    
    print()
    print("2. 测试领域模板...")
    template = config.get_domain_template()
    print(f"   模板 ID: {template.template_id}")
    print(f"   模板名称: {template.template_name}")
    print(f"   实体类型数: {len(template.entity_patterns)}")
    print(f"   关系类型数: {len(template.relation_patterns)}")
    print("   ✓ 领域模板加载成功")
    
    print()
    print("3. 测试日志系统...")
    from src.utils import setup_logger, get_logger
    setup_logger(log_level="INFO", include_console=True)
    logger = get_logger("test")
    logger.info("   日志系统测试信息")
    print("   ✓ 日志系统工作正常")
    
    print()
    print("=" * 70)
    print("所有测试通过！项目可以独立运行！ ✓")
    print("=" * 70)
