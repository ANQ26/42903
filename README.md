# 智能文献综述自动生成系统

Knowledge Graph & Lightweight LLM Literature Review System

## 项目简介

这是一个基于知识图谱与大模型轻量化推理的智能文献综述自动生成系统，以 Python 为核心开发语言，融合了知识图谱构建、RAG 检索增强生成、大模型轻量化微调等前沿技术。

### 核心功能

- **定向爬取**: 支持 ArXiv 和 PubMed 等学术数据库的文献爬取
- **知识图谱构建**: 自动实体抽取与关系挖掘，构建领域专业知识图谱
- **RAG 检索增强生成**: 向量存储 + 混合检索，精准获取相关文献
- **大模型轻量化推理**: 支持量化推理、PEFT 微调，降低部署门槛
- **文献综述生成**: 自动提取核心观点、梳理研究脉络、对比创新点
- **可视化分析**: 知识图谱可视化、研究热点分析、时间线展示

## 项目结构

```
42903/
├── main.py                    # 主程序入口（命令行 + 交互模式）
├── app.py                     # Streamlit Web 界面
├── examples.py                # 示例脚本
├── requirements.txt           # 项目依赖
├── config.json                # 配置文件（可选）
├── .gitignore
├── LICENSE
├── README.md
└── src/
    ├── __init__.py
    ├── crawler.py             # 文献爬取模块
    ├── knowledge_graph.py     # 知识图谱构建模块
    ├── rag.py                 # RAG 检索增强生成模块
    ├── llm.py                 # 大模型轻量化推理模块
    ├── review_generator.py    # 综述生成模块
    ├── config.py              # 配置管理模块
    └── visualization.py       # 可视化模块
```

## 安装指南

### 环境要求

- Python 3.8+
- pip 包管理器

### 安装步骤

1. **克隆或下载项目**
   ```bash
   cd 42903
   ```

2. **创建虚拟环境（推荐）**
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # Linux/Mac
   source venv/bin/activate
   ```

3. **安装依赖**
   ```bash
   pip install -r requirements.txt
   ```

### 可选依赖

如需使用 HuggingFace 模型或 GPU 加速，请安装额外依赖：

```bash
# GPU 支持（需要 CUDA）
pip install torch --index-url https://download.pytorch.org/whl/cu118

# 量化支持
pip install bitsandbytes accelerate

# PEFT 微调
pip install peft
```

## 使用方法

### 方式一：Web 界面（推荐）

```bash
streamlit run app.py
```

浏览器会自动打开 Web 界面，提供直观的图形化操作：

- **主页**: 功能介绍和快速开始
- **文献搜索**: 在线搜索或从文件加载论文
- **知识图谱**: 查看和查询知识图谱
- **数据分析**: 研究热点、时间线、方法分析
- **生成综述**: 配置参数并生成综述报告
- **系统设置**: 配置爬虫、RAG、LLM 等参数

### 方式二：交互模式

```bash
python main.py
```

进入命令行交互菜单，按提示操作即可。

### 方式三：命令行模式

```bash
# 搜索论文并生成综述
python main.py --query "machine learning" --max_results 20 --process --generate

# 从文件加载论文
python main.py --load_papers papers.json --process --generate

# 指定输出路径
python main.py --query "deep learning" --process --generate --output review.md

# 可视化知识图谱
python main.py --load_papers papers.json --process --visualize
```

#### 命令行参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--query`, `-q` | 搜索关键词 | - |
| `--max_results`, `-n` | 最大搜索结果数 | 20 |
| `--sources`, `-s` | 数据源（逗号分隔） | arxiv,pubmed |
| `--load_papers`, `-l` | 从文件加载论文 | - |
| `--save_papers` | 保存搜索结果到文件 | - |
| `--process`, `-p` | 处理论文数据 | False |
| `--generate`, `-g` | 生成综述 | False |
| `--topic`, `-t` | 研究主题 | - |
| `--output`, `-o` | 输出文件路径 | - |
| `--visualize`, `-v` | 可视化知识图谱 | False |
| `--save_data` | 保存所有数据 | - |
| `--config`, `-c` | 配置文件路径 | - |
| `--interactive`, `-i` | 交互模式 | False |

### 方式四：Python API

```python
from src import (
    DocumentLoader,
    KnowledgeGraphBuilder,
    RAGEngine,
    LLMService,
    ReviewGenerator,
    SystemConfig
)

# 1. 搜索论文
loader = DocumentLoader()
papers = loader.search_all(
    query="machine learning",
    sources=['arxiv'],
    max_results=10
)

# 2. 生成综述
generator = ReviewGenerator()
generator.load_papers(papers)

report = generator.generate_review(topic="Machine Learning")

# 3. 保存结果
report.save('output/review.md')
```

更多示例请参考 `examples.py`。

## 核心模块说明

### 1. 文献爬取模块 (`crawler.py`)

支持多个学术数据源：

- **ArXiv**: 基于 arXiv API，支持关键词搜索
- **PubMed**: 基于 NCBI E-utilities API，支持生物医学文献
- **可扩展**: 易于添加新的数据源

主要类：
- `BaseCrawler`: 抽象基类
- `ArXivCrawler`: ArXiv 爬取器
- `PubMedCrawler`: PubMed 爬取器
- `DocumentLoader`: 统一文档加载器

### 2. 知识图谱构建模块 (`knowledge_graph.py`)

自动从文献中提取实体和关系，构建知识图谱。

主要功能：
- **实体抽取**: 自动识别研究主题、方法、数据集、作者、机构等
- **关系挖掘**: 发现实体之间的关联（使用、提出、改进等）
- **知识管理**: NetworkX 图结构存储，支持查询和可视化

主要类：
- `EntityExtractor`: 实体抽取器
- `RelationExtractor`: 关系抽取器
- `KnowledgeGraphBuilder`: 知识图谱构建器

### 3. RAG 检索增强生成模块 (`rag.py`)

实现向量存储和混合检索。

主要功能：
- **文档分块**: 智能文本分割，支持重叠
- **向量化**: 支持 Sentence-Transformers 嵌入模型
- **向量存储**: FAISS 高效向量索引
- **混合检索**: 语义检索 + 关键词检索 + 重排序

主要类：
- `DocumentChunker`: 文档分块器
- `FAISSVectorStore`: FAISS 向量存储
- `HybridRetriever`: 混合检索器
- `RAGEngine`: RAG 引擎

### 4. 大模型轻量化推理模块 (`llm.py`)

支持多种大模型，强调轻量化部署。

主要功能：
- **多模型支持**: 简单模板模式、HuggingFace 模型
- **轻量化推理**: 8/4 位量化，降低内存占用
- **PEFT 微调**: 支持参数高效微调适配器加载
- **高级功能**: 摘要、要点提取、问答、对比分析

主要类：
- `BaseLLM`: 抽象基类
- `SimpleTemplateLLM`: 模板模式（演示用）
- `HuggingFaceLLM`: HuggingFace 模型封装
- `LLMService`: 高级服务层
- `ModelLoader`: 单例模型加载器

### 5. 综述生成模块 (`review_generator.py`)

整合所有模块，自动生成结构化综述。

主要功能：
- **研究上下文分析**: 分析研究领域的整体情况
- **时间线构建**: 追踪研究发展历程
- **方法演变分析**: 分析技术方法的发展趋势
- **创新点对比**: 横向对比各研究的优缺点
- **报告生成**: 自动生成 Markdown/JSON 格式报告

主要类：
- `ResearchContextAnalyzer`: 研究上下文分析器
- `ReviewGenerator`: 综述生成器
- `ReviewReport`: 综述报告数据类

### 6. 可视化模块 (`visualization.py`)

提供数据分析和可视化支持。

主要功能：
- **时间线数据**: 研究发展时间线
- **热点分析**: 研究热点识别和词云
- **方法演变**: 技术方法发展趋势
- **作者合作**: 作者合作网络分析
- **知识图谱**: 交互式图可视化

主要类：
- `ResearchVisualizer`: 研究可视化器
- `DashboardGenerator`: 仪表盘生成器

## 配置说明

系统支持通过 `config.json` 文件进行配置，示例：

```json
{
  "crawler": {
    "delay": 1.0,
    "max_retries": 3,
    "max_results": 20,
    "sources": ["arxiv", "pubmed"],
    "pubmed_api_key": null
  },
  "knowledge_graph": {
    "entity_types": ["research_topic", "method", "dataset", "author", "institution", "concept"]
  },
  "rag": {
    "chunk_size": 500,
    "chunk_overlap": 100,
    "embedding_model": "all-MiniLM-L6-v2",
    "top_k": 5,
    "max_context_length": 4000
  },
  "llm": {
    "model_type": "simple",
    "model_name": "distilgpt2",
    "device": "cpu",
    "load_in_8bit": false,
    "load_in_4bit": false,
    "use_peft": false,
    "peft_model_path": null,
    "max_new_tokens": 1024,
    "temperature": 0.7,
    "top_p": 0.9
  },
  "analyzer": {
    "hot_topics_count": 10,
    "timeline_min_year": 2010
  },
  "output": {
    "output_dir": "output",
    "report_format": "markdown",
    "include_visualization": true
  }
}
```

### 关键配置项说明

#### LLM 配置

- `model_type`: `"simple"` 使用模板模式（演示用，无需 GPU），`"huggingface"` 使用真实模型
- `device`: 计算设备，`"cpu"`、`"cuda"` 或 `"auto"`
- `load_in_8bit`/`load_in_4bit`: 是否启用 8/4 位量化（需要 `bitsandbytes`）
- `temperature`: 生成温度，越低越确定，越高越随机（0.0-2.0）

#### RAG 配置

- `chunk_size`: 文本块大小，影响检索精度
- `chunk_overlap`: 文本块重叠，保持上下文连续性
- `embedding_model`: 嵌入模型，`all-MiniLM-L6-v2` 轻量快速，`all-mpnet-base-v2` 更精准

## 输出说明

系统会在 `output/` 目录生成以下文件：

```
output/
├── literature_review.md       # Markdown 格式综述
├── literature_review.json     # JSON 格式综述
├── papers.json                 # 爬取的论文数据
├── knowledge_graph.html        # 知识图谱可视化
├── knowledge_graph.json        # 知识图谱数据
├── config.json                 # 保存的配置
└── data/
    ├── rag/                    # RAG 索引数据
    └── knowledge_graph.json    # 知识图谱备份
```

### 综述报告结构

生成的综述报告包含以下章节：

1. **研究背景与意义** - 领域概述和问题陈述
2. **研究发展脉络** - 时间线分析和里程碑
3. **核心技术方法综述** - 技术分类和介绍
4. **创新点对比分析** - 各方法的优缺点对比
5. **研究热点与趋势分析** - 当前热点和未来趋势
6. **总结与展望** - 研究空白和未来方向

此外还包括：
- **关键洞察** - 从文献中提取的核心观点
- **研究空白** - 当前研究的不足之处
- **未来方向** - 建议的研究方向
- **参考文献** - 引用的文献列表

## 快速开始

### 运行示例

```bash
# 运行示例脚本
python examples.py
```

选择 `5. 完整工作流演示` 可以体验完整流程。

### 极简示例

```python
from src.review_generator import ReviewGenerator

# 模拟论文数据
papers = [
    {
        'id': 'test1',
        'title': 'Deep Learning for NLP: A Survey',
        'summary': 'This paper surveys deep learning methods for natural language processing...',
        'authors': ['Author A'],
        'published': '2023-01-01',
        'categories': ['cs.CL'],
        'source': 'arxiv'
    }
]

# 生成综述
generator = ReviewGenerator()
generator.load_papers(papers)
report = generator.generate_review(topic='Deep Learning')

# 保存报告
report.save('output/review.md')
```

## 性能优化建议

### 硬件要求

| 场景 | CPU | 内存 | GPU |
|------|-----|------|-----|
| 演示/测试 | 4 核+ | 8GB+ | 可选 |
| 中等规模 | 8 核+ | 16GB+ | 推荐 6GB+ 显存 |
| 大规模处理 | 16 核+ | 32GB+ | 推荐 12GB+ 显存 |

### 性能优化

1. **使用 GPU**
   ```python
   config.llm.device = 'cuda'
   ```

2. **启用量化**
   ```python
   config.llm.load_in_8bit = True
   # 或
   config.llm.load_in_4bit = True
   ```

3. **选择轻量模型**
   - 嵌入模型: `all-MiniLM-L6-v2` (384维)
   - 生成模型: `distilgpt2`, `TinyLlama`

## 常见问题

### Q: 为什么需要大模型？没有 GPU 可以用吗？

A: 系统支持两种模式：
- **简单模板模式** (`model_type: "simple"`): 无需 GPU，使用预设模板生成框架性内容，适合演示和测试
- **HuggingFace 模式** (`model_type: "huggingface"`): 需要加载模型，可选 CPU/GPU，支持量化

### Q: 如何添加新的数据源？

A: 继承 `BaseCrawler` 抽象类，实现 `search()` 和 `fetch_paper_details()` 方法，然后在 `DocumentLoader` 中注册。

### Q: 支持哪些大模型？

A: 理论上支持所有 HuggingFace 格式的模型：
- 轻量模型: `distilgpt2`, `TinyLlama`, `Qwen-1.8B`
- 中型模型: `LLaMA-2-7B`, `Mistral-7B` (需要量化)
- 已微调模型: 可以通过 `peft_model_path` 加载 LoRA 适配器

### Q: 生成的综述质量如何？

A: 质量取决于：
1. **输入数据质量**: 爬取的论文数量和相关性
2. **LLM 能力**: 使用的模型大小和微调情况
3. **配置参数**: 分块大小、检索数量等

建议使用高质量的学术数据源和合适的大模型以获得最佳效果。

## 许可证

本项目采用 MIT 许可证。详见 [LICENSE](LICENSE) 文件。

## 贡献指南

欢迎提交 Issue 和 Pull Request。

## 更新日志

### v1.0.0 (2026-04-29)
- 初始版本发布
- 实现文献爬取模块
- 实现知识图谱构建模块
- 实现 RAG 检索增强生成模块
- 实现大模型轻量化推理模块
- 实现文献综述自动生成模块
- 实现可视化和 Web 界面
