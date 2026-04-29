from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Union
from dataclasses import dataclass
import re
import requests
from bs4 import BeautifulSoup
from urllib.parse import quote_plus
import time
import json
import os
import traceback

from src.utils import (
    get_logger,
    CrawlerError,
    NetworkError,
    DataProcessingError,
    ConfigurationError,
    log_exception,
    retry_on_exception,
    safe_execute,
    ErrorHandler
)
from src.config import (
    CrawlerConfig
)

logger = get_logger()


@dataclass
class CrawlResult:
    """爬取结果"""
    success: bool
    papers: List[Dict] = None
    error_message: str = None
    source: str = None
    query: str = None
    total_found: int = 0
    
    def to_dict(self) -> Dict:
        return {
            'success': self.success,
            'papers_count': len(self.papers) if self.papers else 0,
            'error_message': self.error_message,
            'source': self.source,
            'query': self.query,
            'total_found': self.total_found
        }


class BaseCrawler(ABC):
    """基础爬取器抽象类"""
    
    def __init__(self, config: CrawlerConfig = None):
        self.config = config or CrawlerConfig()
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'application/json, text/xml, text/html, */*',
            'Accept-Language': 'en-US,en;q=0.9,zh-CN;q=0.8,zh;q=0.7'
        })
        
        self._request_count = 0
        self._last_request_time = 0
        
        logger.info(f"{self.__class__.__name__} 初始化完成")
    
    def _enforce_rate_limit(self):
        """强制速率限制"""
        current_time = time.time()
        
        if self._last_request_time > 0:
            elapsed = current_time - self._last_request_time
            if elapsed < self.config.delay:
                wait_time = self.config.delay - elapsed
                logger.debug(f"速率限制: 等待 {wait_time:.2f} 秒")
                time.sleep(wait_time)
        
        self._last_request_time = time.time()
        self._request_count += 1
    
    @log_exception(logger=logger)
    @retry_on_exception(
        exceptions=(requests.RequestException, NetworkError),
        max_attempts=3,
        delay=2.0,
        backoff=2.0,
        logger=logger
    )
    def _make_request(self, url: str, params: Dict = None, 
                      method: str = 'GET') -> Optional[requests.Response]:
        """
        发送请求，包含重试机制和速率限制
        
        Args:
            url: 请求 URL
            params: 查询参数
            method: HTTP 方法
        
        Returns:
            Response 对象或 None
        """
        self._enforce_rate_limit()
        
        try:
            logger.debug(f"发送 {method} 请求: {url}")
            logger.debug(f"参数: {params}")
            
            if method.upper() == 'GET':
                response = self.session.get(
                    url, 
                    params=params, 
                    timeout=self.config.timeout
                )
            else:
                response = self.session.post(
                    url, 
                    data=params, 
                    timeout=self.config.timeout
                )
            
            logger.debug(f"响应状态码: {response.status_code}")
            
            response.raise_for_status()
            return response
            
        except requests.exceptions.Timeout as e:
            logger.error(f"请求超时: {e}")
            raise NetworkError(f"请求超时 (timeout={self.config.timeout}s)", {'url': url})
            
        except requests.exceptions.ConnectionError as e:
            logger.error(f"连接错误: {e}")
            raise NetworkError(f"无法连接到服务器", {'url': url, 'error': str(e)})
            
        except requests.exceptions.HTTPError as e:
            logger.error(f"HTTP 错误: {e}")
            if e.response.status_code == 429:
                raise NetworkError(
                    f"请求频率过高 (429)",
                    {'url': url, 'retry_after': e.response.headers.get('Retry-After')}
                )
            elif e.response.status_code == 404:
                raise DataProcessingError(f"资源不存在", {'url': url})
            else:
                raise NetworkError(f"HTTP 错误: {e.response.status_code}", {'url': url})
                
        except requests.RequestException as e:
            logger.error(f"请求异常: {e}")
            raise NetworkError(f"请求失败: {str(e)}", {'url': url})
    
    @abstractmethod
    def search(self, query: str, max_results: int = None) -> CrawlResult:
        """搜索文献"""
        pass
    
    @abstractmethod
    def fetch_paper_details(self, paper_id: str) -> Dict:
        """获取论文详细信息"""
        pass
    
    def __enter__(self):
        """上下文管理器入口"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.session.close()
        logger.debug(f"关闭会话，共发送 {self._request_count} 个请求")


class ArXivCrawler(BaseCrawler):
    """ArXiv 论文爬取器"""
    
    BASE_URL = "http://export.arxiv.org/api/query"
    CATEGORIES = [
        'cs.AI', 'cs.CL', 'cs.CV', 'cs.LG', 'cs.NE',
        'physics.ai', 'stat.ML', 'q-bio', 'q-fin'
    ]
    
    def __init__(self, config: CrawlerConfig = None):
        super().__init__(config)
        self._categories_map = {cat.lower(): cat for cat in self.CATEGORIES}
    
    @log_exception(logger=logger)
    def search(self, query: str, max_results: int = None) -> CrawlResult:
        """
        在 ArXiv 中搜索论文
        
        Args:
            query: 搜索关键词
            max_results: 最大结果数量
        
        Returns:
            CrawlResult 对象
        """
        if max_results is None:
            max_results = self.config.max_results
        
        logger.info(f"在 ArXiv 中搜索: {query}, 最大结果: {max_results}")
        
        try:
            search_query = self._build_search_query(query)
            
            params = {
                'search_query': search_query,
                'start': 0,
                'max_results': max_results,
                'sortBy': 'relevance',
                'sortOrder': 'descending'
            }
            
            response = self._make_request(self.BASE_URL, params)
            if not response:
                return CrawlResult(
                    success=False,
                    papers=[],
                    error_message="无法获取响应",
                    source='arxiv',
                    query=query
                )
            
            papers = self._parse_response(response.content)
            
            logger.info(f"从 ArXiv 获取到 {len(papers)} 篇论文")
            
            return CrawlResult(
                success=True,
                papers=papers,
                source='arxiv',
                query=query,
                total_found=len(papers)
            )
            
        except Exception as e:
            logger.error(f"ArXiv 搜索失败: {e}")
            return CrawlResult(
                success=False,
                papers=[],
                error_message=str(e),
                source='arxiv',
                query=query
            )
    
    def _build_search_query(self, query: str) -> str:
        """构建搜索查询"""
        if query.lower().startswith('cat:'):
            category = query[4:].strip()
            if category.lower() in self._categories_map:
                return f"cat:{self._categories_map[category.lower()]}"
            return f"cat:{category}"
        
        parts = []
        keywords = query.split()
        
        for kw in keywords:
            if ':' in kw:
                parts.append(kw)
            else:
                parts.append(f"all:{quote_plus(kw)}")
        
        return ' AND '.join(parts)
    
    def _parse_response(self, content: bytes) -> List[Dict]:
        """解析 XML 响应"""
        try:
            soup = BeautifulSoup(content, 'xml')
            entries = soup.find_all('entry')
            
            logger.debug(f"解析到 {len(entries)} 个条目")
            
            papers = []
            for entry in entries:
                paper = self._parse_entry(entry)
                if paper:
                    papers.append(paper)
            
            return papers
            
        except Exception as e:
            logger.error(f"解析 ArXiv 响应失败: {e}")
            logger.error(traceback.format_exc())
            raise DataProcessingError(f"无法解析 ArXiv 响应", {'error': str(e)})
    
    def _parse_entry(self, entry) -> Optional[Dict]:
        """解析单个条目"""
        try:
            paper_id = self._extract_text(entry, 'id')
            
            if not paper_id:
                return None
            
            paper = {
                'id': paper_id,
                'title': self._clean_text(self._extract_text(entry, 'title')),
                'summary': self._clean_text(self._extract_text(entry, 'summary')),
                'authors': [],
                'published': self._extract_text(entry, 'published'),
                'updated': self._extract_text(entry, 'updated'),
                'categories': [],
                'source': 'arxiv',
                'links': [],
                'doi': None,
                'comment': self._extract_text(entry, 'arxiv_comment'),
                'journal_ref': self._extract_text(entry, 'journal_ref'),
                'primary_category': None
            }
            
            for author in entry.find_all('author'):
                name = author.find('name')
                if name:
                    paper['authors'].append(name.text.strip())
            
            for cat in entry.find_all('category'):
                term = cat.get('term')
                if term:
                    paper['categories'].append(term)
                    if cat.get('primary') == 'true' or paper['primary_category'] is None:
                        paper['primary_category'] = term
            
            for link in entry.find_all('link'):
                href = link.get('href')
                if href:
                    paper['links'].append(href)
                    
                    rel = link.get('rel')
                    if rel == 'alternate':
                        paper['pdf_url'] = href.replace('/abs/', '/pdf/') + '.pdf'
            
            doi_match = re.search(r'10\.\d{4,}/[^\s]+', paper.get('summary', '') + paper.get('journal_ref', ''))
            if doi_match:
                paper['doi'] = doi_match.group()
            
            return paper
            
        except Exception as e:
            logger.warning(f"解析 ArXiv 条目失败: {e}")
            return None
    
    def _extract_text(self, element, tag: str) -> str:
        """提取文本"""
        found = element.find(tag)
        return found.text if found else ""
    
    def _clean_text(self, text: str) -> str:
        """清理文本"""
        if not text:
            return ""
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    @log_exception(logger=logger)
    def fetch_paper_details(self, paper_id: str) -> Dict:
        """获取论文详细信息"""
        logger.info(f"获取 ArXiv 论文详情: {paper_id}")
        
        arxiv_id = paper_id.replace('http://arxiv.org/abs/', '')
        arxiv_id = arxiv_id.replace('https://arxiv.org/abs/', '')
        arxiv_id = arxiv_id.replace('.pdf', '')
        
        params = {
            'id_list': arxiv_id,
            'max_results': 1
        }
        
        try:
            response = self._make_request(self.BASE_URL, params)
            if not response:
                return {}
            
            soup = BeautifulSoup(response.content, 'xml')
            entry = soup.find('entry')
            
            if entry:
                return self._parse_entry(entry) or {}
            
            return {}
            
        except Exception as e:
            logger.error(f"获取 ArXiv 论文详情失败: {e}")
            return {}


class PubMedCrawler(BaseCrawler):
    """PubMed 论文爬取器"""
    
    ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
    EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    
    def __init__(self, config: CrawlerConfig = None, api_key: str = None):
        super().__init__(config)
        self.api_key = api_key
        
        if not self.api_key:
            self.api_key = os.environ.get('PUBMED_API_KEY')
        
        if self.api_key:
            logger.info("使用 PubMed API Key")
        else:
            logger.warning("未提供 PubMed API Key，可能会受到速率限制")
    
    @log_exception(logger=logger)
    def search(self, query: str, max_results: int = None) -> CrawlResult:
        """
        在 PubMed 中搜索论文
        
        Args:
            query: 搜索关键词
            max_results: 最大结果数量
        
        Returns:
            CrawlResult 对象
        """
        if max_results is None:
            max_results = self.config.max_results
        
        logger.info(f"在 PubMed 中搜索: {query}, 最大结果: {max_results}")
        
        try:
            params = {
                'db': 'pubmed',
                'term': query,
                'retmax': max_results,
                'retmode': 'json',
                'sort': 'relevance'
            }
            
            if self.api_key:
                params['api_key'] = self.api_key
            
            if self.config.start_date:
                params['mindate'] = self.config.start_date.strftime('%Y/%m/%d')
            if self.config.end_date:
                params['maxdate'] = self.config.end_date.strftime('%Y/%m/%d')
            
            response = self._make_request(self.ESEARCH_URL, params)
            if not response:
                return CrawlResult(
                    success=False,
                    papers=[],
                    error_message="无法获取搜索响应",
                    source='pubmed',
                    query=query
                )
            
            data = response.json()
            esearchresult = data.get('esearchresult', {})
            id_list = esearchresult.get('idlist', [])
            count = int(esearchresult.get('count', 0))
            
            logger.debug(f"PubMed 搜索找到 {count} 条记录，获取 {len(id_list)} 个 ID")
            
            if not id_list:
                return CrawlResult(
                    success=True,
                    papers=[],
                    source='pubmed',
                    query=query,
                    total_found=count
                )
            
            papers = self._fetch_summaries(id_list)
            
            logger.info(f"从 PubMed 获取到 {len(papers)} 篇论文")
            
            return CrawlResult(
                success=True,
                papers=papers,
                source='pubmed',
                query=query,
                total_found=count
            )
            
        except json.JSONDecodeError as e:
            logger.error(f"解析 PubMed 搜索响应失败: {e}")
            return CrawlResult(
                success=False,
                papers=[],
                error_message=f"JSON 解析失败: {str(e)}",
                source='pubmed',
                query=query
            )
            
        except Exception as e:
            logger.error(f"PubMed 搜索失败: {e}")
            return CrawlResult(
                success=False,
                papers=[],
                error_message=str(e),
                source='pubmed',
                query=query
            )
    
    def _fetch_summaries(self, id_list: List[str]) -> List[Dict]:
        """获取论文摘要信息"""
        if not id_list:
            return []
        
        logger.debug(f"获取 {len(id_list)} 篇论文的摘要信息")
        
        papers = []
        
        batch_size = 100
        for i in range(0, len(id_list), batch_size):
            batch_ids = id_list[i:i + batch_size]
            
            params = {
                'db': 'pubmed',
                'id': ','.join(batch_ids),
                'retmode': 'json'
            }
            
            if self.api_key:
                params['api_key'] = self.api_key
            
            try:
                response = self._make_request(self.ESUMMARY_URL, params)
                if not response:
                    continue
                
                data = response.json()
                result = data.get('result', {})
                
                for paper_id in batch_ids:
                    paper_data = result.get(paper_id)
                    if paper_data and not isinstance(paper_data, str):
                        paper = self._parse_summary(paper_id, paper_data)
                        if paper:
                            papers.append(paper)
                            
            except Exception as e:
                logger.error(f"获取 PubMed 摘要失败 (batch {i//batch_size + 1}): {e}")
        
        return papers
    
    def _parse_summary(self, paper_id: str, data: Dict) -> Optional[Dict]:
        """解析摘要信息"""
        try:
            authors = []
            for author in data.get('authors', []):
                name = author.get('name', '')
                if name:
                    authors.append(name)
            
            sortpubdate = data.get('sortpubdate', '')
            pubdate = data.get('pubdate', '')
            
            paper = {
                'id': paper_id,
                'title': data.get('title', ''),
                'summary': '',
                'authors': authors,
                'published': sortpubdate or pubdate,
                'updated': data.get('lastauthor', ''),
                'categories': data.get('pubtype', []),
                'source': 'pubmed',
                'links': [f"https://pubmed.ncbi.nlm.nih.gov/{paper_id}/"],
                'journal': data.get('fulljournalname', ''),
                'volume': data.get('volume', ''),
                'issue': data.get('issue', ''),
                'pages': data.get('pages', ''),
                'doi': data.get('elocationid', ''),
                'pmc_id': None,
                'language': data.get('lang', [])
            }
            
            for article_id in data.get('articleids', []):
                id_type = article_id.get('idtype', '')
                id_value = article_id.get('value', '')
                
                if id_type == 'doi' and not paper['doi']:
                    paper['doi'] = id_value
                elif id_type == 'pmc':
                    paper['pmc_id'] = id_value
            
            return paper
            
        except Exception as e:
            logger.warning(f"解析 PubMed 摘要失败 (ID: {paper_id}): {e}")
            return None
    
    @log_exception(logger=logger)
    def fetch_paper_details(self, paper_id: str) -> Dict:
        """获取论文详细信息"""
        logger.info(f"获取 PubMed 论文详情: {paper_id}")
        
        params = {
            'db': 'pubmed',
            'id': paper_id,
            'retmode': 'xml',
            'rettype': 'abstract'
        }
        
        if self.api_key:
            params['api_key'] = self.api_key
        
        try:
            response = self._make_request(self.EFETCH_URL, params)
            if not response:
                return {}
            
            soup = BeautifulSoup(response.content, 'xml')
            article = soup.find('Article')
            
            if not article:
                return {}
            
            abstract_elem = article.find('Abstract')
            abstract = ''
            if abstract_elem:
                abstract_parts = []
                for para in abstract_elem.find_all('AbstractText'):
                    label = para.get('Label', '')
                    text = para.get_text(strip=True)
                    if label:
                        abstract_parts.append(f"**{label}**: {text}")
                    else:
                        abstract_parts.append(text)
                abstract = '\n\n'.join(abstract_parts)
            
            authors = []
            for author in article.find_all('Author'):
                lastname = author.find('LastName')
                forename = author.find('ForeName')
                if lastname and forename:
                    authors.append(f"{forename.text} {lastname.text}")
                elif lastname:
                    authors.append(lastname.text)
            
            journal_elem = article.find('Journal')
            journal = journal_elem.find('Title').text if journal_elem and journal_elem.find('Title') else ""
            
            title_elem = article.find('ArticleTitle')
            title = title_elem.text if title_elem else ""
            
            return {
                'id': paper_id,
                'title': title,
                'summary': abstract,
                'authors': authors,
                'published': self._extract_pub_date(article),
                'source': 'pubmed',
                'journal': journal,
                'links': [f"https://pubmed.ncbi.nlm.nih.gov/{paper_id}/"]
            }
            
        except Exception as e:
            logger.error(f"获取 PubMed 论文详情失败: {e}")
            return {}
    
    def _extract_pub_date(self, article) -> str:
        """提取发表日期"""
        pub_date = article.find('PubDate')
        if pub_date:
            year = pub_date.find('Year')
            month = pub_date.find('Month')
            day = pub_date.find('Day')
            
            date_parts = []
            if year:
                date_parts.append(year.text)
            if month:
                month_text = month.text
                if month_text.isdigit():
                    date_parts.append(f"{int(month_text):02d}")
                else:
                    month_map = {
                        'Jan': '01', 'Feb': '02', 'Mar': '03', 'Apr': '04',
                        'May': '05', 'Jun': '06', 'Jul': '07', 'Aug': '08',
                        'Sep': '09', 'Oct': '10', 'Nov': '11', 'Dec': '12'
                    }
                    date_parts.append(month_map.get(month_text[:3], month_text))
            if day:
                date_parts.append(f"{int(day.text):02d}")
            
            return '-'.join(date_parts) if date_parts else ""
        return ""


class DocumentLoader:
    """文档加载器 - 统一管理多种爬取源"""
    
    def __init__(self, config: CrawlerConfig = None, crawlers: Dict[str, BaseCrawler] = None):
        self.config = config or CrawlerConfig()
        self.crawlers = crawlers or {}
        
        if not self.crawlers:
            self._init_default_crawlers()
        
        logger.info(f"文档加载器初始化完成，支持 {len(self.crawlers)} 个数据源")
    
    def _init_default_crawlers(self):
        """初始化默认爬取器"""
        if 'arxiv' in self.config.sources:
            self.crawlers['arxiv'] = ArXivCrawler(self.config)
        
        if 'pubmed' in self.config.sources:
            self.crawlers['pubmed'] = PubMedCrawler(self.config)
        
        logger.info(f"已初始化爬取器: {list(self.crawlers.keys())}")
    
    @log_exception(logger=logger)
    def search_all(self, query: str, sources: List[str] = None, 
                   max_results: int = None) -> Tuple[List[Dict], List[CrawlResult]]:
        """
        在多个数据源中搜索论文
        
        Args:
            query: 搜索关键词
            sources: 数据源列表，如 ['arxiv', 'pubmed']，默认为全部
            max_results: 每个数据源的最大结果数量
        
        Returns:
            (合并后的论文列表, 各数据源的爬取结果列表)
        """
        if sources is None:
            sources = list(self.crawlers.keys())
        
        if max_results is None:
            max_results = self.config.max_results
        
        logger.info(f"在数据源 {sources} 中搜索: {query}, 每源最大结果: {max_results}")
        
        all_papers = []
        all_results = []
        
        for source in sources:
            if source not in self.crawlers:
                logger.warning(f"未知的数据源: {source}")
                continue
            
            logger.info(f"正在从 {source} 搜索论文...")
            
            crawler = self.crawlers[source]
            result = crawler.search(query, max_results)
            
            all_results.append(result)
            
            if result.success and result.papers:
                all_papers.extend(result.papers)
                logger.info(f"从 {source} 获取到 {len(result.papers)} 篇论文")
            else:
                logger.warning(f"从 {source} 获取论文失败: {result.error_message}")
        
        logger.info(f"总共获取到 {len(all_papers)} 篇论文")
        
        return all_papers, all_results
    
    def search_with_config(self, query: str, config: Dict = None) -> Tuple[List[Dict], List[CrawlResult]]:
        """
        使用自定义配置搜索
        
        Args:
            query: 搜索关键词
            config: 自定义配置
        
        Returns:
            (论文列表, 爬取结果列表)
        """
        if config:
            temp_config = CrawlerConfig(**{**self.config.__dict__, **config})
            
            temp_crawlers = {}
            if 'arxiv' in config.get('sources', self.config.sources):
                temp_crawlers['arxiv'] = ArXivCrawler(temp_config)
            if 'pubmed' in config.get('sources', self.config.sources):
                temp_crawlers['pubmed'] = PubMedCrawler(temp_config)
            
            temp_loader = DocumentLoader(temp_config, temp_crawlers)
            return temp_loader.search_all(query, config.get('sources'), config.get('max_results'))
        
        return self.search_all(query)
    
    def get_crawler(self, source: str) -> Optional[BaseCrawler]:
        """获取指定数据源的爬取器"""
        return self.crawlers.get(source)
    
    def get_available_sources(self) -> List[str]:
        """获取可用的数据源列表"""
        return list(self.crawlers.keys())
    
    @safe_execute(logger=logger, default_return=None)
    def save_results(self, papers: List[Dict], output_path: str, 
                     metadata: Dict = None):
        """
        保存搜索结果到文件
        
        Args:
            papers: 论文列表
            output_path: 输出文件路径
            metadata: 额外元数据
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        output_data = {
            'saved_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'total_papers': len(papers),
            'papers': papers,
            'metadata': metadata or {}
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"结果已保存到: {output_path}")
        logger.info(f"共保存 {len(papers)} 篇论文")
    
    @safe_execute(logger=logger, default_return=[])
    def load_results(self, input_path: str) -> List[Dict]:
        """
        从文件加载搜索结果
        
        Args:
            input_path: 输入文件路径
        
        Returns:
            论文列表
        """
        if not os.path.exists(input_path):
            logger.warning(f"文件不存在: {input_path}")
            return []
        
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        papers = data.get('papers', [])
        logger.info(f"从 {input_path} 加载了 {len(papers)} 篇论文")
        
        return papers
    
    def deduplicate_papers(self, papers: List[Dict], 
                            keys: List[str] = None) -> List[Dict]:
        """
        论文去重
        
        Args:
            papers: 论文列表
            keys: 去重键列表
        
        Returns:
            去重后的论文列表
        """
        if keys is None:
            keys = ['id', 'title']
        
        seen = set()
        unique_papers = []
        
        for paper in papers:
            key_parts = []
            for key in keys:
                value = paper.get(key, '')
                if value:
                    if isinstance(value, list):
                        value = str(sorted(value))
                    key_parts.append(str(value).lower().strip())
            
            key = '|'.join(key_parts)
            
            if key and key not in seen:
                seen.add(key)
                unique_papers.append(paper)
        
        logger.info(f"去重后: {len(unique_papers)} 篇 (原: {len(papers)})")
        return unique_papers
    
    def filter_papers(self, papers: List[Dict], 
                      min_abstract_length: int = 50,
                      required_authors: bool = False) -> List[Dict]:
        """
        过滤论文
        
        Args:
            papers: 论文列表
            min_abstract_length: 最小摘要长度
            required_authors: 是否必须有作者
        
        Returns:
            过滤后的论文列表
        """
        filtered = []
        
        for paper in papers:
            if required_authors and not paper.get('authors'):
                continue
            
            abstract = paper.get('summary', '')
            if len(abstract) < min_abstract_length:
                continue
            
            filtered.append(paper)
        
        logger.info(f"过滤后: {len(filtered)} 篇 (原: {len(papers)})")
        return filtered
    
    def __enter__(self):
        """上下文管理器入口"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        for crawler in self.crawlers.values():
            try:
                crawler.session.close()
            except Exception as e:
                logger.warning(f"关闭爬取器会话失败: {e}")
