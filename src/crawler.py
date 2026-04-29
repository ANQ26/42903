from abc import ABC, abstractmethod
from typing import List, Dict, Optional
import requests
from bs4 import BeautifulSoup
from urllib.parse import quote_plus
import time
import json
import os


class BaseCrawler(ABC):
    """基础爬取器抽象类"""
    
    def __init__(self, delay: float = 1.0, max_retries: int = 3):
        self.delay = delay
        self.max_retries = max_retries
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })
    
    def _make_request(self, url: str, params: Dict = None) -> Optional[requests.Response]:
        """发送请求，包含重试机制"""
        for attempt in range(self.max_retries):
            try:
                response = self.session.get(url, params=params, timeout=30)
                response.raise_for_status()
                time.sleep(self.delay)
                return response
            except requests.RequestException as e:
                if attempt < self.max_retries - 1:
                    wait_time = (attempt + 1) * 2
                    print(f"请求失败，{wait_time}秒后重试... (尝试 {attempt + 1}/{self.max_retries})")
                    time.sleep(wait_time)
                else:
                    print(f"请求失败: {e}")
                    return None
        return None
    
    @abstractmethod
    def search(self, query: str, max_results: int = 10) -> List[Dict]:
        """搜索文献"""
        pass
    
    @abstractmethod
    def fetch_paper_details(self, paper_id: str) -> Dict:
        """获取论文详细信息"""
        pass


class ArXivCrawler(BaseCrawler):
    """ArXiv 论文爬取器"""
    
    BASE_URL = "http://export.arxiv.org/api/query"
    
    def __init__(self, delay: float = 1.0, max_retries: int = 3):
        super().__init__(delay, max_retries)
    
    def search(self, query: str, max_results: int = 10) -> List[Dict]:
        """
        在 ArXiv 中搜索论文
        
        Args:
            query: 搜索关键词
            max_results: 最大结果数量
        
        Returns:
            论文列表
        """
        params = {
            'search_query': f'all:{quote_plus(query)}',
            'start': 0,
            'max_results': max_results,
            'sortBy': 'relevance',
            'sortOrder': 'descending'
        }
        
        response = self._make_request(self.BASE_URL, params)
        if not response:
            return []
        
        soup = BeautifulSoup(response.content, 'xml')
        entries = soup.find_all('entry')
        
        papers = []
        for entry in entries:
            paper = {
                'id': self._extract_text(entry, 'id'),
                'title': self._extract_text(entry, 'title'),
                'summary': self._extract_text(entry, 'summary'),
                'authors': [author.find('name').text for author in entry.find_all('author') if author.find('name')],
                'published': self._extract_text(entry, 'published'),
                'updated': self._extract_text(entry, 'updated'),
                'categories': [cat.get('term') for cat in entry.find_all('category')],
                'source': 'arxiv',
                'links': [link.get('href') for link in entry.find_all('link')]
            }
            papers.append(paper)
        
        return papers
    
    def fetch_paper_details(self, paper_id: str) -> Dict:
        """获取论文详细信息"""
        arxiv_id = paper_id.replace('http://arxiv.org/abs/', '')
        params = {
            'id_list': arxiv_id,
            'max_results': 1
        }
        
        response = self._make_request(self.BASE_URL, params)
        if not response:
            return {}
        
        soup = BeautifulSoup(response.content, 'xml')
        entry = soup.find('entry')
        if not entry:
            return {}
        
        return {
            'id': self._extract_text(entry, 'id'),
            'title': self._extract_text(entry, 'title'),
            'summary': self._extract_text(entry, 'summary'),
            'authors': [author.find('name').text for author in entry.find_all('author') if author.find('name')],
            'published': self._extract_text(entry, 'published'),
            'updated': self._extract_text(entry, 'updated'),
            'categories': [cat.get('term') for cat in entry.find_all('category')],
            'source': 'arxiv',
            'links': [link.get('href') for link in entry.find_all('link')]
        }
    
    def _extract_text(self, element, tag: str) -> str:
        """提取文本"""
        found = element.find(tag)
        return found.text.strip() if found else ""


class PubMedCrawler(BaseCrawler):
    """PubMed 论文爬取器"""
    
    ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
    EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    
    def __init__(self, delay: float = 1.0, max_retries: int = 3, api_key: str = None):
        super().__init__(delay, max_retries)
        self.api_key = api_key
    
    def search(self, query: str, max_results: int = 10) -> List[Dict]:
        """
        在 PubMed 中搜索论文
        
        Args:
            query: 搜索关键词
            max_results: 最大结果数量
        
        Returns:
            论文列表
        """
        params = {
            'db': 'pubmed',
            'term': query,
            'retmax': max_results,
            'retmode': 'json'
        }
        if self.api_key:
            params['api_key'] = self.api_key
        
        response = self._make_request(self.ESEARCH_URL, params)
        if not response:
            return []
        
        try:
            data = response.json()
            id_list = data.get('esearchresult', {}).get('idlist', [])
        except json.JSONDecodeError:
            return []
        
        if not id_list:
            return []
        
        return self._fetch_summaries(id_list)
    
    def _fetch_summaries(self, id_list: List[str]) -> List[Dict]:
        """获取论文摘要信息"""
        params = {
            'db': 'pubmed',
            'id': ','.join(id_list),
            'retmode': 'json'
        }
        if self.api_key:
            params['api_key'] = self.api_key
        
        response = self._make_request(self.ESUMMARY_URL, params)
        if not response:
            return []
        
        try:
            data = response.json()
            result = data.get('result', {})
        except json.JSONDecodeError:
            return []
        
        papers = []
        for paper_id in id_list:
            paper_data = result.get(paper_id, {})
            if not paper_data:
                continue
            
            authors = []
            for author in paper_data.get('authors', []):
                name = author.get('name', '')
                if name:
                    authors.append(name)
            
            paper = {
                'id': paper_id,
                'title': paper_data.get('title', ''),
                'summary': '',
                'authors': authors,
                'published': paper_data.get('sortpubdate', ''),
                'updated': paper_data.get('lastauthor', ''),
                'categories': [paper_data.get('pubtype', [])],
                'source': 'pubmed',
                'links': [f"https://pubmed.ncbi.nlm.nih.gov/{paper_id}/"],
                'journal': paper_data.get('fulljournalname', ''),
                'volume': paper_data.get('volume', ''),
                'issue': paper_data.get('issue', ''),
                'pages': paper_data.get('pages', '')
            }
            papers.append(paper)
        
        return papers
    
    def fetch_paper_details(self, paper_id: str) -> Dict:
        """获取论文详细信息"""
        params = {
            'db': 'pubmed',
            'id': paper_id,
            'retmode': 'xml'
        }
        if self.api_key:
            params['api_key'] = self.api_key
        
        response = self._make_request(self.EFETCH_URL, params)
        if not response:
            return {}
        
        soup = BeautifulSoup(response.content, 'xml')
        article = soup.find('Article')
        if not article:
            return {}
        
        abstract_elem = article.find('Abstract')
        abstract = abstract_elem.get_text(strip=True) if abstract_elem else ""
        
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
        
        return {
            'id': paper_id,
            'title': article.find('ArticleTitle').text if article.find('ArticleTitle') else "",
            'summary': abstract,
            'authors': authors,
            'published': self._extract_pub_date(article),
            'source': 'pubmed',
            'journal': journal,
            'links': [f"https://pubmed.ncbi.nlm.nih.gov/{paper_id}/"]
        }
    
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
                date_parts.append(month.text)
            if day:
                date_parts.append(day.text)
            
            return '-'.join(date_parts) if date_parts else ""
        return ""


class DocumentLoader:
    """文档加载器 - 统一管理多种爬取源"""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.crawlers = {
            'arxiv': ArXivCrawler(
                delay=self.config.get('delay', 1.0),
                max_retries=self.config.get('max_retries', 3)
            ),
            'pubmed': PubMedCrawler(
                delay=self.config.get('delay', 1.0),
                max_retries=self.config.get('max_retries', 3),
                api_key=self.config.get('pubmed_api_key')
            )
        }
    
    def search_all(self, query: str, sources: List[str] = None, max_results: int = 10) -> List[Dict]:
        """
        在多个数据源中搜索论文
        
        Args:
            query: 搜索关键词
            sources: 数据源列表，如 ['arxiv', 'pubmed']，默认为全部
            max_results: 每个数据源的最大结果数量
        
        Returns:
            合并后的论文列表
        """
        if sources is None:
            sources = list(self.crawlers.keys())
        
        all_papers = []
        for source in sources:
            if source not in self.crawlers:
                print(f"未知的数据源: {source}")
                continue
            
            print(f"正在从 {source} 搜索论文...")
            papers = self.crawlers[source].search(query, max_results)
            all_papers.extend(papers)
            print(f"从 {source} 获取到 {len(papers)} 篇论文")
        
        return all_papers
    
    def get_crawler(self, source: str) -> Optional[BaseCrawler]:
        """获取指定数据源的爬取器"""
        return self.crawlers.get(source)
    
    def save_results(self, papers: List[Dict], output_path: str):
        """
        保存搜索结果到文件
        
        Args:
            papers: 论文列表
            output_path: 输出文件路径
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(papers, f, ensure_ascii=False, indent=2)
        
        print(f"结果已保存到: {output_path}")
    
    def load_results(self, input_path: str) -> List[Dict]:
        """
        从文件加载搜索结果
        
        Args:
            input_path: 输入文件路径
        
        Returns:
            论文列表
        """
        if not os.path.exists(input_path):
            print(f"文件不存在: {input_path}")
            return []
        
        with open(input_path, 'r', encoding='utf-8') as f:
            return json.load(f)
