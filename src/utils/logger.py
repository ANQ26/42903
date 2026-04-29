import os
import sys
import logging
import traceback
from datetime import datetime
from typing import Optional, Dict, Any
from functools import wraps
from pathlib import Path


class LogFormatter(logging.Formatter):
    """自定义日志格式器"""
    
    COLORS = {
        'DEBUG': '\033[94m',
        'INFO': '\033[92m',
        'WARNING': '\033[93m',
        'ERROR': '\033[91m',
        'CRITICAL': '\033[95m',
        'RESET': '\033[0m'
    }
    
    def __init__(self, include_color: bool = True):
        super().__init__(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        self.include_color = include_color
    
    def format(self, record):
        log_message = super().format(record)
        
        if self.include_color and sys.stdout.isatty():
            levelname = record.levelname
            if levelname in self.COLORS:
                log_message = f"{self.COLORS[levelname]}{log_message}{self.COLORS['RESET']}"
        
        return log_message


def setup_logger(
    name: str = 'literature_review',
    log_level: str = 'INFO',
    log_file: Optional[str] = None,
    include_console: bool = True,
    include_color: bool = True
) -> logging.Logger:
    """
    设置日志器
    
    Args:
        name: 日志器名称
        log_level: 日志级别 (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: 日志文件路径（可选）
        include_console: 是否输出到控制台
        include_color: 是否在控制台使用颜色
    
    Returns:
        配置好的日志器
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, log_level.upper()))
    
    if logger.handlers:
        logger.handlers.clear()
    
    formatter = LogFormatter(include_color=include_color)
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    if include_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, log_level.upper()))
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    if log_file:
        try:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            
            file_handler = logging.FileHandler(log_file, encoding='utf-8')
            file_handler.setLevel(getattr(logging, log_level.upper()))
            file_handler.setFormatter(file_formatter)
            logger.addHandler(file_handler)
            
        except Exception as e:
            print(f"无法创建日志文件: {e}")
    
    return logger


_default_logger: Optional[logging.Logger] = None


def get_logger() -> logging.Logger:
    """获取默认日志器"""
    global _default_logger
    
    if _default_logger is None:
        _default_logger = setup_logger()
    
    return _default_logger


def set_logger(logger: logging.Logger):
    """设置默认日志器"""
    global _default_logger
    _default_logger = logger


class BaseException(Exception):
    """系统基础异常类"""
    
    def __init__(self, message: str, error_code: str = "UNKNOWN_ERROR", details: Dict[str, Any] = None):
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.details = details or {}
        self.timestamp = datetime.now().isoformat()
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'error_code': self.error_code,
            'message': self.message,
            'details': self.details,
            'timestamp': self.timestamp
        }
    
    def __str__(self) -> str:
        return f"[{self.error_code}] {self.message}"


class ConfigurationError(BaseException):
    """配置错误"""
    
    def __init__(self, message: str, details: Dict[str, Any] = None):
        super().__init__(message, "CONFIGURATION_ERROR", details)


class CrawlerError(BaseException):
    """爬取器错误"""
    
    def __init__(self, message: str, source: str = None, details: Dict[str, Any] = None):
        details = details or {}
        if source:
            details['source'] = source
        super().__init__(message, "CRAWLER_ERROR", details)


class NetworkError(CrawlerError):
    """网络错误"""
    
    def __init__(self, message: str, url: str = None, details: Dict[str, Any] = None):
        details = details or {}
        if url:
            details['url'] = url
        super().__init__(message, "network", details)
        self.error_code = "NETWORK_ERROR"


class DataProcessingError(BaseException):
    """数据处理错误"""
    
    def __init__(self, message: str, stage: str = None, details: Dict[str, Any] = None):
        details = details or {}
        if stage:
            details['stage'] = stage
        super().__init__(message, "DATA_PROCESSING_ERROR", details)


class ModelError(BaseException):
    """模型错误"""
    
    def __init__(self, message: str, model_name: str = None, details: Dict[str, Any] = None):
        details = details or {}
        if model_name:
            details['model_name'] = model_name
        super().__init__(message, "MODEL_ERROR", details)


class RAGError(BaseException):
    """RAG 系统错误"""
    
    def __init__(self, message: str, stage: str = None, details: Dict[str, Any] = None):
        details = details or {}
        if stage:
            details['stage'] = stage
        super().__init__(message, "RAG_ERROR", details)


class KnowledgeGraphError(BaseException):
    """知识图谱错误"""
    
    def __init__(self, message: str, operation: str = None, details: Dict[str, Any] = None):
        details = details or {}
        if operation:
            details['operation'] = operation
        super().__init__(message, "KNOWLEDGE_GRAPH_ERROR", details)


def log_exception(logger: logging.Logger = None, level: str = 'ERROR'):
    """
    异常记录装饰器
    
    Args:
        logger: 日志器
        level: 日志级别
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                log = logger or get_logger()
                log_method = getattr(log, level.lower(), log.error)
                
                log_method(f"函数 {func.__name__} 发生异常: {e}")
                log_method(f"异常堆栈: {traceback.format_exc()}")
                
                raise
        
        return wrapper
    
    return decorator


def safe_execute(default_return=None, logger: logging.Logger = None, reraise: bool = False):
    """
    安全执行装饰器
    
    Args:
        default_return: 异常时的默认返回值
        logger: 日志器
        reraise: 是否重新抛出异常
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                log = logger or get_logger()
                log.warning(f"函数 {func.__name__} 执行失败: {e}")
                log.debug(f"异常详情: {traceback.format_exc()}")
                
                if reraise:
                    raise
                
                return default_return
        
        return wrapper
    
    return decorator


def retry_on_exception(
    max_attempts: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: tuple = (Exception,),
    logger: logging.Logger = None
):
    """
    重试装饰器
    
    Args:
        max_attempts: 最大尝试次数
        delay: 初始延迟（秒）
        backoff: 延迟倍增因子
        exceptions: 需要重试的异常类型
        logger: 日志器
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            log = logger or get_logger()
            current_delay = delay
            
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    if attempt == max_attempts:
                        log.error(f"函数 {func.__name__} 在 {max_attempts} 次尝试后失败: {e}")
                        raise
                    
                    log.warning(
                        f"函数 {func.__name__} 第 {attempt} 次尝试失败: {e}, "
                        f"{current_delay} 秒后重试..."
                    )
                    
                    import time
                    time.sleep(current_delay)
                    current_delay *= backoff
            
            return None
        
        return wrapper
    
    return decorator


class ErrorHandler:
    """错误处理器"""
    
    @staticmethod
    def handle_error(error: Exception, context: str = "", logger: logging.Logger = None) -> Dict[str, Any]:
        """
        处理错误
        
        Args:
            error: 异常对象
            context: 上下文描述
            logger: 日志器
        
        Returns:
            错误信息字典
        """
        log = logger or get_logger()
        
        error_info = {
            'success': False,
            'context': context,
            'error_type': type(error).__name__,
            'error_message': str(error),
            'timestamp': datetime.now().isoformat()
        }
        
        if isinstance(error, BaseException):
            error_info['error_code'] = error.error_code
            error_info['details'] = error.details
        
        log.error(f"[{context}] {type(error).__name__}: {error}")
        log.debug(f"异常堆栈: {traceback.format_exc()}")
        
        return error_info
    
    @staticmethod
    def wrap_result(success: bool, data: Any = None, error: Dict = None) -> Dict[str, Any]:
        """
        包装结果
        
        Args:
            success: 是否成功
            data: 数据
            error: 错误信息
        
        Returns:
            统一格式的结果字典
        """
        result = {
            'success': success,
            'timestamp': datetime.now().isoformat()
        }
        
        if data is not None:
            result['data'] = data
        
        if error is not None:
            result['error'] = error
        
        return result
