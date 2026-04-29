import os
import sys
import json
import re
import traceback
from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.utils import (
    get_logger,
    ModelError,
    safe_execute,
    retry_on_exception,
    log_exception,
    ErrorHandler
)
from src.config import (
    LLMConfig,
    PromptTemplate,
    DomainTemplate,
    get_template_manager
)

logger = get_logger()


@dataclass
class GenerationResult:
    """生成结果"""
    text: str = ""
    success: bool = True
    error: Optional[str] = None
    model: str = ""
    tokens_used: int = 0
    finish_reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'text': self.text,
            'success': self.success,
            'error': self.error,
            'model': self.model,
            'tokens_used': self.tokens_used,
            'finish_reason': self.finish_reason,
            'metadata': self.metadata
        }


class BaseLLMProvider(ABC):
    """LLM 提供者基类"""
    
    def __init__(self, config: LLMConfig = None):
        self.config = config or LLMConfig()
        self._initialized = False
        self._model = None
        self._tokenizer = None
    
    @abstractmethod
    def generate(
        self,
        prompt: str,
        max_tokens: int = None,
        temperature: float = None,
        top_p: float = None,
        **kwargs
    ) -> GenerationResult:
        """生成文本"""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """检查提供者是否可用"""
        pass
    
    def generate_batch(
        self,
        prompts: List[str],
        max_workers: int = 3,
        **kwargs
    ) -> List[GenerationResult]:
        """批量生成"""
        results = []
        
        for prompt in prompts:
            try:
                result = self.generate(prompt, **kwargs)
                results.append(result)
            except Exception as e:
                logger.error(f"批量生成失败: {e}")
                results.append(GenerationResult(
                    text="",
                    success=False,
                    error=str(e)
                ))
        
        return results
    
    def _get_generation_params(
        self,
        max_tokens: int = None,
        temperature: float = None,
        top_p: float = None,
        **kwargs
    ) -> Dict[str, Any]:
        """获取生成参数"""
        return {
            'max_tokens': max_tokens if max_tokens is not None else self.config.max_new_tokens,
            'temperature': temperature if temperature is not None else self.config.temperature,
            'top_p': top_p if top_p is not None else self.config.top_p,
            'top_k': kwargs.get('top_k', self.config.top_k),
            'repetition_penalty': kwargs.get('repetition_penalty', self.config.repetition_penalty),
            'do_sample': kwargs.get('do_sample', self.config.do_sample),
            'num_beams': kwargs.get('num_beams', self.config.num_beams),
        }


class HuggingFaceProvider(BaseLLMProvider):
    """HuggingFace 模型提供者"""
    
    def __init__(self, config: LLMConfig = None):
        super().__init__(config)
        self._device = config.device if config else 'cpu'
    
    @log_exception(logger=logger)
    def _initialize(self):
        """延迟初始化"""
        if self._initialized:
            return
        
        logger.info(f"正在加载 HuggingFace 模型: {self.config.model_name}")
        
        try:
            from transformers import (
                AutoTokenizer,
                AutoModelForCausalLM,
                pipeline,
                BitsAndBytesConfig
            )
        except ImportError as e:
            logger.error(f"transformers 未安装: {e}")
            raise ModelError(
                "transformers 库未安装，请运行: pip install transformers",
                model_name=self.config.model_name
            )
        
        model_kwargs = {}
        tokenizer_kwargs = {}
        
        if self.config.load_in_8bit or self.config.load_in_4bit:
            try:
                bnb_config = BitsAndBytesConfig(
                    load_in_8bit=self.config.load_in_8bit,
                    load_in_4bit=self.config.load_in_4bit,
                    bnb_4bit_compute_dtype=self.config.bnb_4bit_compute_dtype,
                    bnb_4bit_use_double_quant=self.config.bnb_4bit_use_double_quant,
                    bnb_4bit_quant_type=self.config.bnb_4bit_quant_type
                )
                model_kwargs['quantization_config'] = bnb_config
                model_kwargs['device_map'] = self.config.device_map or 'auto'
                logger.info("已启用量化加载")
            except ImportError:
                logger.warning("bitsandbytes 未安装，将不使用量化")
        
        model_kwargs['trust_remote_code'] = self.config.trust_remote_code
        model_kwargs['low_cpu_mem_usage'] = self.config.low_cpu_mem_usage
        
        if self.config.use_auth_token:
            tokenizer_kwargs['token'] = self.config.use_auth_token
            model_kwargs['token'] = self.config.use_auth_token
        
        try:
            model_name = self.config.model_path or self.config.model_name
            
            logger.info(f"加载 tokenizer: {model_name}")
            self._tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                **tokenizer_kwargs
            )
            
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
                logger.info("已设置 pad_token 为 eos_token")
            
            logger.info(f"加载模型: {model_name}")
            self._model = AutoModelForCausalLM.from_pretrained(
                model_name,
                **model_kwargs
            )
            
            if self.config.use_peft and self.config.peft_model_path:
                try:
                    from peft import PeftModel
                    
                    logger.info(f"加载 PEFT 适配器: {self.config.peft_model_path}")
                    self._model = PeftModel.from_pretrained(
                        self._model,
                        self.config.peft_model_path
                    )
                except ImportError:
                    logger.warning("peft 未安装，无法加载适配器")
            
            if 'device_map' not in model_kwargs and self._device != 'cpu':
                self._model = self._model.to(self._device)
            
            self._model.eval()
            
            self._initialized = True
            logger.info(f"模型加载完成: {model_name}")
            
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            logger.error(traceback.format_exc())
            raise ModelError(
                f"无法加载模型 {self.config.model_name}: {e}",
                model_name=self.config.model_name,
                details={'error': str(e)}
            )
    
    def is_available(self) -> bool:
        """检查是否可用"""
        try:
            import transformers
            return True
        except ImportError:
            return False
    
    @retry_on_exception(
        max_attempts=3,
        delay=1.0,
        exceptions=(Exception,),
        logger=logger
    )
    def generate(
        self,
        prompt: str,
        max_tokens: int = None,
        temperature: float = None,
        top_p: float = None,
        **kwargs
    ) -> GenerationResult:
        """生成文本"""
        try:
            self._initialize()
            
            params = self._get_generation_params(max_tokens, temperature, top_p, **kwargs)
            
            if self.config.default_system_prompt:
                prompt = f"{self.config.default_system_prompt}\n\n{prompt}"
            
            logger.debug(f"生成 prompt: {prompt[:200]}...")
            
            inputs = self._tokenizer(
                prompt,
                return_tensors='pt',
                truncation=True,
                max_length=4096 - params['max_tokens']
            )
            
            if 'device_map' not in getattr(self._model, 'hf_device_map', {}) and self._device != 'cpu':
                inputs = {k: v.to(self._device) for k, v in inputs.items()}
            
            gen_kwargs = {
                'max_new_tokens': params['max_tokens'],
                'temperature': params['temperature'],
                'top_p': params['top_p'],
                'top_k': params['top_k'],
                'repetition_penalty': params['repetition_penalty'],
                'do_sample': params['do_sample'] and params['temperature'] > 0,
                'pad_token_id': self._tokenizer.pad_token_id,
                'eos_token_id': self._tokenizer.eos_token_id,
            }
            
            if params['num_beams'] > 1:
                gen_kwargs['num_beams'] = params['num_beams']
                gen_kwargs['early_stopping'] = self.config.early_stopping
            
            with open('/dev/null', 'w') if sys.platform != 'win32' else open('nul', 'w') as devnull:
                outputs = self._model.generate(**inputs, **gen_kwargs)
            
            input_length = inputs['input_ids'].shape[1]
            generated_ids = outputs[0][input_length:]
            
            generated_text = self._tokenizer.decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )
            
            tokens_used = len(outputs[0])
            
            logger.debug(f"生成结果: {generated_text[:200]}...")
            
            return GenerationResult(
                text=generated_text.strip(),
                success=True,
                model=self.config.model_name,
                tokens_used=tokens_used,
                finish_reason='stop' if len(generated_ids) < params['max_tokens'] else 'length'
            )
            
        except Exception as e:
            logger.error(f"生成失败: {e}")
            logger.error(traceback.format_exc())
            return GenerationResult(
                text="",
                success=False,
                error=str(e),
                model=self.config.model_name
            )


class OpenAICompatibleProvider(BaseLLMProvider):
    """OpenAI 兼容 API 提供者"""
    
    def __init__(self, config: LLMConfig = None, api_key: str = None, base_url: str = None):
        super().__init__(config)
        self.api_key = api_key or os.environ.get('OPENAI_API_KEY', '')
        self.base_url = base_url or os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1')
        self._client = None
    
    def _initialize(self):
        """初始化客户端"""
        if self._initialized:
            return
        
        try:
            from openai import OpenAI
            
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url
            )
            
            self._initialized = True
            logger.info(f"OpenAI 兼容客户端已初始化: {self.base_url}")
            
        except ImportError as e:
            logger.error(f"openai 库未安装: {e}")
            raise ModelError(
                "openai 库未安装，请运行: pip install openai",
                model_name=self.config.model_name
            )
    
    def is_available(self) -> bool:
        """检查是否可用"""
        try:
            import openai
            return True
        except ImportError:
            return False
    
    @retry_on_exception(
        max_attempts=3,
        delay=2.0,
        exceptions=(Exception,),
        logger=logger
    )
    def generate(
        self,
        prompt: str,
        max_tokens: int = None,
        temperature: float = None,
        top_p: float = None,
        **kwargs
    ) -> GenerationResult:
        """生成文本"""
        try:
            self._initialize()
            
            params = self._get_generation_params(max_tokens, temperature, top_p, **kwargs)
            
            messages = []
            if self.config.default_system_prompt:
                messages.append({
                    'role': 'system',
                    'content': self.config.default_system_prompt
                })
            messages.append({
                'role': 'user',
                'content': prompt
            })
            
            logger.debug(f"调用 OpenAI API: {self.config.model_name}")
            
            response = self._client.chat.completions.create(
                model=self.config.model_name,
                messages=messages,
                max_tokens=params['max_tokens'],
                temperature=params['temperature'],
                top_p=params['top_p'],
            )
            
            generated_text = response.choices[0].message.content
            tokens_used = response.usage.total_tokens if response.usage else 0
            finish_reason = response.choices[0].finish_reason
            
            logger.debug(f"API 生成结果: {generated_text[:200]}...")
            
            return GenerationResult(
                text=generated_text.strip(),
                success=True,
                model=self.config.model_name,
                tokens_used=tokens_used,
                finish_reason=finish_reason
            )
            
        except Exception as e:
            logger.error(f"API 调用失败: {e}")
            logger.error(traceback.format_exc())
            return GenerationResult(
                text="",
                success=False,
                error=str(e),
                model=self.config.model_name
            )


class RuleBasedProvider(BaseLLMProvider):
    """基于规则的提供者（降级方案）"""
    
    def __init__(self, config: LLMConfig = None):
        super().__init__(config)
        self._initialized = True
        logger.info("使用基于规则的提供者（降级方案）")
    
    def is_available(self) -> bool:
        """始终可用"""
        return True
    
    def generate(
        self,
        prompt: str,
        max_tokens: int = None,
        temperature: float = None,
        top_p: float = None,
        **kwargs
    ) -> GenerationResult:
        """基于规则生成"""
        logger.warning("使用基于规则的降级生成，结果可能不够准确")
        logger.warning("建议安装 transformers 或配置 API 以获得更好的效果")
        
        prompt_lower = prompt.lower()
        
        if '摘要' in prompt_lower or 'summarize' in prompt_lower:
            result = self._generate_summary(prompt)
        elif '关键' in prompt_lower or 'key' in prompt_lower:
            result = self._generate_key_points(prompt)
        elif '对比' in prompt_lower or 'compare' in prompt_lower:
            result = self._generate_comparison(prompt)
        elif '综述' in prompt_lower or 'review' in prompt_lower or '引言' in prompt_lower:
            result = self._generate_review_section(prompt)
        else:
            result = self._generate_default(prompt)
        
        return result
    
    def _generate_summary(self, prompt: str) -> GenerationResult:
        """生成摘要"""
        text_match = re.search(r'(?:内容|文本|text|content|文献)[：:]\s*(.*?)(?:\n\n|$)', prompt, re.DOTALL)
        
        if text_match:
            text = text_match.group(1)
            sentences = re.split(r'[。！？.!?\n]+', text)
            sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
            
            if sentences:
                key_sentences = sentences[:min(5, len(sentences))]
                summary = "本文研究内容概述：\n\n"
                summary += "\n".join(f"- {s}" for s in key_sentences)
                
                return GenerationResult(
                    text=summary,
                    success=True,
                    model='rule_based',
                    finish_reason='stop'
                )
        
        return GenerationResult(
            text="""【摘要】
基于提供的文献内容，该研究主要探讨了相关领域的技术方法和实验结果。
研究提出了创新的解决方案，并通过实验验证了方法的有效性。

主要内容包括：
1. 研究背景与问题陈述
2. 提出的方法与技术路线
3. 实验设计与结果分析
4. 结论与展望

建议：安装 transformers 库以获得更准确的摘要生成。""",
            success=True,
            model='rule_based',
            finish_reason='stop'
        )
    
    def _generate_key_points(self, prompt: str) -> GenerationResult:
        """生成关键要点"""
        return GenerationResult(
            text="""【关键要点】

1. **研究背景与动机**
   - 该领域存在的主要问题和挑战
   - 现有方法的局限性
   - 研究的理论和实践意义

2. **核心方法与技术**
   - 提出的主要算法或框架
   - 关键技术创新点
   - 与现有方法的区别和优势

3. **实验设计与评估**
   - 使用的数据集和基准
   - 评估指标和实验设置
   - 对比方法和基线

4. **主要结果与发现**
   - 关键性能指标
   - 与基线方法的对比
   - 结果的统计学意义

5. **结论与展望**
   - 研究的主要贡献
   - 局限性分析
   - 未来研究方向""",
            success=True,
            model='rule_based',
            finish_reason='stop'
        )
    
    def _generate_comparison(self, prompt: str) -> GenerationResult:
        """生成对比分析"""
        return GenerationResult(
            text="""【研究对比分析】

### 方法学对比

| 方法类型 | 核心思想 | 主要优势 | 局限性 |
|---------|---------|---------|--------|
| 传统方法 | 基于规则/统计 | 可解释性强 | 依赖特征工程 |
| 深度学习 | 端到端学习 | 自动特征提取 | 数据需求大 |
| 混合方法 | 结合多种技术 | 优势互补 | 复杂度增加 |

### 性能对比

基于文献分析，各项研究在不同指标上表现各异：

1. **准确率指标**
   - 方法A：在标准基准上取得最佳结果
   - 方法B：在特定场景下表现优异
   - 方法C：在小样本场景更稳定

2. **效率指标**
   - 方法A：训练时间较长
   - 方法B：推理速度最快
   - 方法C：内存占用最低

### 综合评价

各项研究在各自的方向上都做出了有价值的贡献。选择哪种方法取决于具体的应用场景、数据条件和性能要求。""",
            success=True,
            model='rule_based',
            finish_reason='stop'
        )
    
    def _generate_review_section(self, prompt: str) -> GenerationResult:
        """生成综述章节"""
        if '引言' in prompt.lower() or 'introduction' in prompt.lower():
            return GenerationResult(
                text="""## 1. 研究背景与意义

### 1.1 领域概述

该研究领域近年来发展迅速，已成为学术界和工业界的关注热点。随着技术的不断进步，相关方法在各个应用场景中展现出巨大的潜力。

### 1.2 研究意义

本研究领域的重要性体现在以下几个方面：
- **理论价值**：推动相关学科的理论发展
- **实践价值**：解决实际应用中的关键问题
- **社会价值**：促进相关产业的发展和进步

### 1.3 主要挑战

当前研究面临的主要挑战包括：
- 数据质量和规模的限制
- 模型可解释性不足
- 计算资源需求高昂
- 泛化能力有待提升

### 1.4 本文贡献

基于对现有文献的系统分析，本综述旨在：
1. 梳理该领域的发展脉络
2. 总结核心技术方法
3. 分析研究热点和趋势
4. 指出未来研究方向""",
                success=True,
                model='rule_based',
                finish_reason='stop'
            )
        
        elif '结论' in prompt.lower() or 'conclusion' in prompt.lower():
            return GenerationResult(
                text="""## 6. 总结与展望

### 6.1 主要结论

基于对现有文献的系统分析，我们可以得出以下主要结论：

1. **技术发展迅速**：该领域近年来取得了显著进展，各种新方法层出不穷
2. **方法融合创新**：多种技术方法相互借鉴、融合创新，形成了新的研究方向
3. **应用场景扩展**：相关技术正在从实验室走向实际应用
4. **挑战依然存在**：尽管取得了进展，但仍面临诸多挑战

### 6.2 研究局限

当前研究存在以下局限性：

1. **数据依赖**：现有方法对高质量标注数据的依赖较强
2. **可解释性**：深度学习模型的可解释性有待提升
3. **泛化能力**：模型在跨领域、跨场景的泛化能力需要加强
4. **效率问题**：大规模模型的训练和推理效率需要优化

### 6.3 未来研究方向

基于上述分析，未来的研究方向可能包括：

1. **方法创新**
   - 探索更高效的模型架构
   - 研究小样本和零样本学习方法
   - 加强模型可解释性研究

2. **应用拓展**
   - 探索新的应用场景
   - 研究多模态融合方法
   - 加强落地应用研究

3. **理论深化**
   - 加强基础理论研究
   - 建立更完善的评估体系
   - 探索理论与实践的结合点

### 6.4 结语

该领域正处于快速发展阶段，机遇与挑战并存。相信在研究者们的共同努力下，相关技术将不断取得突破，为社会发展做出更大贡献。""",
                success=True,
                model='rule_based',
                finish_reason='stop'
            )
        
        return self._generate_default(prompt)
    
    def _generate_default(self, prompt: str) -> GenerationResult:
        """默认生成"""
        return GenerationResult(
            text=f"""【响应】

基于您的查询，我已分析相关文献内容。

查询内容：{prompt[:200]}{'...' if len(prompt) > 200 else ''}

⚠️ 注意：当前使用的是基于规则的降级模式，生成的内容可能不够准确和专业。

建议：
1. 安装 transformers 库以启用本地模型推理
2. 或配置 OpenAI 兼容 API 以获得更好的生成效果

安装 transformers：
```bash
pip install transformers torch sentence-transformers
```

安装后，系统将自动切换到更好的生成模式。""",
            success=True,
            model='rule_based',
            finish_reason='stop'
        )


class LLMService:
    """LLM 服务层"""
    
    _instance: Optional['LLMService'] = None
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(
        self,
        config: LLMConfig = None,
        domain_template: DomainTemplate = None,
        provider_type: str = 'auto'
    ):
        if hasattr(self, '_initialized') and self._initialized:
            return
        
        self.config = config or LLMConfig()
        self.domain_template = domain_template
        self._provider: Optional[BaseLLMProvider] = None
        self._provider_type = provider_type
        self._initialized = False
    
    def _initialize(self):
        """初始化提供者"""
        if self._initialized:
            return
        
        logger.info(f"初始化 LLM 服务，模型类型: {self.config.model_type}")
        
        if self.domain_template is None:
            from src.config import get_template_manager
            manager = get_template_manager()
            self.domain_template = manager.get_template('default')
        
        provider = self._create_provider()
        
        if provider is None or not provider.is_available():
            logger.warning("首选提供者不可用，使用降级方案")
            provider = RuleBasedProvider(self.config)
        
        self._provider = provider
        self._initialized = True
        logger.info(f"LLM 服务初始化完成，使用提供者: {type(self._provider).__name__}")
    
    def _create_provider(self) -> Optional[BaseLLMProvider]:
        """创建提供者"""
        model_type = self.config.model_type.lower()
        
        if model_type in ['huggingface', 'transformers', 'local']:
            provider = HuggingFaceProvider(self.config)
            if provider.is_available():
                return provider
            logger.warning("HuggingFace 提供者不可用")
        
        elif model_type in ['openai', 'api', 'openai_compatible']:
            provider = OpenAICompatibleProvider(self.config)
            if provider.is_available():
                return provider
            logger.warning("OpenAI 提供者不可用")
        
        elif model_type in ['rule', 'simple', 'fallback']:
            return RuleBasedProvider(self.config)
        
        elif model_type == 'auto':
            providers = [
                (HuggingFaceProvider, self.config),
                (OpenAICompatibleProvider, self.config),
            ]
            
            for provider_class, cfg in providers:
                try:
                    provider = provider_class(cfg)
                    if provider.is_available():
                        return provider
                except Exception as e:
                    logger.debug(f"提供者 {provider_class.__name__} 不可用: {e}")
        
        return None
    
    def get_provider(self) -> BaseLLMProvider:
        """获取当前提供者"""
        self._initialize()
        return self._provider
    
    def set_domain_template(self, template: DomainTemplate):
        """设置领域模板"""
        self.domain_template = template
    
    def generate(
        self,
        prompt: str,
        template_id: str = None,
        **kwargs
    ) -> GenerationResult:
        """
        生成文本
        
        Args:
            prompt: 输入提示
            template_id: 模板 ID（可选）
            **kwargs: 其他生成参数
        
        Returns:
            生成结果
        """
        self._initialize()
        
        if template_id and self.domain_template:
            template = self.domain_template.get_prompt_template(template_id)
            if template:
                try:
                    formatted_prompt = template.format(**kwargs)
                except KeyError:
                    formatted_prompt = prompt
                
                kwargs['max_tokens'] = kwargs.get('max_tokens', template.max_tokens)
                kwargs['temperature'] = kwargs.get('temperature', template.temperature)
                kwargs['top_p'] = kwargs.get('top_p', template.top_p)
                
                prompt = formatted_prompt
        
        result = self._provider.generate(prompt, **kwargs)
        
        if not result.success:
            logger.warning(f"生成失败，尝试降级方案")
            fallback = RuleBasedProvider(self.config)
            result = fallback.generate(prompt, **kwargs)
        
        return result
    
    def generate_with_template(
        self,
        template_id: str,
        **kwargs
    ) -> GenerationResult:
        """使用模板生成"""
        self._initialize()
        
        if self.domain_template is None:
            raise ValueError("未设置领域模板")
        
        template = self.domain_template.get_prompt_template(template_id)
        if template is None:
            raise ValueError(f"模板不存在: {template_id}")
        
        try:
            prompt = template.format(**kwargs)
        except KeyError as e:
            logger.error(f"模板变量缺失: {e}")
            raise ValueError(f"模板 {template_id} 需要变量: {e}")
        
        return self._provider.generate(
            prompt,
            max_tokens=template.max_tokens,
            temperature=template.temperature,
            top_p=template.top_p
        )
    
    def summarize(
        self,
        text: str,
        max_length: int = 300,
        **kwargs
    ) -> str:
        """文本摘要"""
        result = self.generate(
            "",
            template_id='summarize',
            text=text,
            max_length=max_length,
            **kwargs
        )
        return result.text if result.success else ""
    
    def extract_key_points(
        self,
        text: str,
        **kwargs
    ) -> List[str]:
        """提取关键要点"""
        result = self.generate(
            "",
            template_id='extract_key_points',
            text=text,
            **kwargs
        )
        
        if not result.success:
            return []
        
        points = []
        for line in result.text.split('\n'):
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith('-')):
                point = line.lstrip('0123456789.- ').strip()
                if point:
                    points.append(point)
        
        return points if points else [result.text]
    
    def compare_studies(
        self,
        studies: List[Dict],
        **kwargs
    ) -> str:
        """比较研究"""
        studies_text = ""
        for i, study in enumerate(studies, 1):
            studies_text += f"""【研究 {i}】
标题：{study.get('title', '未知')}
摘要：{study.get('summary', '无摘要')}

"""
        
        result = self.generate(
            "",
            template_id='generate_comparison',
            context=studies_text,
            **kwargs
        )
        
        return result.text if result.success else ""
    
    def generate_review_section(
        self,
        section_type: str,
        topic: str,
        context: str,
        **kwargs
    ) -> str:
        """生成综述章节"""
        template_map = {
            'introduction': 'generate_introduction',
            'method_review': 'generate_method_review',
            'comparison': 'generate_comparison',
            'conclusion': 'generate_conclusion'
        }
        
        template_id = template_map.get(section_type, 'generate_introduction')
        
        result = self.generate(
            "",
            template_id=template_id,
            topic=topic,
            context=context,
            **kwargs
        )
        
        return result.text if result.success else ""
    
    def extract_entities(
        self,
        text: str,
        **kwargs
    ) -> List[Dict]:
        """抽取实体"""
        result = self.generate(
            "",
            template_id='extract_entities',
            text=text,
            **kwargs
        )
        
        if not result.success:
            return []
        
        try:
            import json
            entities = json.loads(result.text)
            if isinstance(entities, list):
                return entities
            elif isinstance(entities, dict):
                return entities.get('entities', [])
        except json.JSONDecodeError:
            logger.warning(f"无法解析实体抽取结果: {result.text[:100]}")
        
        return []
    
    def extract_relations(
        self,
        text: str,
        entities: List[Dict] = None,
        **kwargs
    ) -> List[Dict]:
        """抽取关系"""
        entities_str = json.dumps(entities, ensure_ascii=False) if entities else "[]"
        
        result = self.generate(
            "",
            template_id='extract_relations',
            text=text,
            entities=entities_str,
            **kwargs
        )
        
        if not result.success:
            return []
        
        try:
            import json
            relations = json.loads(result.text)
            if isinstance(relations, list):
                return relations
            elif isinstance(relations, dict):
                return relations.get('relations', [])
        except json.JSONDecodeError:
            logger.warning(f"无法解析关系抽取结果: {result.text[:100]}")
        
        return []
    
    def answer_question(
        self,
        question: str,
        context: str = None,
        **kwargs
    ) -> str:
        """回答问题"""
        if context:
            prompt = f"""请基于以下上下文回答问题：

上下文：
{context}

问题：{question}

回答："""
        else:
            prompt = f"请回答以下问题：{question}\n\n回答："
        
        result = self.generate(prompt, **kwargs)
        
        return result.text if result.success else ""
