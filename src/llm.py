import os
import json
from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Any
from dataclasses import dataclass


@dataclass
class GenerationConfig:
    """生成配置"""
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.1
    do_sample: bool = True
    num_beams: int = 1
    early_stopping: bool = False


class BaseLLM(ABC):
    """大模型基类"""
    
    @abstractmethod
    def generate(self, prompt: str, config: GenerationConfig = None) -> str:
        """生成文本"""
        pass
    
    @abstractmethod
    def generate_batch(self, prompts: List[str], config: GenerationConfig = None) -> List[str]:
        """批量生成文本"""
        pass


class SimpleTemplateLLM(BaseLLM):
    """简单模板 LLM - 用于演示和测试"""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.templates = {
            'summarize': self._summarize_template,
            'extract_key_points': self._extract_key_points_template,
            'compare': self._compare_template,
            'generate_review': self._generate_review_template,
            'extract_entities': self._extract_entities_template,
        }
    
    def generate(self, prompt: str, config: GenerationConfig = None) -> str:
        """
        基于简单模板生成响应
        
        Args:
            prompt: 输入提示
            config: 生成配置
        
        Returns:
            生成的文本
        """
        prompt_lower = prompt.lower()
        
        if '总结' in prompt_lower or 'summarize' in prompt_lower or 'summary' in prompt_lower:
            return self._summarize_template(prompt)
        elif '关键' in prompt_lower or 'key' in prompt_lower or 'point' in prompt_lower:
            return self._extract_key_points_template(prompt)
        elif '比较' in prompt_lower or '对比' in prompt_lower or 'compare' in prompt_lower:
            return self._compare_template(prompt)
        elif '综述' in prompt_lower or 'review' in prompt_lower:
            return self._generate_review_template(prompt)
        else:
            return self._default_response(prompt)
    
    def generate_batch(self, prompts: List[str], config: GenerationConfig = None) -> List[str]:
        """批量生成"""
        return [self.generate(p, config) for p in prompts]
    
    def _summarize_template(self, prompt: str) -> str:
        """总结模板"""
        import re
        
        text_match = re.search(r'(?:内容|文本|text|content)[：:]\s*(.*?)(?:\n\n|$)', prompt, re.DOTALL)
        
        if text_match:
            text = text_match.group(1)
            sentences = re.split(r'[。！？.!?]', text)
            sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
            
            if sentences:
                key_sentences = sentences[:min(3, len(sentences))]
                summary = "本文主要研究内容包括：\n"
                for i, sent in enumerate(key_sentences, 1):
                    summary += f"{i}. {sent}。\n"
                
                return summary
        
        return "基于提供的文献内容，该研究主要探讨了相关领域的技术方法和实验结果。研究提出了创新的解决方案，并通过实验验证了方法的有效性。"
    
    def _extract_key_points_template(self, prompt: str) -> str:
        """提取关键要点模板"""
        return """【关键要点提取】

1. 研究背景与动机
   - 该领域存在的主要问题和挑战
   - 现有方法的局限性

2. 核心方法与技术
   - 提出的主要算法或框架
   - 关键技术创新点
   - 与现有方法的区别

3. 实验设计
   - 使用的数据集
   - 评估指标
   - 对比方法

4. 实验结果
   - 主要性能指标
   - 与基线方法的对比
   - 结果分析

5. 结论与展望
   - 研究的主要贡献
   - 局限性分析
   - 未来研究方向"""
    
    def _compare_template(self, prompt: str) -> str:
        """比较模板"""
        return """【研究对比分析】

| 维度 | 研究 A | 研究 B | 研究 C |
|------|--------|--------|--------|
| 方法类型 | - | - | - |
| 核心创新 | - | - | - |
| 数据集 | - | - | - |
| 主要结果 | - | - | - |
| 优势 | - | - | - |
| 局限性 | - | - | - |

【关键差异分析】
1. 方法学差异：不同研究采用的技术路线各有特点
2. 性能对比：各方法在不同指标上表现各异
3. 适用场景：不同方法适用于不同的应用场景

【综合评价】
各项研究在各自的方向上都做出了有价值的贡献，为该领域的发展提供了重要参考。"""
    
    def _generate_review_template(self, prompt: str) -> str:
        """生成综述模板"""
        return """# 文献综述报告

## 1. 研究领域概述

本领域近年来发展迅速，吸引了大量研究关注。本节概述该领域的主要研究方向和发展趋势。

### 1.1 研究背景与意义

### 1.2 主要研究方向

## 2. 核心技术方法

本节梳理该领域的核心技术方法，包括经典方法和最新进展。

### 2.1 传统方法

### 2.2 深度学习方法

### 2.3 最新技术趋势

## 3. 研究脉络分析

### 3.1 时间线分析

### 3.2 关键里程碑

## 4. 创新点对比

### 4.1 方法对比

### 4.2 性能对比

## 5. 研究热点与趋势

### 5.1 当前研究热点

### 5.2 未来发展趋势

## 6. 总结与展望

### 6.1 主要结论

### 6.2 存在的挑战

### 6.3 未来研究方向

## 参考文献
"""
    
    def _extract_entities_template(self, prompt: str) -> str:
        """实体提取模板"""
        return """【实体提取结果】

研究主题：
- 待识别的研究主题

方法/技术：
- 待识别的方法和技术

数据集：
- 待识别的数据集

作者/机构：
- 待识别的作者和机构

关键概念：
- 待识别的关键概念"""
    
    def _default_response(self, prompt: str) -> str:
        """默认响应"""
        return f"收到查询：{prompt[:100]}...\n\n（这是一个模拟响应。在实际使用中，将调用真实的大模型进行推理。）"


class HuggingFaceLLM(BaseLLM):
    """HuggingFace 模型封装"""
    
    def __init__(self, model_name: str = None, config: Dict = None):
        self.config = config or {}
        self.model_name = model_name or self.config.get('model_name', 'distilgpt2')
        self.model = None
        self.tokenizer = None
        self.device = self.config.get('device', 'cpu')
        self.load_in_8bit = self.config.get('load_in_8bit', False)
        self.load_in_4bit = self.config.get('load_in_4bit', False)
        self.use_peft = self.config.get('use_peft', False)
        self.peft_model_path = self.config.get('peft_model_path')
    
    def _load_model(self):
        """延迟加载模型"""
        if self.model is not None:
            return
        
        try:
            from transformers import (
                AutoTokenizer, AutoModelForCausalLM,
                BitsAndBytesConfig
            )
            
            print(f"正在加载模型: {self.model_name}")
            
            tokenizer_kwargs = {}
            model_kwargs = {}
            
            if self.load_in_8bit or self.load_in_4bit:
                try:
                    bnb_config = BitsAndBytesConfig(
                        load_in_8bit=self.load_in_8bit,
                        load_in_4bit=self.load_in_4bit,
                        bnb_4bit_compute_dtype='float16',
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type='nf4'
                    )
                    model_kwargs['quantization_config'] = bnb_config
                    model_kwargs['device_map'] = 'auto'
                except ImportError:
                    print("bitsandbytes 未安装，将不使用量化")
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                **tokenizer_kwargs
            )
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                **model_kwargs
            )
            
            if self.use_peft and self.peft_model_path:
                try:
                    from peft import PeftModel
                    print(f"正在加载 PEFT 适配器: {self.peft_model_path}")
                    self.model = PeftModel.from_pretrained(
                        self.model,
                        self.peft_model_path
                    )
                except ImportError:
                    print("peft 未安装，无法加载适配器")
            
            if 'device_map' not in model_kwargs and self.device != 'cpu':
                self.model = self.model.to(self.device)
            
            print("模型加载完成")
            
        except ImportError as e:
            print(f"依赖未安装: {e}")
            print("将使用简单模板模式")
            raise
    
    def generate(self, prompt: str, config: GenerationConfig = None) -> str:
        """生成文本"""
        self._load_model()
        
        if config is None:
            config = GenerationConfig()
        
        inputs = self.tokenizer(
            prompt,
            return_tensors='pt',
            truncation=True,
            max_length=2048
        )
        
        if self.device != 'cpu' and 'device_map' not in getattr(self.model, 'hf_device_map', {}):
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        gen_kwargs = {
            'max_new_tokens': config.max_new_tokens,
            'temperature': config.temperature,
            'top_p': config.top_p,
            'top_k': config.top_k,
            'repetition_penalty': config.repetition_penalty,
            'do_sample': config.do_sample,
            'num_beams': config.num_beams,
            'early_stopping': config.early_stopping,
            'pad_token_id': self.tokenizer.pad_token_id,
            'eos_token_id': self.tokenizer.eos_token_id,
        }
        
        outputs = self.model.generate(**inputs, **gen_kwargs)
        
        generated_text = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )
        
        return generated_text.strip()
    
    def generate_batch(self, prompts: List[str], config: GenerationConfig = None) -> List[str]:
        """批量生成"""
        return [self.generate(p, config) for p in prompts]


class ModelLoader:
    """模型加载器"""
    
    _instance = None
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        self.loaded_models = {}
    
    def load_model(self, model_type: str = 'simple', **kwargs) -> BaseLLM:
        """
        加载模型
        
        Args:
            model_type: 模型类型 ('simple', 'huggingface')
            **kwargs: 其他参数
        
        Returns:
            LLM 实例
        """
        cache_key = f"{model_type}_{kwargs.get('model_name', 'default')}"
        
        if cache_key in self.loaded_models:
            return self.loaded_models[cache_key]
        
        if model_type == 'simple':
            model = SimpleTemplateLLM(kwargs)
        elif model_type == 'huggingface':
            model = HuggingFaceLLM(**kwargs)
        else:
            print(f"未知的模型类型: {model_type}，使用简单模板模式")
            model = SimpleTemplateLLM(kwargs)
        
        self.loaded_models[cache_key] = model
        return model
    
    def unload_model(self, model_type: str, model_name: str = 'default'):
        """卸载模型"""
        cache_key = f"{model_type}_{model_name}"
        if cache_key in self.loaded_models:
            del self.loaded_models[cache_key]


class LLMService:
    """LLM 服务层 - 提供高级功能"""
    
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.model_loader = ModelLoader()
        self.llm = None
        self.default_config = GenerationConfig()
    
    def _get_llm(self) -> BaseLLM:
        """获取 LLM 实例"""
        if self.llm is None:
            model_type = self.config.get('model_type', 'simple')
            self.llm = self.model_loader.load_model(
                model_type=model_type,
                **self.config
            )
        return self.llm
    
    def summarize(self, text: str, max_length: int = 200) -> str:
        """
        文本摘要
        
        Args:
            text: 输入文本
            max_length: 最大摘要长度
        
        Returns:
            摘要文本
        """
        prompt = f"""请对以下文本进行简洁的摘要，限制在 {max_length} 字以内：

文本内容：
{text}

摘要："""
        
        config = GenerationConfig(
            max_new_tokens=max_length,
            temperature=0.3,
            top_p=0.9
        )
        
        return self._get_llm().generate(prompt, config)
    
    def extract_key_points(self, text: str) -> List[str]:
        """
        提取关键要点
        
        Args:
            text: 输入文本
        
        Returns:
            关键要点列表
        """
        prompt = f"""请从以下文本中提取 3-5 个关键要点，每个要点用一句话概括：

文本内容：
{text}

关键要点：
1."""
        
        config = GenerationConfig(
            max_new_tokens=300,
            temperature=0.3,
            top_p=0.9
        )
        
        response = self._get_llm().generate(prompt, config)
        
        points = []
        for line in response.split('\n'):
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith('-')):
                point = line.lstrip('0123456789.- ').strip()
                if point:
                    points.append(point)
        
        return points if points else [response]
    
    def compare_studies(self, studies: List[Dict]) -> str:
        """
        比较多个研究
        
        Args:
            studies: 研究列表，每个包含 title, summary 等字段
        
        Returns:
            比较分析文本
        """
        studies_text = ""
        for i, study in enumerate(studies, 1):
            studies_text += f"""【研究 {i}】
标题：{study.get('title', '未知')}
摘要：{study.get('summary', '无摘要')}

"""
        
        prompt = f"""请对以下多个研究进行对比分析，从方法、性能、优势、局限性等维度进行比较：

{studies_text}

请以结构化的方式输出对比分析："""
        
        config = GenerationConfig(
            max_new_tokens=800,
            temperature=0.5,
            top_p=0.9
        )
        
        return self._get_llm().generate(prompt, config)
    
    def extract_research_insights(self, text: str) -> Dict:
        """
        提取研究洞察
        
        Args:
            text: 输入文本
        
        Returns:
            包含研究洞察的字典
        """
        prompt = f"""请从以下文献中提取以下信息：
1. 研究问题
2. 提出的方法
3. 主要贡献
4. 实验结果
5. 局限性

文献内容：
{text}

请以 JSON 格式输出："""
        
        config = GenerationConfig(
            max_new_tokens=500,
            temperature=0.3,
            top_p=0.9
        )
        
        response = self._get_llm().generate(prompt, config)
        
        try:
            import json
            insights = json.loads(response)
        except:
            insights = {
                'raw_response': response,
                'research_question': '',
                'method': '',
                'contributions': [],
                'results': '',
                'limitations': ''
            }
        
        return insights
    
    def generate_structured_review(self, context: str, 
                                     research_topic: str = None) -> str:
        """
        生成结构化综述
        
        Args:
            context: 上下文信息（检索到的文献）
            research_topic: 研究主题
        
        Returns:
            结构化综述文本
        """
        topic_str = f"关于 '{research_topic}' 的" if research_topic else ""
        
        prompt = f"""请基于以下文献资料，撰写一篇{topic_str}文献综述。要求：
1. 结构清晰，包含引言、方法综述、研究脉络、对比分析、结论等部分
2. 逻辑严密，观点明确
3. 引用文献时请注明来源编号

文献资料：
{context}

请开始撰写综述："""
        
        config = GenerationConfig(
            max_new_tokens=2000,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.2
        )
        
        return self._get_llm().generate(prompt, config)
    
    def answer_question(self, question: str, context: str = None) -> str:
        """
        基于上下文回答问题
        
        Args:
            question: 问题
            context: 上下文信息
        
        Returns:
            回答
        """
        if context:
            prompt = f"""请基于以下上下文回答问题：

上下文：
{context}

问题：{question}

回答："""
        else:
            prompt = f"请回答以下问题：{question}\n\n回答："
        
        config = GenerationConfig(
            max_new_tokens=500,
            temperature=0.7,
            top_p=0.9
        )
        
        return self._get_llm().generate(prompt, config)
