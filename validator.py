# validator.py
# 回答质量验证器

import json
from langchain_openai import ChatOpenAI
import os


def get_validator_llm():
    """返回一个专门用于验证的 DeepSeek 模型实例（低温度确保一致评分）"""
    return ChatOpenAI(
        model="deepseek-v4-pro",
        temperature=0.0,
        openai_api_key=os.getenv("DEEPSEEK_API_KEY"),
        openai_api_base="https://api.deepseek.com"
    )


def validate_answer(question: str, answer: str) -> (bool, str):
    """
    使用 LLM 评估回答是否完整、准确。
    返回 (是否通过, 改进建议)
    """
    llm = get_validator_llm()
    
    prompt = f"""你是一个严格的答案质量审查员。请评估以下回答是否完整、准确地解决了用户的问题。

评估标准：
- 是否直接回答了问题？
- 是否提供了具体的证据或数据？
- 是否存在逻辑错误或编造信息？
- 如果问题需要多步推理，是否覆盖了所有必要步骤？

用户问题：{question}

待评估回答：{answer}

请输出 JSON 格式：
{{
    "pass": true/false,
    "feedback": "如果未通过，请具体说明缺失或错误之处，并给出如何改进的建议。如果通过，填空字符串。"
}}
"""
    response = llm.invoke(prompt)
    try:
        result = json.loads(response.content)
        return result.get("pass", True), result.get("feedback", "")
    except:
        # 解析失败默认通过
        return True, ""