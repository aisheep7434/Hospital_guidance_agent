from langchain_core.messages import HumanMessage

from app.core.logging import logger
from app.core.llm import get_chat_llm
from app.domain.models import AppState, IntentResult


DECISION_PROMPT = """
你是一个医疗问答系统的“意图识别”模块。

你必须只返回一个 json 对象（合法的 JSON），不要输出任何解释或多余文字。

字段要求与 IntentResult 一致：
- has_symptom: bool
- has_process: bool
- main_intent: "symptom" | "process" | "mixed" | "non_medical"
- symptom_query: string 或 null
- process_query: string 或 null
- need_symptom_search: bool
- need_process_search: bool

用户问题：{query}
"""


def decision_node(state: AppState) -> dict:
    logger.info(">>> Enter node: decision")
    user_query = state.messages[-1].content
    logger.info("decision_node user_query=%s", user_query)

    try:
        structured_llm = get_chat_llm().with_structured_output(IntentResult)
        intent = structured_llm.invoke(
            [HumanMessage(content=DECISION_PROMPT.format(query=user_query))]
        )
    except Exception:
        logger.exception("decision_node LLM 调用失败，使用兜底 intent_result")
        intent = IntentResult(
            has_symptom=False,
            has_process=False,
            main_intent="non_medical",
            symptom_query=None,
            process_query=None,
            need_symptom_search=False,
            need_process_search=False,
        )
        return {"intent_result": intent}

    intent.need_symptom_search = intent.has_symptom
    intent.need_process_search = intent.has_process

    logger.info("decision_node intent_result=%s", intent)
    return {"intent_result": intent}
