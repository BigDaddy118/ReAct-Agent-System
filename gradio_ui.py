# gradio_ui.py
import gradio as gr

def create_ui(agent):
    def respond(message, history):
        chat_history = []
        for item in history:
            # 兼容不同 Gradio 版本的 history 格式
            if isinstance(item, dict):
                user_msg = item.get("content", "") if item.get("role") == "user" else ""
                bot_msg = item.get("content", "") if item.get("role") == "assistant" else ""
            else:
                user_msg = item[0] if len(item) > 0 else ""
                bot_msg = item[1] if len(item) > 1 else ""
            chat_history.append(("user", user_msg))
            chat_history.append(("assistant", bot_msg))

        answer = agent.invoke(user_input=message, chat_history=chat_history)
        return answer

    demo = gr.ChatInterface(
        fn=respond,
        title="多工具 ReAct Agent 系统（自进化版）",
        description="我可以使用知识库检索、计算、网络搜索等工具回答问题，并能自动验证与修正。"
    )
    demo.launch(share=True)