"""智能搜索助手 - 基于 LangGraph + Tavily API 的真实搜索系统"""

import asyncio
from typing import TypedDict, Annotated
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
import os
from dotenv import load_dotenv
from tavily import TavilyClient

# 加载环境变量
load_dotenv()

# 定义状态结构
class SearchState(TypedDict):
    messages: Annotated[list, add_messages]
    user_query: str        # 用户查询
    search_query: str      # 优化后的搜索查询
    search_results: str    # Tavily搜索结果
    final_answer: str      # 最终答案
    step: str             # 当前步骤

def create_deepseek_model_client():
    """创建 DeepSeek 模型客户端"""
    return ChatOpenAI(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
        temperature=0.7
    )

# 初始化模型
llm = create_deepseek_model_client()

# 初始化Tavily客户端
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

def understand_query_node(state: SearchState) -> SearchState:
    """步骤1：理解用户查询并生成搜索关键词"""
    user_message = ""
    for msg in state["messages"]:
        if isinstance(msg, HumanMessage):
            user_message = msg.content
            break
    
    understand_prompt = f"""分析用户的查询："{user_message}"
请生成最适合搜索的关键词。
格式：搜索词：[关键词]"""
    
    response = llm.invoke([SystemMessage(content=understand_prompt)])
    
    response_text = response.content
    search_query = user_message
    
    if "搜索词：" in response_text:
        search_query = response_text.split("搜索词：")[1].strip().split('\n')[0]
    
    new_state = state.copy()
    new_state.update({
        "user_query": user_message,
        "search_query": search_query,
        "step": "understood"
    })
    new_state["messages"].append(AIMessage(content=f"已理解，将搜索：{search_query}"))
    
    return new_state

def tavily_search_node(state: SearchState) -> SearchState:
    """步骤2：使用Tavily API进行真实搜索"""
    search_query = state["search_query"]
    
    try:
        print(f"🔍 正在搜索: {search_query}")
        
        response = tavily_client.search(
            query=search_query,
            search_depth="basic",
            include_answer=True,
            max_results=5
        )
        
        search_results = ""
        if response.get("answer"):
            search_results = f"综合答案：\n{response['answer']}\n\n"
        
        if response.get("results"):
            search_results += "相关信息：\n"
            for i, result in enumerate(response["results"][:3], 1):
                title = result.get("title", "")
                content = result.get("content", "")
                search_results += f"{i}. {title}\n{content}\n\n"
        
        new_state = state.copy()
        new_state.update({
            "search_results": search_results if search_results else "未找到相关信息",
            "step": "searched"
        })
        new_state["messages"].append(AIMessage(content="搜索完成！"))
        
        return new_state
        
    except Exception as e:
        new_state = state.copy()
        new_state.update({
            "search_results": f"搜索失败：{str(e)}",
            "step": "search_failed"
        })
        new_state["messages"].append(AIMessage(content="搜索遇到问题"))
        
        return new_state

def generate_answer_node(state: SearchState) -> SearchState:
    """步骤3：基于搜索结果生成最终答案"""
    if state["step"] == "search_failed":
        fallback_prompt = f"""请回答用户的问题：
用户问题：{state['user_query']}"""
        
        response = llm.invoke([SystemMessage(content=fallback_prompt)])
        final_answer = response.content
    else:
        answer_prompt = f"""基于以下搜索结果为用户提供回答：
用户问题：{state['user_query']}
搜索结果：{state['search_results']}"""
        
        response = llm.invoke([SystemMessage(content=answer_prompt)])
        final_answer = response.content
    
    new_state = state.copy()
    new_state.update({
        "final_answer": final_answer,
        "step": "completed"
    })
    new_state["messages"].append(AIMessage(content=final_answer))
    
    return new_state

def create_search_assistant():
    workflow = StateGraph(SearchState)
    
    workflow.add_node("understand", understand_query_node)
    workflow.add_node("search", tavily_search_node)
    workflow.add_node("answer", generate_answer_node)
    
    workflow.add_edge(START, "understand")
    workflow.add_edge("understand", "search")
    workflow.add_edge("search", "answer")
    workflow.add_edge("answer", END)
    
    memory = InMemorySaver()
    app = workflow.compile(checkpointer=memory)
    
    return app

async def main():
    if not os.getenv("TAVILY_API_KEY"):
        print("❌ 错误：请配置TAVILY_API_KEY")
        return
    if not os.getenv("DEEPSEEK_API_KEY"):
        print("❌ 错误：请配置DEEPSEEK_API_KEY")
        return
    
    app = create_search_assistant()
    
    print("🔍 智能搜索助手启动！")
    print("(输入 'quit' 退出)\n")
    
    session_count = 0
    
    while True:
        user_input = input("🤔 您想了解什么: ").strip()
        
        if user_input.lower() in ['quit', 'q']:
            print("再见！👋")
            break
        
        if not user_input:
            continue
        
        session_count += 1
        config = {"configurable": {"thread_id": f"search-session-{session_count}"}}
        
        initial_state = {
            "messages": [HumanMessage(content=user_input)],
            "user_query": "",
            "search_query": "",
            "search_results": "",
            "final_answer": "",
            "step": "start"
        }
        
        try:
            print("\n" + "="*60)
            
            final_state = None
            async for output in app.astream(initial_state, config=config, stream_mode="values"):
                final_state = output
            
            if final_state and "messages" in final_state:
                for msg in final_state["messages"]:
                    if isinstance(msg, AIMessage):
                        print(f"{msg.content}")
            
            print("="*60 + "\n")
        
        except Exception as e:
            print(f"❌ 错误: {e}")

if __name__ == "__main__":
    asyncio.run(main())