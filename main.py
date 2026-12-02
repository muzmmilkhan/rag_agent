import os, wikipedia
from dotenv import load_dotenv; load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.memory import InMemorySaver

cfg = dict(api_key=os.getenv("EURI_API_KEY"), base_url=os.getenv("EURI_BASE_URL"))
embeddings = OpenAIEmbeddings(model="text-embedding-3-small", **cfg)
llm = ChatOpenAI(model="chat-latest", **cfg)
docs = TextLoader("diabetes.txt", encoding="utf-8").load()
chunks = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20).split_documents(docs)
db = QdrantVectorStore.from_documents(chunks, embeddings, url=os.getenv("QDRANT_BASE_URL"), 
                                      api_key=os.getenv("QDRANT_API_KEY"),
                                      collection_name="diabetes", force_recreate=True, timeout=120, 
                                      prefer_grpc=False,batch_size=32,
                                      check_compatibility=False,
                                      )

@tool
def document_qa(query):
    """Answer questions based on the diabetes documents. Only use the information from retrieved documents."""
    results = db.similarity_search(query, k=5)
    return "\n".join([r.page_content for r in results])

@tool
def calculator(expression):
    """Must be used for ANY arithmetic expression. Input: a math expression like '2*(3+4)'. 
    Output: the result of the expression."""
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"Error: {e}"

@tool
def summarizer(text):
    """Summarize any text provided"""
    try:
        result = llm.invoke(f"Summarize:\n{text}")
        return result
    except Exception as e:
        return f"Error: {e}"

@tool
def translator(text, target_language):
    """Translate the given text to the target language."""
    try:
        result = llm.invoke(f"Translate the following text to {target_language}:\n{text}")
        return result
    except Exception as e:
        return f"Error: {e}"

@tool
def wikipedia_search(query):
    """Get a brief summary from Wikipedia. Pass a short entity name only (e.g. 'Krish Naik', 
    'Python (programming language)'), not a description."""
    try:
        return wikipedia.summary(query, sentences=3)
    except Exception as e:
        return f"Error: {e}"

all_tools = [document_qa, calculator, wikipedia_search, summarizer, translator]
agent = create_agent(
    model=llm,
    tools=all_tools,
    checkpointer=InMemorySaver(),
    system_prompt="You are an intelligent assistant that can search diabetes documents, " \
    "perform calculations, fetch Wikipedia summaries, summarize text and translate text based on user input."
)

class ShowTools(BaseCallbackHandler):
    def on_tool_start(self, tool_name, input_str, **kwargs):
        print(f"🔧 Agent is using tool: {tool_name.get('name')} {input_str}")

    def on_tool_end(self, output, **kwargs):
        print(f"    ⮑ returned: {str(getattr(output, 'content', output))[:200]}")

call_cfg = {"configurable": {"thread_id": "1"}, "callbacks": [ShowTools()]}
while True:
    query = input("Enter your query: ")
    if query.lower() in ["exit", "quit"]:
        break
    if query.lower() == "memory":
        print("\n".join(f"[{m.type.upper()}] {m.content or getattr(m, 'tool_call', '')}" 
                        for m in agent.get_state(call_cfg).values.get("messages", [])) or "(empty)", "\n")
        continue
    out = agent.invoke({"messages": [("user", query)]}, call_cfg)
    print(f"\nBot: {out['messages'][-1].content}\n")