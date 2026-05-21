import os
import hashlib
import json
import streamlit as st
from openai import OpenAI
from smart_chunker import SmartChunker

st.set_page_config(page_title="个人知识库问答系统", layout="wide")
st.title("📚 个人知识库问答系统")
st.markdown("基于 **DeepSeek API + 多粒度语义分块** 构建 | 支持智能自适应检索")

# ==================== 配置区 ====================
DEEPSEEK_API_KEY = "sk-d26f7c37546141c394c45184073af915"
# ================================================

# 文档变化检测
def need_rebuild(docs_dir="./docs", hash_file=".docs_hash.json"):
    """检测文档是否有变化，如果有则重建索引"""
    if not os.path.exists(docs_dir):
        return False

    current_hashes = {}

    # 计算所有文件的哈希
    for filename in os.listdir(docs_dir):
        filepath = os.path.join(docs_dir, filename)
        if os.path.isfile(filepath):
            try:
                with open(filepath, 'rb') as f:
                    current_hashes[filename] = hashlib.md5(f.read()).hexdigest()
            except:
                pass

    # 读取上次保存的哈希
    saved_hashes = {}
    if os.path.exists(hash_file):
        try:
            with open(hash_file, 'r') as f:
                saved_hashes = json.load(f)
        except:
            pass

    # 比较
    if current_hashes != saved_hashes:
        # 保存新哈希
        with open(hash_file, 'w') as f:
            json.dump(current_hashes, f)
        return True
    return False


@st.cache_resource
def get_client():
    return OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com/v1")


@st.cache_resource
def get_chunker():
    chunker = SmartChunker()

    # 自动检测文档变化
    if need_rebuild():
        with st.spinner("📂 检测到文档变化，正在重建索引..."):
            chunker.build_multi_granularity_index("./docs")
    else:
        chunker.load_existing_indexes()

    return chunker


# ==================== 对话界面 ====================

# 显示对话历史
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# 用户输入
if prompt := st.chat_input("问一个关于文档的问题"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("🔍 智能检索中..."):
            try:
                client = get_client()
                chunker = get_chunker()

                result = chunker.smart_qa(prompt, client, k=5, max_retries=2, enable_agent=True)

                st.caption(f"📌 使用粒度: {result['granularity_used']} | 重试次数: {result['retry_count']}")

                with st.expander(f"📄 检索到 {len(result['source_documents'])} 篇相关文档"):
                    for i, doc in enumerate(result['source_documents'][:3]):
                        st.write(f"**{i+1}.** {doc.page_content[:200]}...")

                st.write(result['answer'])
                st.session_state.messages.append({"role": "assistant", "content": result['answer']})

            except Exception as e:
                st.error(f"错误: {e}")
                import traceback
                st.code(traceback.format_exc())