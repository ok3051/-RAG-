import os

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 使用国内镜像

from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


# 1. 加载docs文件夹下所有txt文档
def load_documents():
    documents = []
    docs_dir = "./docs"
    if not os.path.exists(docs_dir):
        print(f"错误：{docs_dir} 文件夹不存在，请先创建")
        return documents

    # 使用 DirectoryLoader 批量加载
    try:
        loader = DirectoryLoader(
            docs_dir,
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"}
        )
        documents = loader.load()
        print(f"✅ 共加载 {len(documents)} 个文档")
    except Exception as e:
        print(f"❌ 批量加载失败: {e}")
        # 降级方案：手动加载
        for filename in os.listdir(docs_dir):
            if filename.endswith(".txt"):
                filepath = os.path.join(docs_dir, filename)
                try:
                    loader = TextLoader(filepath, encoding="utf-8")
                    documents.extend(loader.load())
                    print(f"✅ 已加载: {filename}")
                except Exception as e2:
                    print(f"❌ 加载失败 {filename}: {e2}")
    return documents


# 2. 切分成小块
def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,  # 每块300字（更小，更容易匹配）
        chunk_overlap=50,  # 重叠50字
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
    )
    return text_splitter.split_documents(documents)


# 3. 向量化并存储
def build_vector_store(chunks):
    print("正在加载嵌入模型（首次运行会下载，约400MB）...")
    # 使用国产嵌入模型（BGE中文版）
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-zh-v1.5",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    print("正在构建向量数据库...")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    # Chroma 0.4.x 自动持久化，不需要手动 persist
    print("✅ 知识库构建完成！")
    print(f"📊 共存储 {len(chunks)} 个文本块到 chroma_db")
    return vector_store


if __name__ == "__main__":
    print("=" * 50)
    print("开始构建知识库...")
    print("=" * 50)
    docs = load_documents()
    if len(docs) == 0:
        print("❌ 错误：docs文件夹下没有txt文件，请先添加测试文档")
        print("💡 提示：在项目根目录下创建 docs 文件夹，放入几个 txt 文件")
    else:
        print(f"📄 共加载 {len(docs)} 个文档片段")
        chunks = split_documents(docs)
        print(f"✂️  切分为 {len(chunks)} 个文本块")
        build_vector_store(chunks)
        print("\n🎉 知识库构建成功！现在可以运行 streamlit run app.py 启动对话了")